"""Fast pure-stdlib chat search with FTS5 + vocab trigram expansion (0% GPU).

Expands queries (not the index) over the redacted `messages_vocab` fts5vocab table:
  - exact / prefix / German umlaut & diacritic forms (weight 1.0)
  - compound substrings for len >= 5 (weight 0.6)
  - Damerau-Levenshtein typo tolerance for rare words (weight 0.5)
  - DE/EN technical concept groups from recall.py (weight 0.35)

Snippets are derived strictly from the redacted `messages_fts` table and use
\\u0002 / \\u0003 highlight delimiters so clients HTML-escape first, then wrap <mark>.
"""

from __future__ import annotations

import math
import re
import sqlite3
import threading
import time
import unicodedata
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from studio.memory_bank import fold_german_unicode, redact_secrets
from studio.recall import (
    _BILINGUAL_CONCEPT_GROUPS,
    _STOP_WORDS,
    extract_exact_symbols,
)

HL_START = "\x02"
HL_END = "\x03"

_WORD_TOKEN_RE = re.compile(r"[0-9A-Za-z_\u00C0-\u024F]+")
_NON_WORD_SPLIT_RE = re.compile(r"[^0-9A-Za-z_\u00C0-\u024F]+")
_LEGACY_THINK_BLOCK_RE = re.compile(r"\[THINK\].*?(?:\[/THINK\]|$)", re.S | re.I)

_WEIGHT_EXACT = 1.0
_WEIGHT_COMPOUND = 0.6
_WEIGHT_TYPO = 0.5
_WEIGHT_CONCEPT = 0.35

_MAX_QUERY_WORDS = 8
_FTS_CANDIDATE_LIMIT = 400
_VOCAB_REBUILD_COOLDOWN_S = 30.0
_MAX_VOCAB_TERMS = 120_000


def _strip_diacritics(text: str) -> str:
    """Lowercase and drop combining marks without turning ä/ö/ü into ae/oe/ue."""
    decomposed = unicodedata.normalize("NFKD", str(text or ""))
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower()


def _build_concept_peers() -> Dict[str, Tuple[str, ...]]:
    peers_sets: Dict[str, Set[str]] = {}
    for group in _BILINGUAL_CONCEPT_GROUPS:
        folded = [
            fold_german_unicode(t).replace("-", "").replace("_", "")
            for t in group
            if t
        ]
        unique = list(dict.fromkeys(f for f in folded if len(f) >= 2))
        for term in unique:
            s = peers_sets.setdefault(term, set())
            for other in unique:
                if other != term:
                    s.add(other)
    return {k: tuple(sorted(v)) for k, v in peers_sets.items()}


_CONCEPT_PEERS: Dict[str, Tuple[str, ...]] = _build_concept_peers()
_STOP_WORDS_FOLDED: Set[str] = {fold_german_unicode(w) for w in _STOP_WORDS}


def _damerau_levenshtein(a: str, b: str, max_dist: int) -> int:
    """Optimal string alignment distance with early exit if > max_dist."""
    la, lb = len(a), len(b)
    if abs(la - lb) > max_dist:
        return max_dist + 1
    if a == b:
        return 0
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev_prev: Optional[List[int]] = None
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        curr = [i] + [0] * lb
        row_min = i
        ai = a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ai == b[j - 1] else 1
            val = prev[j] + 1
            ins = curr[j - 1] + 1
            if ins < val:
                val = ins
            sub = prev[j - 1] + cost
            if sub < val:
                val = sub
            if (
                prev_prev is not None
                and i > 1
                and j > 1
                and ai == b[j - 2]
                and a[i - 2] == b[j - 1]
            ):
                trans = prev_prev[j - 2] + 1
                if trans < val:
                    val = trans
            curr[j] = val
            if val < row_min:
                row_min = val
        if row_min > max_dist:
            return max_dist + 1
        prev_prev = prev
        prev = curr
    return prev[lb]


def _word_trigrams(s: str) -> Set[str]:
    padded = f" {s} "
    if len(padded) < 3:
        return {padded}
    return {padded[i : i + 3] for i in range(len(padded) - 2)}


def _raw_trigrams(s: str) -> Set[str]:
    if len(s) < 3:
        return {s}
    return {s[i : i + 3] for i in range(len(s) - 2)}


def _fts_quote(term: str) -> str:
    return '"' + term.replace('"', '""') + '"'


def _build_fts_or_expr(exact_terms: Sequence[str], prefix_terms: Sequence[str]) -> str:
    parts: List[str] = []
    seen: Set[str] = set()
    for t in prefix_terms:
        clean = t.strip()
        if not clean:
            continue
        expr = f"{_fts_quote(clean)}*"
        if expr not in seen:
            seen.add(expr)
            parts.append(expr)
    for t in exact_terms:
        clean = t.strip()
        if not clean:
            continue
        q_exact = _fts_quote(clean)
        q_pref = f"{q_exact}*"
        if q_exact not in seen and q_pref not in seen:
            seen.add(q_exact)
            parts.append(q_exact)
    return " OR ".join(parts)


@dataclass(frozen=True)
class _VocabSnapshot:
    terms: Dict[str, int]
    total_docs: int
    fold_map: Dict[str, Tuple[str, ...]]
    strip_map: Dict[str, Tuple[str, ...]]
    trigrams_padded: Dict[str, Tuple[str, ...]]
    trigrams_raw: Dict[str, Tuple[str, ...]]
    version: int
    built_at: float


class VocabIndex:
    """In-memory trigram & umlaut lookup index over the redacted `messages_vocab` table."""

    def __init__(self, cooldown_s: float = _VOCAB_REBUILD_COOLDOWN_S) -> None:
        self._cooldown_s = max(0.0, float(cooldown_s))
        self._lock = threading.Lock()
        self._snapshot: Optional[_VocabSnapshot] = None
        self._building = False
        self._thread: Optional[threading.Thread] = None

    @property
    def snapshot(self) -> Optional[_VocabSnapshot]:
        return self._snapshot

    def is_ready(self) -> bool:
        return self._snapshot is not None

    def wait_idle(self, timeout: float = 2.0) -> None:
        th = self._thread
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=timeout)

    def maybe_refresh_async(self, db: Any) -> None:
        """Launch a single background rebuild if missing or stale past cooldown."""
        if db.is_closed():
            return
        cur_ver = db.fts_version()
        now = time.monotonic()
        with self._lock:
            if self._building:
                return
            snap = self._snapshot
            if snap is not None:
                if snap.version == cur_ver:
                    return
                if (now - snap.built_at) < self._cooldown_s:
                    return
            self._building = True

            def _runner() -> None:
                try:
                    self.rebuild_sync(db)
                finally:
                    with self._lock:
                        self._building = False

            th = threading.Thread(target=_runner, daemon=True, name="studio-vocab-build")
            self._thread = th
            th.start()

    def rebuild_sync(self, db: Any) -> Optional[_VocabSnapshot]:
        """Synchronously build a new immutable vocab snapshot from redacted messages_vocab."""
        if db.is_closed():
            return self._snapshot
        ver = db.fts_version()
        try:
            conn = db._get_conn()
            cnt_row = conn.execute("SELECT COUNT(*) FROM messages_fts").fetchone()
            total_docs = int(cnt_row[0]) if cnt_row else 0
            rows = conn.execute(
                "SELECT term, doc FROM messages_vocab ORDER BY doc DESC LIMIT ?",
                (_MAX_VOCAB_TERMS,),
            ).fetchall()
        except Exception:
            return self._snapshot

        terms: Dict[str, int] = {}
        fold_tmp: Dict[str, List[str]] = {}
        strip_tmp: Dict[str, List[str]] = {}
        tri_pad_tmp: Dict[str, List[str]] = {}
        tri_raw_tmp: Dict[str, List[str]] = {}

        for r in rows:
            term = str(r[0] or "").lower()
            if not term:
                continue
            doc = int(r[1] or 0)
            terms[term] = doc
            if len(term) < 2:
                continue
            f_term = fold_german_unicode(term)
            if f_term:
                fold_tmp.setdefault(f_term, []).append(term)
            s_term = _strip_diacritics(term)
            if s_term:
                strip_tmp.setdefault(s_term, []).append(term)
            if len(f_term) >= 3 and len(f_term) <= 48 and not f_term.isdigit():
                for g in _word_trigrams(f_term):
                    tri_pad_tmp.setdefault(g, []).append(term)
                if len(f_term) >= 5:
                    for g in _raw_trigrams(f_term):
                        tri_raw_tmp.setdefault(g, []).append(term)

        snap = _VocabSnapshot(
            terms=terms,
            total_docs=total_docs,
            fold_map={k: tuple(v) for k, v in fold_tmp.items()},
            strip_map={k: tuple(v) for k, v in strip_tmp.items()},
            trigrams_padded={k: tuple(v) for k, v in tri_pad_tmp.items()},
            trigrams_raw={k: tuple(v) for k, v in tri_raw_tmp.items()},
            version=ver,
            built_at=time.monotonic(),
        )
        self._snapshot = snap
        return snap


def _umlaut_variants(word: str, snap: Optional[_VocabSnapshot]) -> List[str]:
    low = word.lower()
    out: List[str] = [low]
    seen: Set[str] = {low}
    if snap is None:
        return out
    w_fold = fold_german_unicode(low)
    w_strip = _strip_diacritics(low)
    for t in snap.fold_map.get(w_fold, ()):
        if t not in seen:
            seen.add(t)
            out.append(t)
    for t in snap.strip_map.get(w_strip, ()):
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def _compound_variants(word: str, snap: Optional[_VocabSnapshot]) -> List[str]:
    if snap is None:
        return []
    w_fold = fold_german_unicode(word)
    if len(w_fold) < 5:
        return []
    grams = sorted(_raw_trigrams(w_fold), key=lambda g: len(snap.trigrams_raw.get(g, ())))
    if not grams or not snap.trigrams_raw.get(grams[0]):
        return []
    cands: Set[str] = set(snap.trigrams_raw[grams[0]])
    for g in grams[1:3]:
        post = snap.trigrams_raw.get(g)
        if not post:
            return []
        cands.intersection_update(post)
        if not cands:
            return []
    max_len = len(w_fold) + 28
    matches: List[Tuple[int, int, str]] = []
    for t in cands:
        t_fold = fold_german_unicode(t)
        if t_fold == w_fold or len(t_fold) > max_len:
            continue
        if w_fold in t_fold:
            # Prefer shorter compounds where query word is a major part, then higher df.
            matches.append((len(t_fold), -snap.terms.get(t, 0), t))
    matches.sort()
    return [t for _, _, t in matches[:8]]


def _typo_variants(
    word: str, snap: Optional[_VocabSnapshot], exact_df: int
) -> List[str]:
    if snap is None:
        return []
    w_fold = fold_german_unicode(word)
    if len(w_fold) < 4:
        return []
    # Only run typo correction when the word is rare or absent in the exact index.
    if exact_df > 2:
        return []
    max_dist = 1 if len(w_fold) < 8 else 2
    w_grams = _word_trigrams(w_fold)
    cand_counts: Dict[str, int] = {}
    for g in w_grams:
        post = snap.trigrams_padded.get(g)
        if not post or len(post) > 4000:
            continue
        for t in post:
            cand_counts[t] = cand_counts.get(t, 0) + 1
    if not cand_counts:
        return []
    min_shared = 1 if len(w_fold) <= 6 else max(2, len(w_grams) - 3 * max_dist)
    ranked_cands: List[Tuple[int, int, str]] = []
    lw = len(w_fold)
    for t, cnt in cand_counts.items():
        if cnt < min_shared:
            continue
        t_fold = fold_german_unicode(t)
        if t_fold == w_fold or abs(len(t_fold) - lw) > max_dist:
            continue
        ranked_cands.append((cnt, snap.terms.get(t, 0), t))
    ranked_cands.sort(reverse=True)
    hits: List[Tuple[int, int, str]] = []
    for _, df, t in ranked_cands[:80]:
        t_fold = fold_german_unicode(t)
        d = _damerau_levenshtein(w_fold, t_fold, max_dist)
        if 1 <= d <= max_dist:
            hits.append((d, -df, t))
    hits.sort()
    return [t for _, _, t in hits[:5]]


def _concept_variants(word: str, snap: Optional[_VocabSnapshot]) -> List[str]:
    w_fold = fold_german_unicode(word).replace("-", "").replace("_", "")
    raw_peers = _CONCEPT_PEERS.get(w_fold)
    if not raw_peers:
        return []
    if snap is None:
        return list(raw_peers[:4])
    df_cap = int(snap.total_docs * 0.25) if snap.total_docs >= 20 else 10**9
    matched: List[Tuple[int, str]] = []
    seen: Set[str] = {word.lower()}
    for p in raw_peers:
        real_terms = snap.fold_map.get(p) or snap.strip_map.get(p) or ()
        for t in real_terms:
            if t in seen:
                continue
            df = snap.terms.get(t, 0)
            if 0 < df <= df_cap:
                seen.add(t)
                matched.append((df, t))
    matched.sort(reverse=True)
    return [t for _, t in matched[:6]]


@dataclass
class _ExpandedWord:
    raw: str
    folded: str
    exact_terms: List[str]
    prefix_terms: List[str]
    compound_terms: List[str]
    typo_terms: List[str]
    concept_terms: List[str]
    all_terms_folded: Set[str]
    exact_df: int

    def variants_by_class(self) -> List[Tuple[float, str, List[str], List[str]]]:
        out: List[Tuple[float, str, List[str], List[str]]] = []
        out.append((_WEIGHT_EXACT, "exact", self.exact_terms, self.prefix_terms))
        if self.compound_terms:
            out.append((_WEIGHT_COMPOUND, "compound", self.compound_terms, []))
        if self.typo_terms:
            out.append((_WEIGHT_TYPO, "typo", self.typo_terms, []))
        if self.concept_terms:
            out.append((_WEIGHT_CONCEPT, "concept", self.concept_terms, []))
        return out


def _expand_query_words(
    raw_q: str, snap: Optional[_VocabSnapshot]
) -> Tuple[List[_ExpandedWord], List[Dict[str, str]]]:
    raw_tokens = _WORD_TOKEN_RE.findall(raw_q or "")
    if not raw_tokens:
        return [], []
    filtered: List[str] = []
    seen_low: Set[str] = set()
    for tok in raw_tokens:
        low = tok.lower()
        fld = fold_german_unicode(low)
        if len(low) < 2 or low in _STOP_WORDS or fld in _STOP_WORDS_FOLDED:
            continue
        if low in seen_low:
            continue
        seen_low.add(low)
        filtered.append(tok)
    if not filtered:
        # Fallback if the entire query consisted of stop words or 1-char tokens.
        for tok in raw_tokens:
            low = tok.lower()
            if low and low not in seen_low:
                seen_low.add(low)
                filtered.append(tok)
    filtered = filtered[:_MAX_QUERY_WORDS]

    # Prune extremely common words (> 25% of messages) unless nothing else remains.
    if snap is not None and snap.total_docs >= 20:
        cap = snap.total_docs * 0.25
        rare: List[str] = []
        for tok in filtered:
            u_vars = _umlaut_variants(tok, snap)
            best_df = max((snap.terms.get(t, 0) for t in u_vars), default=0)
            if best_df <= cap:
                rare.append(tok)
        if rare:
            filtered = rare

    expanded: List[_ExpandedWord] = []
    corrections: List[Dict[str, str]] = []
    for tok in filtered:
        low = tok.lower()
        u_vars = _umlaut_variants(low, snap)
        exact_df = max((snap.terms.get(t, 0) for t in u_vars), default=0) if snap else 0
        exact_terms: List[str] = []
        prefix_terms: List[str] = []
        for t in u_vars:
            if len(t) >= 3:
                prefix_terms.append(t)
            else:
                exact_terms.append(t)
        comp_terms = _compound_variants(low, snap)
        typo_terms = _typo_variants(low, snap, exact_df)
        conc_terms = _concept_variants(low, snap)
        if exact_df == 0 and typo_terms:
            corrections.append({"from": tok, "to": typo_terms[0]})

        all_fld: Set[str] = {fold_german_unicode(t) for t in u_vars}
        all_fld.update(fold_german_unicode(t) for t in comp_terms)
        all_fld.update(fold_german_unicode(t) for t in typo_terms)
        all_fld.update(fold_german_unicode(t) for t in conc_terms)

        expanded.append(
            _ExpandedWord(
                raw=tok,
                folded=fold_german_unicode(low),
                exact_terms=exact_terms,
                prefix_terms=prefix_terms,
                compound_terms=comp_terms,
                typo_terms=typo_terms,
                concept_terms=conc_terms,
                all_terms_folded=all_fld,
                exact_df=exact_df,
            )
        )
    return expanded, corrections


def _scope_sql(scope: str, include_archived: bool) -> Tuple[str, List[Any]]:
    clauses: List[str] = []
    params: List[Any] = []
    if not include_archived:
        clauses.append("c.archived = 0")
    sc = (scope or "all").strip()
    if sc == "free":
        clauses.append("c.project_id IS NULL")
    elif sc and sc != "all":
        clauses.append("c.project_id = ?")
        params.append(sc)
    return (" AND ".join(clauses) if clauses else "1=1"), params


def _title_match_score(title: str, expanded: Sequence[_ExpandedWord]) -> float:
    if not title or not expanded:
        return 0.0
    title_low = title.lower()
    title_tokens = [t for t in _WORD_TOKEN_RE.findall(title_low) if t]
    title_folded = [fold_german_unicode(t) for t in title_tokens]
    title_stripped = [_strip_diacritics(t) for t in title_tokens]
    if not title_folded:
        return 0.0
    title_set = set(title_folded) | set(title_stripped)
    total = 0.0
    for ew in expanded:
        best_w = 0.0
        ew_strip = _strip_diacritics(ew.raw)
        if ew.folded in title_set or ew_strip in title_set:
            best_w = _WEIGHT_EXACT
        elif len(ew.folded) >= 3 and any(tf.startswith(ew.folded) for tf in title_folded):
            best_w = _WEIGHT_EXACT
        elif len(ew.folded) >= 5 and any(ew.folded in tf for tf in title_folded):
            best_w = _WEIGHT_COMPOUND
        if best_w < _WEIGHT_COMPOUND and ew.compound_terms:
            if any(fold_german_unicode(t) in title_set for t in ew.compound_terms):
                best_w = max(best_w, _WEIGHT_COMPOUND)
        if best_w < _WEIGHT_TYPO and ew.typo_terms:
            if any(fold_german_unicode(t) in title_set for t in ew.typo_terms):
                best_w = max(best_w, _WEIGHT_TYPO)
        if best_w < _WEIGHT_CONCEPT and ew.concept_terms:
            if any(fold_german_unicode(t) in title_set for t in ew.concept_terms):
                best_w = max(best_w, _WEIGHT_CONCEPT)
        total += best_w
    if total <= 0.0:
        return 0.0
    return total / float(len(expanded))


def _terms_adjacent_in_text(text: str, matched_word_sets: Sequence[Set[str]]) -> bool:
    """Return True if any two distinct matched query words occur adjacent in text."""
    if len(matched_word_sets) < 2 or not text:
        return False
    toks = [fold_german_unicode(m.group(0)) for m in _WORD_TOKEN_RE.finditer(text)]
    if len(toks) < 2:
        return False
    prev_hits: Set[int] = set()
    for tok in toks:
        cur_hits: Set[int] = set()
        for idx, tset in enumerate(matched_word_sets):
            if tok in tset or any(len(t) >= 3 and tok.startswith(t) for t in tset):
                cur_hits.add(idx)
        if cur_hits and prev_hits:
            for a in prev_hits:
                for b in cur_hits:
                    if a != b:
                        return True
        prev_hits = cur_hits
    return False


def _make_snippet(
    text: str,
    highlight_terms: Sequence[str],
    *,
    max_len: int = 210,
) -> Tuple[str, bool]:
    """Build redacted snippet centered on first match with \\x02..\\x03 markers.

    Returns (snippet_str, matched_bool).
    """
    clean = re.sub(r"\s+", " ", str(text or "")).strip()
    if not clean:
        return "", False
    # Build folded lookup patterns sorted longest-first for clean highlighting.
    uniq_terms: List[str] = []
    seen_t: Set[str] = set()
    for t in highlight_terms:
        low = t.strip().lower()
        fld = fold_german_unicode(low)
        if len(low) >= 2 and fld not in seen_t:
            seen_t.add(fld)
            uniq_terms.append(low)
    # Match word spans and compare folded forms so umlaut variants highlight accurately.
    first_span: Optional[Tuple[int, int]] = None
    spans: List[Tuple[int, int]] = []
    folded_targets = {fold_german_unicode(t) for t in uniq_terms}
    stripped_targets = {_strip_diacritics(t) for t in uniq_terms}
    prefix_targets = [ft for ft in folded_targets if len(ft) >= 3]
    for m in _WORD_TOKEN_RE.finditer(clean):
        tok = m.group(0)
        tf = fold_german_unicode(tok)
        ts = _strip_diacritics(tok)
        hit = (tf in folded_targets) or (ts in stripped_targets)
        if not hit and prefix_targets:
            for pt in prefix_targets:
                if tf.startswith(pt):
                    hit = True
                    break
        if hit:
            if first_span is None:
                first_span = (m.start(), m.end())
            spans.append((m.start(), m.end()))
    if not spans:
        return (clean[: max_len - 1] + "…" if len(clean) > max_len else clean), False

    assert first_span is not None
    center = (first_span[0] + first_span[1]) // 2
    half = max_len // 2
    start = max(0, center - half)
    end = min(len(clean), start + max_len)
    if end - start < max_len:
        start = max(0, end - max_len)
    if start > 0:
        sp = clean.find(" ", start, min(len(clean), start + 18))
        if sp != -1 and sp < first_span[0]:
            start = sp + 1
    if end < len(clean):
        sp = clean.rfind(" ", max(first_span[1], end - 18), end)
        if sp != -1:
            end = sp

    parts: List[str] = []
    if start > 0:
        parts.append("… ")
    cursor = start
    for s, e in spans:
        if e <= start:
            continue
        if s >= end:
            break
        cs = max(s, start)
        ce = min(e, end)
        if cs > cursor:
            parts.append(clean[cursor:cs])
        parts.append(HL_START)
        parts.append(clean[cs:ce])
        parts.append(HL_END)
        cursor = ce
    if cursor < end:
        parts.append(clean[cursor:end])
    if end < len(clean):
        parts.append(" …")
    return "".join(parts), True


def _make_symbol_snippet(text: str, raw_q: str, max_len: int = 210) -> str:
    clean = re.sub(r"\s+", " ", str(text or "")).strip()
    if not clean:
        return ""
    idx = clean.lower().find(raw_q.lower())
    if idx < 0:
        return clean[: max_len - 1] + "…" if len(clean) > max_len else clean
    half = max_len // 2
    start = max(0, idx - half)
    end = min(len(clean), start + max_len)
    end_hit = idx + len(raw_q)
    out = ("… " if start > 0 else "")
    out += clean[start:idx] + HL_START + clean[idx:min(end, end_hit)] + HL_END + clean[min(end, end_hit):end]
    if end < len(clean):
        out += " …"
    return out


def _search_memories(
    db: Any,
    expanded: Sequence[_ExpandedWord],
    scope: str,
    now_ts: float,
    limit: int = 5,
) -> List[Dict[str, Any]]:
    if not expanded:
        return []
    conn = db._get_conn()
    all_exact: List[str] = []
    all_pref: List[str] = []
    for ew in expanded:
        all_exact.extend(ew.exact_terms)
        all_exact.extend(ew.compound_terms)
        all_exact.extend(ew.typo_terms)
        all_exact.extend(ew.concept_terms)
        all_pref.extend(ew.prefix_terms)
    expr = _build_fts_or_expr(all_exact, all_pref)
    if not expr:
        return []
    sc = (scope or "all").strip()
    sc_clauses = [
        "m.status = 'active'",
        "m.valid_to IS NULL",
        "(m.expires_at IS NULL OR m.expires_at >= ?)",
    ]
    params: List[Any] = [expr, now_ts]
    if sc == "free":
        sc_clauses.append("m.project_id IS NULL")
    elif sc and sc != "all":
        sc_clauses.append("m.project_id = ?")
        params.append(sc)
    params.append(max(1, int(limit)))
    try:
        rows = conn.execute(
            f"""
            SELECT m.id, m.title, m.source_chat_id, m.source_message_id,
                   memories_fts.content AS fts_content,
                   bm25(memories_fts) AS rank
            FROM memories_fts
            JOIN memories m ON m.id = memories_fts.memory_id
            WHERE memories_fts MATCH ? AND {' AND '.join(sc_clauses)}
            ORDER BY rank ASC
            LIMIT ?
            """,
            params,
        ).fetchall()
    except sqlite3.OperationalError:
        return []
    hl_terms = [t for ew in expanded for t in (ew.exact_terms + ew.prefix_terms + ew.compound_terms + ew.typo_terms + ew.concept_terms)]
    out: List[Dict[str, Any]] = []
    for r in rows:
        snip, _ = _make_snippet(str(r["fts_content"] or ""), hl_terms, max_len=160)
        out.append(
            {
                "memory_id": str(r["id"]),
                "title": redact_secrets(str(r["title"] or "")),
                "chat_id": r["source_chat_id"],
                "message_id": r["source_message_id"],
                "snippet": snip,
            }
        )
    return out


def _find_related_chats(
    db: Any,
    top_text: str,
    exclude_chat_ids: Set[str],
    scope: str,
    include_archived: bool,
    snap: Optional[_VocabSnapshot],
    limit: int = 3,
) -> List[Dict[str, Any]]:
    if not top_text:
        return []
    conn = db._get_conn()
    symbols = extract_exact_symbols(top_text)
    rare_syms: List[Tuple[int, str]] = []
    seen_sym: Set[str] = set()
    for sym, weight in symbols:
        if weight < 3.0 or len(sym) < 3:
            continue
        clean_sym = sym.strip().lower()
        if clean_sym in seen_sym or clean_sym.isdigit():
            continue
        seen_sym.add(clean_sym)
        if clean_sym.isalnum() and snap is not None:
            df = snap.terms.get(clean_sym, 0)
        else:
            if len(rare_syms) >= 6:
                continue
            try:
                r = conn.execute(
                    "SELECT COUNT(*) FROM messages_fts WHERE messages_fts MATCH ?",
                    (_fts_quote(clean_sym),),
                ).fetchone()
                df = int(r[0]) if r else 0
            except sqlite3.OperationalError:
                df = 0
        if 2 <= df <= 20:
            rare_syms.append((df, clean_sym))
    rare_syms.sort()
    chosen = rare_syms[:3]
    if not chosen:
        return []

    where_sql, scope_params = _scope_sql(scope, include_archived)
    out: List[Dict[str, Any]] = []
    seen_chats = set(exclude_chat_ids)
    for _df, sym in chosen:
        if len(out) >= limit:
            break
        try:
            rows = conn.execute(
                f"""
                SELECT DISTINCT c.id, c.title
                FROM messages_fts
                JOIN chats c ON c.id = messages_fts.chat_id
                WHERE messages_fts MATCH ? AND {where_sql}
                LIMIT 10
                """,
                [_fts_quote(sym)] + scope_params,
            ).fetchall()
        except sqlite3.OperationalError:
            continue
        for r in rows:
            cid = str(r["id"])
            if cid in seen_chats:
                continue
            seen_chats.add(cid)
            out.append({"chat_id": cid, "title": str(r["title"] or ""), "via": sym})
            if len(out) >= limit:
                break
    return out


def _compute_scope_counts(
    conn: sqlite3.Connection,
    or_expr: str,
    raw_q: str,
    active_project_id: Optional[str],
    include_archived: bool,
    *,
    is_symbol_only: bool = False,
) -> Dict[str, int]:
    arch_sql = "1=1" if include_archived else "c.archived = 0"
    matched_chats: Dict[str, Optional[str]] = {}
    if is_symbol_only:
        like_q = f"%{raw_q}%"
        rows = conn.execute(
            f"""
            SELECT DISTINCT c.id, c.project_id
            FROM messages_fts
            JOIN chats c ON c.id = messages_fts.chat_id
            WHERE (messages_fts.content LIKE ? OR messages_fts.reasoning_content LIKE ?)
              AND {arch_sql}
            LIMIT 1000
            """,
            (like_q, like_q),
        ).fetchall()
        for r in rows:
            matched_chats[str(r["id"])] = r["project_id"]
    elif or_expr:
        try:
            rows = conn.execute(
                f"""
                SELECT DISTINCT c.id, c.project_id
                FROM messages_fts
                JOIN chats c ON c.id = messages_fts.chat_id
                WHERE messages_fts MATCH ? AND {arch_sql}
                LIMIT 1000
                """,
                (or_expr,),
            ).fetchall()
            for r in rows:
                matched_chats[str(r["id"])] = r["project_id"]
        except sqlite3.OperationalError:
            pass
    t_rows = conn.execute(
        f"SELECT c.id, c.project_id FROM chats c WHERE c.title LIKE ? AND {arch_sql} LIMIT 200",
        (f"%{raw_q}%",),
    ).fetchall()
    for r in t_rows:
        matched_chats[str(r["id"])] = r["project_id"]

    n_all = len(matched_chats)
    n_free = sum(1 for pid in matched_chats.values() if pid is None)
    if active_project_id:
        n_proj = sum(1 for pid in matched_chats.values() if pid == active_project_id)
    else:
        n_proj = sum(1 for pid in matched_chats.values() if pid is not None)
    return {"all": n_all, "project": n_proj, "free": n_free}


def search_chats(
    db: Any,
    q: str,
    *,
    scope: str = "all",
    limit: int = 30,
    include_archived: bool = False,
    active_project_id: Optional[str] = None,
    sync_vocab_if_empty: bool = False,
) -> Dict[str, Any]:
    """Run ranked redacted chat search with vocabulary expansion, memory hits, and related chats."""
    t0 = time.perf_counter()
    raw_q = (q or "").strip()
    eff_limit = max(1, min(100, int(limit or 30)))
    sc = (scope or "all").strip() or "all"
    if sc not in ("all", "free") and not active_project_id:
        active_project_id = sc

    empty_resp: Dict[str, Any] = {
        "took_ms": 0.0,
        "scope_counts": {"all": 0, "project": 0, "free": 0},
        "corrections": [],
        "results": [],
        "memories": [],
        "related": [],
    }
    if not raw_q:
        return empty_resp

    vocab: VocabIndex = db.get_vocab_index()
    if sync_vocab_if_empty and not vocab.is_ready():
        vocab.rebuild_sync(db)
    else:
        vocab.maybe_refresh_async(db)
    snap = vocab.snapshot

    conn = db._get_conn()
    where_sql, scope_params = _scope_sql(sc, include_archived)
    now_ts = time.time()

    expanded, corrections = _expand_query_words(raw_q, snap)

    # Symbol-only fallback: scan ONLY the redacted messages_fts columns + chat titles!
    if not expanded:
        like_q = f"%{raw_q}%"
        rows = conn.execute(
            f"""
            SELECT messages_fts.message_id, messages_fts.chat_id,
                   messages_fts.content AS fts_content,
                   messages_fts.reasoning_content AS fts_reasoning,
                   c.title, c.project_id, c.updated_at,
                   COALESCE(p.name, '') AS project_name
            FROM messages_fts
            JOIN chats c ON c.id = messages_fts.chat_id
            LEFT JOIN projects p ON p.id = c.project_id
            WHERE (messages_fts.content LIKE ? OR messages_fts.reasoning_content LIKE ?)
              AND {where_sql}
            ORDER BY c.updated_at DESC
            LIMIT 200
            """,
            [like_q, like_q] + scope_params,
        ).fetchall()
        title_rows = conn.execute(
            f"""
            SELECT c.id AS chat_id, c.title, c.project_id, c.updated_at,
                   COALESCE(p.name, '') AS project_name
            FROM chats c
            LEFT JOIN projects p ON p.id = c.project_id
            WHERE c.title LIKE ? AND {where_sql}
            ORDER BY c.updated_at DESC
            LIMIT 100
            """,
            [like_q] + scope_params,
        ).fetchall()
        by_chat: Dict[str, Dict[str, Any]] = {}
        msg_ids = [str(r["message_id"]) for r in rows]
        meta_map: Dict[str, Tuple[int, str, str]] = {}
        if msg_ids:
            ph = ",".join("?" for _ in msg_ids)
            for mr in conn.execute(
                f"SELECT id, seq, role, origin_message_id FROM messages WHERE id IN ({ph})",
                msg_ids,
            ).fetchall():
                meta_map[str(mr["id"])] = (
                    int(mr["seq"]),
                    str(mr["role"]),
                    str(mr["origin_message_id"] or mr["id"]),
                )
        for r in rows:
            cid = str(r["chat_id"])
            entry = by_chat.setdefault(
                cid,
                {
                    "kind": "chat",
                    "chat_id": cid,
                    "title": str(r["title"] or ""),
                    "project_name": str(r["project_name"] or ""),
                    "project_id": r["project_id"],
                    "updated_at": float(r["updated_at"] or 0.0),
                    "hits": [],
                    "more_hits": 0,
                    "branch_copies": 0,
                },
            )
            mid = str(r["message_id"])
            seq, role, _orig = meta_map.get(mid, (0, "user", mid))
            in_content = raw_q.lower() in str(r["fts_content"] or "").lower()
            field = "content" if in_content else "reasoning_content"
            raw_txt = str(r["fts_content"] if in_content else r["fts_reasoning"] or "")
            entry["hits"].append(
                {
                    "message_id": mid,
                    "seq": seq,
                    "role": role,
                    "field": field,
                    "source": "THINK" if field == "reasoning_content" else ("USER" if role == "user" else "ANSWER"),
                    "snippet": _make_symbol_snippet(raw_txt, raw_q),
                }
            )
        for r in title_rows:
            cid = str(r["chat_id"])
            by_chat.setdefault(
                cid,
                {
                    "kind": "chat",
                    "chat_id": cid,
                    "title": str(r["title"] or ""),
                    "project_name": str(r["project_name"] or ""),
                    "project_id": r["project_id"],
                    "updated_at": float(r["updated_at"] or 0.0),
                    "hits": [],
                    "more_hits": 0,
                    "branch_copies": 0,
                },
            )
        results = list(by_chat.values())
        for item in results:
            if len(item["hits"]) > 1:
                item["more_hits"] = len(item["hits"]) - 1
                item["hits"] = item["hits"][:1]
        results.sort(key=lambda x: x["updated_at"], reverse=True)
        results = results[:eff_limit]
        counts = _compute_scope_counts(
            conn, "", raw_q, active_project_id, include_archived, is_symbol_only=True
        )
        for item in results:
            item.pop("project_id", None)
        return {
            "took_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "scope_counts": counts,
            "corrections": [],
            "results": results,
            "memories": [],
            "related": [],
        }

    # Main FTS5 + expanded-variant pass.
    # msg_word_scores[message_id][word_idx] = best weighted -bm25
    msg_word_scores: Dict[str, Dict[int, float]] = {}
    msg_chat: Dict[str, str] = {}
    chat_meta: Dict[str, Tuple[str, Optional[str], str, float, Optional[str]]] = {}
    all_or_exact: List[str] = []
    all_or_pref: List[str] = []

    for w_idx, ew in enumerate(expanded):
        for weight, _cls_name, exact_ts, pref_ts in ew.variants_by_class():
            all_or_exact.extend(exact_ts)
            all_or_pref.extend(pref_ts)
            expr = _build_fts_or_expr(exact_ts, pref_ts)
            if not expr:
                continue
            try:
                rows = conn.execute(
                    f"""
                    SELECT messages_fts.message_id, messages_fts.chat_id,
                           bm25(messages_fts, 1.0, 0.3, 0.0, 0.0) AS bm,
                           c.title, c.project_id, c.updated_at, c.parent_chat_id,
                           COALESCE(p.name, '') AS project_name
                    FROM messages_fts
                    JOIN chats c ON c.id = messages_fts.chat_id
                    LEFT JOIN projects p ON p.id = c.project_id
                    WHERE messages_fts MATCH ? AND {where_sql}
                    ORDER BY bm ASC
                    LIMIT ?
                    """,
                    [expr] + scope_params + [_FTS_CANDIDATE_LIMIT],
                ).fetchall()
            except sqlite3.OperationalError:
                continue
            for r in rows:
                mid = str(r["message_id"])
                cid = str(r["chat_id"])
                raw_bm = float(r["bm"]) if r["bm"] is not None else 0.0
                pos_bm = max(1e-4, -raw_bm) if raw_bm < 0.0 else 1e-4
                w_score = weight * pos_bm
                wmap = msg_word_scores.get(mid)
                if wmap is None:
                    msg_word_scores[mid] = {w_idx: w_score}
                    msg_chat[mid] = cid
                else:
                    if w_score > wmap.get(w_idx, 0.0):
                        wmap[w_idx] = w_score
                if cid not in chat_meta:
                    chat_meta[cid] = (
                        str(r["title"] or ""),
                        r["project_id"],
                        str(r["project_name"] or ""),
                        float(r["updated_at"] or 0.0),
                        r["parent_chat_id"],
                    )

    # Also catch title matches (including chats with zero message matches).
    title_or_terms: Set[str] = set()
    for ew in expanded:
        title_or_terms.add(ew.raw)
        title_or_terms.update(ew.exact_terms)
        title_or_terms.update(ew.prefix_terms)
        title_or_terms.update(ew.compound_terms)
        title_or_terms.update(ew.typo_terms)
        title_or_terms.update(ew.concept_terms)
    t_terms_list = sorted(t for t in title_or_terms if len(t) >= 2)[:16]
    if t_terms_list:
        t_where = " OR ".join("c.title LIKE ?" for _ in t_terms_list)
        t_params = [f"%{t}%" for t in t_terms_list]
        for r in conn.execute(
            f"""
            SELECT c.id, c.title, c.project_id, c.updated_at, c.parent_chat_id,
                   COALESCE(p.name, '') AS project_name
            FROM chats c
            LEFT JOIN projects p ON p.id = c.project_id
            WHERE ({t_where}) AND {where_sql}
            LIMIT 150
            """,
            t_params + scope_params,
        ).fetchall():
            cid = str(r["id"])
            if cid not in chat_meta:
                chat_meta[cid] = (
                    str(r["title"] or ""),
                    r["project_id"],
                    str(r["project_name"] or ""),
                    float(r["updated_at"] or 0.0),
                    r["parent_chat_id"],
                )

    n_words = max(1, len(expanded))
    # Score messages with squared coverage; check adjacency boost on top multi-word candidates only.
    prelim_msgs: List[Tuple[float, str, str, Dict[int, float]]] = []
    for mid, wmap in msg_word_scores.items():
        cov = len(wmap) / float(n_words)
        base = sum(wmap.values()) * (cov * cov)
        prelim_msgs.append((base, mid, msg_chat[mid], wmap))
    prelim_msgs.sort(key=lambda x: x[0], reverse=True)

    adj_check_ids = [mid for _s, mid, _c, wmap in prelim_msgs[:80] if len(wmap) >= 2]
    adj_texts: Dict[str, str] = {}
    if adj_check_ids:
        ph = ",".join("?" for _ in adj_check_ids)
        for r in conn.execute(
            f"SELECT message_id, content FROM messages_fts WHERE message_id IN ({ph})",
            adj_check_ids,
        ).fetchall():
            adj_texts[str(r["message_id"])] = str(r["content"] or "")

    chat_msg_scores: Dict[str, List[Tuple[float, str]]] = {}
    for base, mid, cid, wmap in prelim_msgs:
        score = base
        if len(wmap) >= 2 and mid in adj_texts:
            matched_sets = [expanded[i].all_terms_folded for i in wmap.keys()]
            if _terms_adjacent_in_text(adj_texts[mid], matched_sets):
                score *= 1.3
        chat_msg_scores.setdefault(cid, []).append((score, mid))

    # Aggregate chat score with recency multiplier (pinning does NOT affect ranking).
    ranked_chats: List[Tuple[float, str, List[Tuple[float, str]]]] = []
    for cid, (title, _pid, _pname, updated_at, _parent_cid) in chat_meta.items():
        m_list = chat_msg_scores.get(cid, [])
        m_list.sort(key=lambda x: x[0], reverse=True)
        best = m_list[0][0] if len(m_list) >= 1 else 0.0
        second = m_list[1][0] if len(m_list) >= 2 else 0.0
        third = m_list[2][0] if len(m_list) >= 3 else 0.0
        t_score = _title_match_score(title, expanded)
        c_raw = best + 0.2 * second + 0.1 * third + 1.5 * t_score
        if c_raw <= 0.0:
            continue
        age_days = max(0.0, (now_ts - updated_at) / 86400.0)
        final = c_raw * (1.0 + 0.15 * (2.0 ** (-age_days / 30.0)))
        ranked_chats.append((final, cid, m_list))
    # Prefer original (non-branch) chat on identical/near-identical score ties so branch copies merge into parent.
    ranked_chats.sort(key=lambda x: (round(x[0], 3), 1 if chat_meta[x[1]][4] is None else 0, x[0]), reverse=True)

    # Fetch redacted messages_fts content + messages metadata ONLY for top candidates (for snippets & branch dedup).
    inspect_chats = ranked_chats[: min(len(ranked_chats), max(eff_limit * 2, 40))]
    fetch_mids: List[str] = []
    for idx_c, (_score, _cid, m_list) in enumerate(inspect_chats):
        for _ms, mid in m_list[: (5 if idx_c < 10 else 3)]:
            fetch_mids.append(mid)
    fetch_mids = list(dict.fromkeys(fetch_mids))

    fts_text_map: Dict[str, Tuple[str, str]] = {}
    msg_info_map: Dict[str, Tuple[int, str, str]] = {}
    if fetch_mids:
        ph = ",".join("?" for _ in fetch_mids)
        for r in conn.execute(
            f"SELECT message_id, content, reasoning_content FROM messages_fts WHERE message_id IN ({ph})",
            fetch_mids,
        ).fetchall():
            fts_text_map[str(r["message_id"])] = (
                str(r["content"] or ""),
                str(r["reasoning_content"] or ""),
            )
        for r in conn.execute(
            f"SELECT id, seq, role, origin_message_id FROM messages WHERE id IN ({ph})",
            fetch_mids,
        ).fetchall():
            msg_info_map[str(r["id"])] = (
                int(r["seq"]),
                str(r["role"]),
                str(r["origin_message_id"] or r["id"]),
            )

    hl_terms: List[str] = []
    for ew in expanded:
        hl_terms.extend(ew.exact_terms)
        hl_terms.extend(ew.prefix_terms)
        hl_terms.extend(ew.compound_terms)
        hl_terms.extend(ew.typo_terms)
        hl_terms.extend(ew.concept_terms)

    # Merge branch duplicates via origin_message_id and emit top limit results.
    results: List[Dict[str, Any]] = []
    origin_owner: Dict[str, Dict[str, Any]] = {}
    top_hit_text = ""

    for _score, cid, m_list in inspect_chats:
        title, _pid, pname, updated_at, _parent_cid = chat_meta[cid]
        if m_list:
            # Prefer a content hit (ANSWER/USER) over a reasoning_content-only (THINK) hit
            # so search previews show the visible chat answer rather than internal English reasoning.
            chosen_mid = m_list[0][1]
            chosen_field = "content"
            chosen_snippet = ""
            chosen_hit_ct = False
            fallback_mid = m_list[0][1]
            fallback_field = "content"
            fallback_snippet = ""
            for idx_m, (_ms, cand_mid) in enumerate(m_list[:5]):
                fts_ct_c, fts_rc_c = fts_text_map.get(cand_mid, ("", ""))
                clean_ct_c = _LEGACY_THINK_BLOCK_RE.sub(" ", fts_ct_c).strip() if "[THINK]" in fts_ct_c else fts_ct_c
                snip_ct_c, hit_ct_c = _make_snippet(clean_ct_c, hl_terms)
                if hit_ct_c:
                    chosen_mid = cand_mid
                    chosen_field = "content"
                    chosen_snippet = snip_ct_c
                    chosen_hit_ct = True
                    break
                if idx_m == 0:
                    rc_source = fts_rc_c or (fts_ct_c if "[THINK]" in fts_ct_c else "")
                    snip_rc_c, hit_rc_c = _make_snippet(rc_source, hl_terms)
                    fallback_mid = cand_mid
                    fallback_field = "reasoning_content" if hit_rc_c else "content"
                    fallback_snippet = snip_rc_c if hit_rc_c else snip_ct_c
            top_mid = chosen_mid if chosen_hit_ct else fallback_mid
            field = chosen_field if chosen_hit_ct else fallback_field
            snippet = chosen_snippet if chosen_hit_ct else fallback_snippet
            seq, role, orig_id = msg_info_map.get(top_mid, (0, "user", top_mid))
            if orig_id in origin_owner:
                origin_owner[orig_id]["branch_copies"] += 1
                continue
            fts_ct, fts_rc = fts_text_map.get(top_mid, ("", ""))
            if chosen_hit_ct or not fts_rc:
                if not top_hit_text:
                    extra_rc = []
                    for _ms2, mid2 in m_list[:2]:
                        c2, r2 = fts_text_map.get(mid2, ("", ""))
                        if c2:
                            extra_rc.append(c2)
                        elif r2:
                            extra_rc.append(r2)
                    top_hit_text = "\n".join(extra_rc)
            else:
                if not top_hit_text:
                    top_hit_text = fts_rc if field == "reasoning_content" else fts_ct
            hit_source = "THINK" if field == "reasoning_content" else ("USER" if role == "user" else "ANSWER")
            entry: Dict[str, Any] = {
                "kind": "chat",
                "chat_id": cid,
                "title": title,
                "project_name": pname,
                "updated_at": updated_at,
                "hits": [
                    {
                        "message_id": top_mid,
                        "seq": seq,
                        "role": role,
                        "field": field,
                        "source": hit_source,
                        "snippet": snippet,
                    }
                ],
                "more_hits": max(0, len(m_list) - 1),
                "branch_copies": 0,
            }
            origin_owner[orig_id] = entry
        else:
            entry = {
                "kind": "chat",
                "chat_id": cid,
                "title": title,
                "project_name": pname,
                "updated_at": updated_at,
                "hits": [],
                "more_hits": 0,
                "branch_copies": 0,
            }
        results.append(entry)
        if len(results) >= eff_limit:
            break

    # Scope counts: zero extra queries when scope == 'all' and all matching chats are in chat_meta.
    if sc == "all":
        n_all = len(ranked_chats)
        n_free = sum(1 for _s, cid, _m in ranked_chats if chat_meta[cid][1] is None)
        if active_project_id:
            n_proj = sum(1 for _s, cid, _m in ranked_chats if chat_meta[cid][1] == active_project_id)
        else:
            n_proj = sum(1 for _s, cid, _m in ranked_chats if chat_meta[cid][1] is not None)
        scope_counts = {"all": n_all, "project": n_proj, "free": n_free}
    else:
        or_expr = _build_fts_or_expr(all_or_exact, all_or_pref)
        scope_counts = _compute_scope_counts(
            conn, or_expr, raw_q, active_project_id, include_archived, is_symbol_only=False
        )

    memories = _search_memories(db, expanded, sc, now_ts, limit=5)
    result_cids = {r["chat_id"] for r in results}
    related = _find_related_chats(
        db, top_hit_text, result_cids, sc, include_archived, snap, limit=3
    )

    return {
        "took_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "scope_counts": scope_counts,
        "corrections": corrections,
        "results": results,
        "memories": memories,
        "related": related,
    }
