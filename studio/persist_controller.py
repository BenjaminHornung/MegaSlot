"""PERSIST v3 Controller for MegaSlot Studio (pure logic, zero UI/HTTP deps).

Implements the PERSIST v3 specification ("PERSIST: schneller und besser als max"):
  1. Turn 0 starts byte-identical to `max` (no contract line, no extra tools, no cue injection).
  2. First answer is kept as incumbent (never lost) and only replaced with documented evidence:
       - Executable tasks (`exec`): strict superset on fixed prompt-derived checks; self-written
         tests count only after failing on an intentionally broken variant (`broken_variant_failed`)
         and require a second independent derivation (`independent_second_derivation`) before swap.
       - Comparable tasks (`vgl`): majority race with `K_LEAD = 3` vote lead (first vote = max).
       - Free-text tasks (`frei`): at most ONE pre-committed pairwise comparison; goal met after
         2 consecutive clean critique passes with zero unfulfilled requirements.
  3. No round/tool cap: loops never end a turn — they discard the looped round and escalate
     checkpoint restarts (1: new seed, 2: rewind 1 round, 3: compaction + audit protocol).
  4. Measured dynamic deadline reserve:
       T_Reserve = 1.25 * (ans_tok / decode_rate + new_prompt_tok / prefill_rate)
     `persistent_timeout_s = remaining - reserve`, `max_tokens` derived from free context.
  5. Append-only review messages (`role="user"`, origin `"persist_controller"`) with concrete
     findings only — no markers, no retroactive history stripping.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple

TASK_EXECUTABLE = "exec"
TASK_COMPARABLE = "vgl"
TASK_FREE_TEXT = "frei"
VALID_TASK_TYPES = frozenset({TASK_EXECUTABLE, TASK_COMPARABLE, TASK_FREE_TEXT})

K_LEAD = 3
FREE_TEXT_CLEAN_STREAK_TARGET = 2
RESERVE_SAFETY_MARGIN = 1.25
DEFAULT_DECODE_TOK_S = 35.0
DEFAULT_PREFILL_TOK_S = 785.0
DEFAULT_PERSIST_DEADLINE_S = 1800.0
PERSIST_COMPACTION_CTX_RATIO = 0.75
MAX_CHECKPOINT_ESCALATION = 3
EARLY_EXIT_P_CLOSE_FLOOR = 0.04
MIN_CALIBRATION_TURNS = 300
RECOMMENDED_CALIBRATION_TURNS = 600
DEFAULT_EVALUE_EPS = 0.05


def _log_beta(x: float, y: float) -> float:
    return math.lgamma(x) + math.lgamma(y) - math.lgamma(x + y)


def beta_mixture_e_value(
    n_lead: int,
    n_runner_up: int,
    *,
    a: float = 0.5,
    b: float = 0.5,
) -> float:
    """Anytime-valid Beta-Mixture E-Value (arXiv:2612.04034, Jeffreys prior a=b=0.5).

    E_m = 2^m * B(a + n_lead, b + n_runner_up) / B(a, b), where m = n_lead + n_runner_up.
    By Ville's inequality, stopping when E_m >= 1/eps guarantees P_H0(false stop at ANY t) <= eps.
    """
    nl = max(0, int(n_lead))
    nr = max(0, int(n_runner_up))
    m = nl + nr
    if m == 0:
        return 1.0
    log_e = m * math.log(2.0) + _log_beta(a + nl, b + nr) - _log_beta(a, b)
    return math.exp(min(log_e, 700.0))


def beta_mixture_should_stop(
    n_lead: int,
    n_runner_up: int,
    *,
    eps: float = DEFAULT_EVALUE_EPS,
    a: float = 0.5,
    b: float = 0.5,
) -> Tuple[bool, float]:
    """Return `(should_stop, e_value)` for anytime-valid majority stopping."""
    ev = beta_mixture_e_value(n_lead, n_runner_up, a=a, b=b)
    thresh = 1.0 / max(1e-6, float(eps))
    return (int(n_lead) > int(n_runner_up) and ev >= thresh), round(ev, 4)


def normalize_vote_budget(n: int, task_type: str) -> int:
    """Enforce Lean `persist_v3_lead3_parity_anomaly`: even N (4, 8, ...) is strictly dominated
    by N-1 under a 3-vote lead in `vgl`, whereas `exec` may use even budgets."""
    val = max(1, int(n))
    if task_type == TASK_COMPARABLE and val >= 4 and (val % 2 == 0):
        return val - 1
    return val


def evaluate_early_exit_gate(
    *,
    p_close: float,
    exit_score: Optional[float] = None,
    threshold: Optional[float] = None,
    think_brake_margin: Optional[float] = None,
    loop_detected: bool = False,
) -> Tuple[bool, str]:
    """Gated Neyman-Pearson early-exit check with hard loop-guard veto & p_close >= 0.04 floor.

    Raw `draft_accept_rate` is intentionally NOT accepted as a convergence signal because it
    drifts downward on long traces and spikes falsely inside copy-loops.
    """
    if loop_detected:
        return False, "loop_guard_veto"
    if float(p_close or 0.0) < EARLY_EXIT_P_CLOSE_FLOOR:
        return False, "below_p_close_floor"
    if think_brake_margin is not None and float(think_brake_margin) > 0.0:
        return True, "think_brake_positive"
    if threshold is not None and exit_score is not None and float(exit_score) >= float(threshold):
        return True, "calibrated_score_met"
    return False, "continue_thinking"


def build_critique_prompt(draft_text: str, requirements: Sequence[str] = ()) -> Dict[str, Any]:
    """Role-asymmetry critique prompt: frames the draft as a neutral third-party submission
    (avoids self-authorship bias, lifting error detection from 0-23% up to ~70%)."""
    lines = [
        "Prüfe den folgenden Entwurf eines Dritten kritisch und neutral auf Fehler, Lücken, "
        "Widersprüche und nicht erfüllte Vorgaben. Nenne nur konkrete, belegbare Befunde:",
    ]
    clean_reqs = [str(r).strip() for r in requirements if str(r).strip()]
    if clean_reqs:
        lines.append("\nVorgaben:")
        for r in clean_reqs:
            lines.append(f"- {r}")
    lines.append("\n--- ENTWURF (EXTERN) ---")
    lines.append(str(draft_text or "").strip())
    lines.append("--- ENDE ENTWURF ---")
    return {
        "role": "user",
        "content": "\n".join(lines),
        "origin": "persist_controller_critique",
    }

# Simple deterministic heuristics for task classification & Turn-0 deepening.
_EXEC_HINT_RE = re.compile(
    r"(?i)\b(code|python|rust|c\+\+|typescript|javascript|sql|script|function|klasse|bug|debug|fix|"
    r"refactor|test|unit\s*test|berechne|rechne|formel|algorithmus|csv|xlsx|tabelle|regex|implementier)\b|"
    r"```"
)
_COMPARABLE_HINT_RE = re.compile(
    r"(?i)\b(wie\s+viel|wie\s+hoch|wie\s+alt|wann\s+war|welches\s+jahr|wer\s+ist|exakte\s+zahl|"
    r"ergebnis|auswahl|multiple\s*choice|wahr\s+oder\s+falsch|true\s+or\s+false|ja\s+oder\s+nein)\b"
)
_MULTI_CONSTRAINT_RE = re.compile(
    r"(?mi)(?:^\s*(?:[-*]|\d+[.)])\s+\S+)|\b(und\s+außerdem|zudem|zusätzlich|vergleich|gegenüberstell|"
    r"gründlich|reverifizier|verifizier|alle\s+\w+|vollständig|detailliert|architektur|entwurf|spezifikation)\b"
)


@dataclass(frozen=True)
class CheckSpec:
    """Prompt-derived requirement/test specification for executable verification."""

    check_id: str
    description: str
    derived_from_prompt: bool = True
    self_written: bool = False
    broken_variant_failed: bool = False
    independent_second_derivation: bool = False

    def is_valid_evidence(self, *, requires_swap: bool = False) -> bool:
        """Return True iff this check satisfies the PERSIST v3 proof rules."""
        if not self.derived_from_prompt:
            return False
        if self.self_written:
            # Self-written tests count ONLY if they turned red on a broken variant.
            if not self.broken_variant_failed:
                return False
            # Any swap depending on a self-written test needs a 2nd independent derivation.
            if requires_swap and not self.independent_second_derivation:
                return False
        return True


@dataclass(frozen=True)
class CandidateAnswer:
    """Immutable snapshot of a candidate answer produced during a PERSIST turn."""

    answer_id: str
    content: str
    reasoning: str = ""
    passed_checks: FrozenSet[str] = field(default_factory=frozenset)
    comparable_key: str = ""
    source_round: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EscalationAction:
    """Checkpoint restart action triggered on a loop/flood event (never ends the turn)."""

    level: int
    strategy: str  # "new_seed" | "rewind_one_round" | "compact_with_protocol"
    seed: int
    rewind_rounds: int
    needs_compaction: bool
    reason: str


@dataclass(frozen=True)
class DeadlineBudget:
    """Computed per-round deadline reserve, timeout, and context-derived max_tokens."""

    has_deadline: bool
    remaining_s: float
    reserve_s: float
    round_timeout_s: float
    max_tokens: int
    should_wrap_up: bool
    deadline_expired: bool


@dataclass(frozen=True)
class CompletionResult:
    """Final structured PERSIST v3 turn outcome."""

    status: str  # "completed" | "incomplete"
    reason: str  # "goal_met:*" | "deadline" | "user_abort" | "finish_now"
    best_answer: Optional[CandidateAnswer]
    open_items: Tuple[str, ...]
    swap_count: int
    audit_log: Tuple[Dict[str, Any], ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "reason": self.reason,
            "has_answer": self.best_answer is not None,
            "best_answer_id": self.best_answer.answer_id if self.best_answer else None,
            "open_items": list(self.open_items),
            "swap_count": self.swap_count,
            "audit_count": len(self.audit_log),
        }


def compute_dynamic_reserve(
    expected_ans_tok: float,
    decode_tok_s: float,
    new_prompt_tok: float,
    prefill_tok_s: float,
    *,
    margin: float = RESERVE_SAFETY_MARGIN,
) -> float:
    """Measured deadline reserve: margin * (ans_tok / decode_rate + new_prompt_tok / prefill_rate)."""
    ans = max(0.0, float(expected_ans_tok))
    new_p = max(0.0, float(new_prompt_tok))
    dec = max(1.0, float(decode_tok_s) if (decode_tok_s and math.isfinite(decode_tok_s)) else DEFAULT_DECODE_TOK_S)
    pre = max(10.0, float(prefill_tok_s) if (prefill_tok_s and math.isfinite(prefill_tok_s)) else DEFAULT_PREFILL_TOK_S)
    m = max(1.0, float(margin))
    return round(m * (ans / dec + new_p / pre), 3)


def compute_round_max_tokens(
    ctx_max: int,
    prompt_tokens: int,
    *,
    min_tokens: int = 1024,
    safety_margin_tokens: int = 512,
    fallback_ctx: int = 524288,
) -> int:
    """Set `max_tokens` to free context instead of a rigid 32K cap."""
    eff_ctx = int(ctx_max) if int(ctx_max or 0) > 0 else int(fallback_ctx)
    used = max(0, int(prompt_tokens or 0))
    free = eff_ctx - used - max(0, int(safety_margin_tokens))
    return max(int(min_tokens), free)


def should_compact_context(
    prompt_tokens: int,
    ctx_max: int,
    *,
    ratio: float = PERSIST_COMPACTION_CTX_RATIO,
) -> bool:
    """Return True once context occupancy reaches `ratio` (default 75%) of `ctx_max`."""
    cmax = int(ctx_max or 0)
    if cmax <= 0:
        return False
    return int(prompt_tokens or 0) >= int(cmax * float(ratio))


def classify_task_type(prompt: str, *, has_executable_tools: bool = False) -> str:
    """Classify prompt into `exec`, `vgl`, or `frei`."""
    text = str(prompt or "").strip()
    if _EXEC_HINT_RE.search(text):
        return TASK_EXECUTABLE
    if _COMPARABLE_HINT_RE.search(text) and len(text) < 400:
        return TASK_COMPARABLE
    if has_executable_tools and any(k in text.lower() for k in ("pytest", "unittest", "compile", "csv", "xlsx")):
        return TASK_EXECUTABLE
    return TASK_FREE_TEXT


def normalize_comparable_answer(text: str) -> str:
    """Normalize short comparable answers for majority voting."""
    cleaned = re.sub(r"\s+", " ", str(text or "").strip().lower())
    cleaned = cleaned.strip(".,;:!?\"'` ")
    return cleaned


def should_deepen_after_turn0(
    prompt: str,
    answer_text: str,
    *,
    think_tokens: int = 0,
    tool_calls_used: int = 0,
    think_exit_score: Optional[float] = None,
    think_exit_triggered: bool = False,
    has_executable_checks: bool = False,
    task_type: Optional[str] = None,
) -> Tuple[bool, List[str]]:
    """Decide whether to deepen after Turn 0 (`max` baseline answer).

    Rule from PERSIST v3 spec:
      - Signals: executable checks, multiple requirements/constraints, long thinking,
        high entropy / low exit confidence, tool usage.
      - In doubt, deepen (since the Turn-0 answer is already visible and never lost).
    """
    reasons: List[str] = []
    p_txt = str(prompt or "").strip()
    a_txt = str(answer_text or "").strip()

    if has_executable_checks:
        reasons.append("executable_checks")
    if int(tool_calls_used or 0) > 0:
        reasons.append("tool_usage")
    if int(think_tokens or 0) >= 1200:
        reasons.append("long_thinking")
    if think_exit_score is not None and float(think_exit_score) < 0.5:
        reasons.append("low_exit_confidence")

    constraint_hits = len(_MULTI_CONSTRAINT_RE.findall(p_txt))
    if constraint_hits >= 2:
        reasons.append("multiple_constraints")
    if len(p_txt) >= 220:
        reasons.append("long_prompt")
    if task_type == TASK_EXECUTABLE and ("```" in a_txt or len(a_txt) >= 300):
        reasons.append("executable_solution")

    if reasons:
        return True, reasons

    # Clear small-task exit: engine fired calibrated early exit OR short single-shot prompt & answer.
    if think_exit_triggered:
        return False, ["calibrated_early_exit"]
    if len(p_txt) < 160 and int(think_tokens or 0) < 600 and len(a_txt) < 900 and constraint_hits == 0:
        return False, ["small_task_direct"]

    # In doubt -> deepen (Turn-0 answer is already visible!).
    return True, ["uncertain_difficulty_deepen"]


class PersistController:
    """Stateful, UI-free PERSIST v3 turn controller."""

    def __init__(
        self,
        *,
        task_type: str = TASK_FREE_TEXT,
        checks: Optional[Sequence[CheckSpec]] = None,
        deadline_mono: Optional[float] = None,
        decode_tok_s: float = DEFAULT_DECODE_TOK_S,
        prefill_tok_s: float = DEFAULT_PREFILL_TOK_S,
        base_seed: int = 42,
        lead_threshold: int = K_LEAD,
        clean_critique_target: int = FREE_TEXT_CLEAN_STREAK_TARGET,
        use_evalue: bool = False,
        evalue_eps: float = DEFAULT_EVALUE_EPS,
    ) -> None:
        if task_type not in VALID_TASK_TYPES:
            raise ValueError(f"Invalid task_type: {task_type!r}")
        self.task_type: str = task_type
        self.checks: Dict[str, CheckSpec] = {}
        for chk in (checks or ()):
            self.register_check(chk)
        self.deadline_mono: Optional[float] = deadline_mono
        self.decode_tok_s: float = max(1.0, float(decode_tok_s or DEFAULT_DECODE_TOK_S))
        self.prefill_tok_s: float = max(10.0, float(prefill_tok_s or DEFAULT_PREFILL_TOK_S))
        self.base_seed: int = int(base_seed)
        self.lead_threshold: int = max(1, int(lead_threshold))
        self.clean_critique_target: int = max(1, int(clean_critique_target))
        self.use_evalue: bool = bool(use_evalue)
        self.evalue_eps: float = max(1e-4, float(evalue_eps or DEFAULT_EVALUE_EPS))

        self.incumbent: Optional[CandidateAnswer] = None
        self.votes: Dict[str, int] = {}
        self.candidates_by_key: Dict[str, CandidateAnswer] = {}
        self.free_text_comparison_used: bool = False
        self.clean_critique_streak: int = 0
        self.swap_count: int = 0
        self.escalation_level: int = 0
        self.open_items: List[str] = []
        self.audit_log: List[Dict[str, Any]] = []
        self.finish_now_requested: bool = False
        self._answer_seq: int = 0

    def register_check(self, check: CheckSpec) -> None:
        self.checks[check.check_id] = check

    def update_rates(
        self,
        *,
        decode_tok_s: Optional[float] = None,
        prefill_tok_s: Optional[float] = None,
    ) -> None:
        if decode_tok_s is not None and math.isfinite(decode_tok_s) and decode_tok_s > 0.0:
            # Smooth EMA so a single noisy round doesn't destabilize reserve calculation.
            self.decode_tok_s = round(0.6 * float(decode_tok_s) + 0.4 * self.decode_tok_s, 3)
        if prefill_tok_s is not None and math.isfinite(prefill_tok_s) and prefill_tok_s > 0.0:
            self.prefill_tok_s = round(0.6 * float(prefill_tok_s) + 0.4 * self.prefill_tok_s, 3)

    def _log(self, event: str, *, round_idx: int, detail: str = "", extra: Optional[Dict[str, Any]] = None) -> None:
        entry: Dict[str, Any] = {
            "round": int(round_idx),
            "event": event,
            "detail": detail,
            "swap_count": self.swap_count,
            "ts": round(time.monotonic(), 3),
        }
        if extra:
            entry.update(extra)
        self.audit_log.append(entry)

    def _valid_passed_set(self, passed_ids: Iterable[str], *, requires_swap: bool) -> FrozenSet[str]:
        valid: set[str] = set()
        for cid in passed_ids:
            spec = self.checks.get(cid)
            if spec is not None and spec.is_valid_evidence(requires_swap=requires_swap):
                valid.add(cid)
        return frozenset(valid)

    def _all_registered_check_ids(self) -> FrozenSet[str]:
        return frozenset(self.checks.keys())

    def _refresh_open_items_for_exec(self) -> None:
        if self.task_type != TASK_EXECUTABLE:
            return
        passed = self.incumbent.passed_checks if self.incumbent else frozenset()
        self.open_items = [
            f"{cid}: {spec.description}"
            for cid, spec in self.checks.items()
            if cid not in passed
        ]

    def record_turn0_answer(
        self,
        content: str,
        reasoning: str = "",
        *,
        passed_checks: Iterable[str] = (),
        comparable_key: str = "",
        round_idx: int = 0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[CandidateAnswer, Optional[str]]:
        """Record the Turn-0 (`max`) baseline answer as incumbent.

        Returns `(incumbent, goal_reason_if_already_met)`.
        """
        self._answer_seq += 1
        valid_passed = (
            self._valid_passed_set(passed_checks, requires_swap=False)
            if self.task_type == TASK_EXECUTABLE
            else frozenset()
        )
        comp_key = normalize_comparable_answer(comparable_key or content) if self.task_type == TASK_COMPARABLE else ""
        cand = CandidateAnswer(
            answer_id=f"ans_{self._answer_seq}",
            content=str(content),
            reasoning=str(reasoning),
            passed_checks=valid_passed,
            comparable_key=comp_key,
            source_round=int(round_idx),
            metadata=dict(metadata or {}),
        )
        self.incumbent = cand
        self.escalation_level = 0
        if self.task_type == TASK_COMPARABLE and comp_key:
            self.votes[comp_key] = self.votes.get(comp_key, 0) + 1
            self.candidates_by_key[comp_key] = cand
        self._refresh_open_items_for_exec()
        self._log(
            "turn0_recorded",
            round_idx=round_idx,
            detail=f"task={self.task_type}, checks={len(valid_passed)}/{len(self.checks)}",
        )
        if self.task_type == TASK_EXECUTABLE and self.checks and valid_passed == self._all_registered_check_ids():
            self._log("goal_met", round_idx=round_idx, detail="all_checks_green_turn0")
            return cand, "goal_met:verified"
        return cand, None

    def evaluate_candidate(
        self,
        content: str,
        reasoning: str = "",
        *,
        passed_checks: Iterable[str] = (),
        comparable_key: str = "",
        critique_clean: Optional[bool] = None,
        comparison_winner: Optional[str] = None,  # "challenger" | "incumbent" | None
        open_findings: Sequence[str] = (),
        round_idx: int = 1,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, Optional[str]]:
        """Apply the strict PERSIST v3 swap ratchet for the active task type.

        Returns `(swapped, goal_reason_or_None)`.
        """
        if self.incumbent is None:
            _, goal = self.record_turn0_answer(
                content,
                reasoning,
                passed_checks=passed_checks,
                comparable_key=comparable_key,
                round_idx=round_idx,
                metadata=metadata,
            )
            return True, goal

        self._answer_seq += 1
        self.escalation_level = 0
        if open_findings:
            self.open_items = [str(f).strip() for f in open_findings if str(f).strip()]

        if self.task_type == TASK_EXECUTABLE:
            # Strict superset on valid checks (with 2nd independent derivation required for self-written checks).
            inc_passed = self.incumbent.passed_checks
            raw_passed_set = set(passed_checks)
            # Every check previously green on incumbent must remain green!
            if not inc_passed.issubset(raw_passed_set):
                self._log("candidate_rejected", round_idx=round_idx, detail="regression_on_existing_check")
                return False, None
            # Newly passing checks must satisfy full swap-evidence rules.
            newly_passed = raw_passed_set - inc_passed
            valid_new = self._valid_passed_set(newly_passed, requires_swap=True)
            if not valid_new:
                self._log("candidate_rejected", round_idx=round_idx, detail="no_valid_new_check_passed")
                return False, None
            merged_passed = inc_passed | valid_new
            new_cand = CandidateAnswer(
                answer_id=f"ans_{self._answer_seq}",
                content=str(content),
                reasoning=str(reasoning),
                passed_checks=merged_passed,
                source_round=int(round_idx),
                metadata=dict(metadata or {}),
            )
            self.incumbent = new_cand
            self.swap_count += 1
            self._refresh_open_items_for_exec()
            self._log(
                "candidate_swapped",
                round_idx=round_idx,
                detail=f"checks {len(inc_passed)}->{len(merged_passed)}/{len(self.checks)}",
                extra={"new_checks": sorted(valid_new)},
            )
            if self.checks and merged_passed == self._all_registered_check_ids():
                self._log("goal_met", round_idx=round_idx, detail="all_checks_green")
                return True, "goal_met:verified"
            return True, None

        if self.task_type == TASK_COMPARABLE:
            comp_key = normalize_comparable_answer(comparable_key or content)
            if not comp_key:
                self._log("vote_ignored", round_idx=round_idx, detail="empty_comparable_key")
                return False, None
            self.votes[comp_key] = self.votes.get(comp_key, 0) + 1
            cand = CandidateAnswer(
                answer_id=f"ans_{self._answer_seq}",
                content=str(content),
                reasoning=str(reasoning),
                comparable_key=comp_key,
                source_round=int(round_idx),
                metadata=dict(metadata or {}),
            )
            if comp_key not in self.candidates_by_key:
                self.candidates_by_key[comp_key] = cand
            ordered = sorted(self.votes.items(), key=lambda kv: kv[1], reverse=True)
            top_key, top_votes = ordered[0]
            second_votes = ordered[1][1] if len(ordered) > 1 else 0
            lead = top_votes - second_votes
            if self.use_evalue:
                stop_ok, ev_val = beta_mixture_should_stop(top_votes, second_votes, eps=self.evalue_eps)
                self._log(
                    "vote_recorded",
                    round_idx=round_idx,
                    detail=f"key={comp_key!r} votes={self.votes[comp_key]} e_value={ev_val}",
                )
            else:
                stop_ok = lead >= self.lead_threshold
                self._log(
                    "vote_recorded",
                    round_idx=round_idx,
                    detail=f"key={comp_key!r} votes={self.votes[comp_key]} top_lead={lead}/{self.lead_threshold}",
                )
            if stop_ok:
                swapped = False
                if top_key != self.incumbent.comparable_key:
                    self.incumbent = self.candidates_by_key.get(top_key, cand)
                    self.swap_count += 1
                    swapped = True
                    self._log("candidate_swapped", round_idx=round_idx, detail=f"majority_winner={top_key!r}")
                self.open_items = []
                self._log("goal_met", round_idx=round_idx, detail=f"majority_lead={lead}")
                return swapped, "goal_met:majority"
            return False, None

        # TASK_FREE_TEXT: at most ONE pre-committed pairwise comparison; goal = 2 clean critiques in a row.
        if comparison_winner in ("challenger", "incumbent"):
            if not self.free_text_comparison_used:
                self.free_text_comparison_used = True
                self.clean_critique_streak = 0
                if comparison_winner == "challenger":
                    self.incumbent = CandidateAnswer(
                        answer_id=f"ans_{self._answer_seq}",
                        content=str(content),
                        reasoning=str(reasoning),
                        source_round=int(round_idx),
                        metadata=dict(metadata or {}),
                    )
                    self.swap_count += 1
                    self._log("candidate_swapped", round_idx=round_idx, detail="single_pairwise_challenger_won")
                    return True, None
                self._log("comparison_kept_incumbent", round_idx=round_idx, detail="single_pairwise_incumbent_won")
                return False, None
            # Second comparison is ignored — free text allows at most ONE swap comparison!
            self._log("comparison_blocked", round_idx=round_idx, detail="pairwise_comparison_already_used")
            return False, None

        if critique_clean is True:
            self.clean_critique_streak += 1
            self.open_items = []
            self._log(
                "critique_clean",
                round_idx=round_idx,
                detail=f"streak={self.clean_critique_streak}/{self.clean_critique_target}",
            )
            if self.clean_critique_streak >= self.clean_critique_target:
                self._log("goal_met", round_idx=round_idx, detail="two_clean_critiques")
                return False, "goal_met:stable"
            return False, None

        # Critique found an issue -> reset streak and record open findings.
        self.clean_critique_streak = 0
        self._log("critique_finding", round_idx=round_idx, detail=f"open_items={len(self.open_items)}")
        return False, None

    def record_loop_event(self, reason: str, *, round_idx: int) -> EscalationAction:
        """Handle a loop/flood detection by checkpoint escalation (NEVER terminates the turn)."""
        self.escalation_level = min(self.escalation_level + 1, MAX_CHECKPOINT_ESCALATION)
        if self.escalation_level == 1:
            action = EscalationAction(
                level=1,
                strategy="new_seed",
                seed=self.base_seed + int(round_idx) * 997 + 17,
                rewind_rounds=0,
                needs_compaction=False,
                reason=str(reason),
            )
        elif self.escalation_level == 2:
            action = EscalationAction(
                level=2,
                strategy="rewind_one_round",
                seed=self.base_seed + int(round_idx) * 997 + 31,
                rewind_rounds=1,
                needs_compaction=False,
                reason=str(reason),
            )
        else:
            action = EscalationAction(
                level=3,
                strategy="compact_with_protocol",
                seed=self.base_seed + int(round_idx) * 997 + 53,
                rewind_rounds=1,
                needs_compaction=True,
                reason=str(reason),
            )
        self._log(
            "loop_checkpoint_restart",
            round_idx=round_idx,
            detail=f"level={action.level} strategy={action.strategy} reason={reason}",
            extra={"seed": action.seed, "rewind_rounds": action.rewind_rounds, "needs_compaction": action.needs_compaction},
        )
        return action

    def reset_escalation(self) -> None:
        self.escalation_level = 0

    def request_finish_now(self) -> None:
        self.finish_now_requested = True

    def compute_deadline_budget(
        self,
        now_mono: float,
        *,
        ctx_max: int = 0,
        prompt_tokens: int = 0,
        expected_ans_tok: int = 1200,
        new_prompt_tok: int = 300,
    ) -> DeadlineBudget:
        """Compute dynamic reserve, per-round timeout, and context-scaled max_tokens."""
        max_tok = compute_round_max_tokens(ctx_max, prompt_tokens)
        if self.deadline_mono is None:
            return DeadlineBudget(
                has_deadline=False,
                remaining_s=0.0,
                reserve_s=0.0,
                round_timeout_s=0.0,
                max_tokens=max_tok,
                should_wrap_up=False,
                deadline_expired=False,
            )
        remaining = max(0.0, float(self.deadline_mono) - float(now_mono))
        reserve = compute_dynamic_reserve(
            expected_ans_tok=expected_ans_tok,
            decode_tok_s=self.decode_tok_s,
            new_prompt_tok=new_prompt_tok,
            prefill_tok_s=self.prefill_tok_s,
        )
        expired = remaining <= 0.0
        # Before Turn 0 answer exists, wrap up when remaining <= reserve so an answer always lands.
        should_wrap_up = (self.incumbent is None and remaining <= reserve) or expired
        # Per-round engine timeout = remaining - reserve (bounded safely above 0).
        if self.incumbent is None:
            round_timeout = round(max(0.001, remaining - reserve), 3) if remaining > reserve else round(max(0.001, remaining), 3)
        else:
            round_timeout = round(max(0.001, remaining), 3)
        return DeadlineBudget(
            has_deadline=True,
            remaining_s=round(remaining, 3),
            reserve_s=reserve,
            round_timeout_s=round_timeout,
            max_tokens=max_tok,
            should_wrap_up=should_wrap_up,
            deadline_expired=expired,
        )

    def build_review_message(self, findings: Sequence[str]) -> Dict[str, Any]:
        """Build an append-only `user` review message (concrete findings only, no markers/cues)."""
        clean_findings = [str(f).strip() for f in findings if str(f).strip()]
        if not clean_findings:
            clean_findings = list(self.open_items)
        body_lines = ["Prüfbericht (konkrete Befunde):"]
        for item in clean_findings:
            body_lines.append(f"- {item}")
        return {
            "role": "user",
            "content": "\n".join(body_lines),
            "origin": "persist_controller",
        }

    def finalize(self, reason: str) -> CompletionResult:
        """Produce the final turn result (only goal_met:*, deadline, finish_now, or user_abort)."""
        norm_reason = str(reason or "deadline")
        if norm_reason.startswith("goal_met"):
            status = "completed"
        else:
            status = "incomplete"
            if norm_reason not in ("deadline", "user_abort", "finish_now"):
                norm_reason = "deadline"
        return CompletionResult(
            status=status,
            reason=norm_reason,
            best_answer=self.incumbent,
            open_items=tuple(self.open_items),
            swap_count=self.swap_count,
            audit_log=tuple(self.audit_log),
        )
