"""Safe, offline-first attachment processing for MegaSlot Studio Chat (Stage M1.2 + Block 7B).

Supports:
  - Images: .png, .jpg, .jpeg, .webp, .gif (magic-byte verified, <= 20 MiB)
  - Text / Code / Config / Logs: common UTF-8 text extensions (<= 100 MiB)
  - Office OOXML/ODF: .docx, .xlsx, .pptx, .odt (pure stdlib zipfile + ElementTree
    with strict zip-bomb guards: max 500 entries, max 20 MiB decompressed XML)
  - PDF: .pdf (uses fitz / pypdf / pdfplumber if installed locally, else safe fallback, <= 100 MiB)
  - Dynamic inline budget scaling with engine `ctx_max` (strictly < 48 MiB JSON payload vs :4481's 64 MiB cap)
    and lossless Windows-native Block-7B Corpus indexing for large / multi-file uploads.
"""

from __future__ import annotations

import hashlib
import io
import os
import re
import struct
import xml.etree.ElementTree as ET
import xml.parsers.expat as expat
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from studio.corpus import build_corpus_manifest_block, normalize_corpus_text

MAX_FILE_BYTES = 100 * 1024 * 1024
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_ATTACHMENTS_PER_MSG = 64
MAX_EXTRACTED_CHARS = 32_000
MAX_FULL_TEXT_CHARS = 32_000_000
MAX_UPSTREAM_INLINE_CHARS = 12_000_000
DEFAULT_INLINE_CAP_262K = 256_000
MAX_ZIP_ENTRIES = 500
MAX_ZIP_DECOMPRESSED_BYTES = 20 * 1024 * 1024

TRUNCATE_NOTICE = "\n\n[... truncated at 32K chars ...]"

IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif"})
OFFICE_EXTS = frozenset({".docx", ".xlsx", ".pptx", ".odt"})
TEXT_EXTS = frozenset(
    {
        ".txt", ".md", ".csv", ".tsv", ".json", ".jsonl", ".yaml", ".yml",
        ".toml", ".xml", ".html", ".css", ".js", ".ts", ".tsx", ".jsx",
        ".py", ".c", ".cpp", ".h", ".hpp", ".cu", ".cuh", ".rs", ".go",
        ".java", ".cs", ".sql", ".sh", ".ps1", ".log", ".diff", ".patch",
        ".ini", ".cfg",
    }
)
ALLOWED_EXTS = IMAGE_EXTS | OFFICE_EXTS | TEXT_EXTS | {".pdf"}

_MIME_BY_EXT: Dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ".odt": "application/vnd.oasis.opendocument.text",
    ".md": "text/markdown",
    ".csv": "text/csv",
    ".tsv": "text/tab-separated-values",
    ".json": "application/json",
    ".xml": "application/xml",
    ".html": "text/html",
    ".css": "text/css",
}


def sanitize_filename(raw: str) -> str:
    name = (raw or "attachment").replace("\\", "/").split("/")[-1].strip()
    name = re.sub(r"[\x00-\x1f\x7f]+", "", name)
    if not name or name in (".", ".."):
        return "attachment"
    return name[:180]


def truncate_text(text: str, limit: int = MAX_EXTRACTED_CHARS) -> Tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    return text[:limit] + TRUNCATE_NOTICE, True


def compute_inline_char_budget(engine_ctx_max: int = 0) -> int:
    """Compute the per-turn inline attachment character budget scaled to Engine `ctx_max`.

    Matches the Engine Core v6 contract:
      - At <= 262K ctx: `min(30% * ctx_max * 4 chars, 256_000 chars)` (64K tok floor).
      - At 1M / 4M native ctx: scales automatically at `30% * ctx_max * 4 chars`,
        hard-capped at `MAX_UPSTREAM_INLINE_CHARS` (12M chars, safely << 48 MiB JSON
        vs :4481's 64 MiB HTTP payload limit).
    """
    ctx = int(engine_ctx_max or 0)
    if ctx <= 0:
        ctx = 262_144
    ctx = max(65_536, ctx)
    scaled = int(ctx * 0.30 * 4)
    if ctx <= 262_144:
        return min(scaled, DEFAULT_INLINE_CAP_262K)
    return min(scaled, MAX_UPSTREAM_INLINE_CHARS)


def _jpeg_size(data: bytes) -> Tuple[int, int]:
    i = 2
    n = len(data)
    while i + 9 < n:
        if data[i] != 0xFF:
            i += 1
            continue
        while i < n and data[i] == 0xFF:
            i += 1
        if i >= n:
            break
        marker = data[i]
        i += 1
        if marker in (0xD8, 0xD9) or (0xD0 <= marker <= 0xD7):
            continue
        if i + 2 > n:
            break
        seg_len = struct.unpack(">H", data[i : i + 2])[0]
        if seg_len < 2 or i + seg_len > n:
            break
        if marker in (0xC0, 0xC1, 0xC2, 0xC3):
            if seg_len >= 7:
                h, w = struct.unpack(">HH", data[i + 3 : i + 7])
                return int(w), int(h)
            break
        i += seg_len
    return 0, 0


def _webp_size(data: bytes) -> Tuple[int, int]:
    if len(data) < 30:
        return 0, 0
    chunk = data[12:16]
    if chunk == b"VP8X" and len(data) >= 30:
        w = 1 + int.from_bytes(data[24:27], "little")
        h = 1 + int.from_bytes(data[27:30], "little")
        return w, h
    if chunk == b"VP8 " and len(data) >= 30:
        w, h = struct.unpack("<HH", data[26:30])
        return int(w & 0x3FFF), int(h & 0x3FFF)
    if chunk == b"VP8L" and len(data) >= 25:
        bits = struct.unpack("<I", data[21:25])[0]
        w = (bits & 0x3FFF) + 1
        h = ((bits >> 14) & 0x3FFF) + 1
        return int(w), int(h)
    return 0, 0


def detect_image_mime_and_size(data: bytes) -> Optional[Tuple[str, int, int]]:
    """Verify image format strictly by magic bytes and extract pixel dimensions."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        if len(data) >= 24 and data[12:16] == b"IHDR":
            w, h = struct.unpack(">II", data[16:24])
            return "image/png", int(w), int(h)
        return "image/png", 0, 0
    if data.startswith(b"\xff\xd8\xff"):
        w, h = _jpeg_size(data)
        return "image/jpeg", w, h
    if data.startswith((b"GIF87a", b"GIF89a")):
        if len(data) >= 10:
            w, h = struct.unpack("<HH", data[6:10])
            return "image/gif", int(w), int(h)
        return "image/gif", 0, 0
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        w, h = _webp_size(data)
        return "image/webp", w, h
    return None


def _normalize_xml_utf32(xml_bytes: bytes) -> bytes:
    """Transcode UTF-32 BOM XML payloads to UTF-8 and rewrite XML prolog encoding."""
    if xml_bytes.startswith(b"\xff\xfe\x00\x00"):
        text = xml_bytes.decode("utf-32-le").lstrip("\ufeff")
    elif xml_bytes.startswith(b"\x00\x00\xfe\xff"):
        text = xml_bytes.decode("utf-32-be").lstrip("\ufeff")
    else:
        return xml_bytes
    text = re.sub(
        r'(<\?xml\b[^>]*\bencoding\s*=\s*)(["\'])[^"\']+\2',
        r'\1\2UTF-8\2',
        text,
        count=1,
        flags=re.I,
    )
    return text.encode("utf-8")


def _safe_xml_fromstring(xml_bytes: bytes) -> ET.Element:
    """Parse XML safely via Expat handlers that forbid DTDs, entities, and notations."""
    try:
        safe_bytes = _normalize_xml_utf32(xml_bytes)
    except UnicodeDecodeError as exc:
        raise ValueError(f"Malformed UTF-32 XML rejected: {exc}") from exc

    parser = expat.ParserCreate()

    def _forbid(*_args: Any, **_kwargs: Any) -> None:
        raise ValueError("XML DTD/entity forbidden")

    parser.StartDoctypeDeclHandler = _forbid
    parser.EntityDeclHandler = _forbid
    parser.NotationDeclHandler = _forbid
    parser.UnparsedEntityDeclHandler = _forbid
    parser.ExternalEntityRefHandler = _forbid
    if hasattr(expat, "XML_PARAM_ENTITY_PARSING_NEVER"):
        parser.SetParamEntityParsing(expat.XML_PARAM_ENTITY_PARSING_NEVER)
    try:
        parser.Parse(safe_bytes, True)
    except expat.ExpatError as exc:
        raise ValueError(f"Malformed XML rejected: {exc}") from exc
    return ET.fromstring(safe_bytes)


def _safe_zip_read_entries(
    data: bytes,
    predicate: Callable[[str], bool],
    max_entries: int = MAX_ZIP_ENTRIES,
    max_total_bytes: int = MAX_ZIP_DECOMPRESSED_BYTES,
) -> Dict[str, bytes]:
    """Read selected ZIP members safely with entry-count & real decompressed-byte caps."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(data), "r")
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Invalid Office ZIP archive: {exc}") from exc

    with zf:
        infos = zf.infolist()
        if len(infos) > max_entries:
            raise ValueError(f"ZIP archive rejected: {len(infos)} entries exceeds limit ({max_entries})")
        declared_total = sum(max(0, info.file_size) for info in infos)
        if declared_total > max_total_bytes:
            raise ValueError(
                f"ZIP archive rejected: decompressed size exceeds {max_total_bytes // (1024 * 1024)} MiB limit"
            )

        selected: Dict[str, bytes] = {}
        real_total = 0
        for info in infos:
            if not predicate(info.filename):
                continue
            buf = bytearray()
            with zf.open(info, "r") as member:
                while True:
                    chunk = member.read(65536)
                    if not chunk:
                        break
                    real_total += len(chunk)
                    if real_total > max_total_bytes:
                        raise ValueError(
                            f"ZIP archive rejected: actual decompressed size exceeds "
                            f"{max_total_bytes // (1024 * 1024)} MiB limit"
                        )
                    buf.extend(chunk)
            selected[info.filename] = bytes(buf)
        return selected


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _natural_key(name: str) -> List[Any]:
    return [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", name)]


def _extract_docx(data: bytes) -> str:
    entries = _safe_zip_read_entries(data, lambda n: n == "word/document.xml")
    xml_bytes = entries.get("word/document.xml")
    if not xml_bytes:
        raise ValueError("DOCX missing word/document.xml")
    root = _safe_xml_fromstring(xml_bytes)
    paragraphs: List[str] = []
    for elem in root.iter():
        if _local_tag(elem.tag) == "p":
            parts: List[str] = []
            for sub in elem.iter():
                lt = _local_tag(sub.tag)
                if lt == "t" and sub.text:
                    parts.append(sub.text)
                elif lt == "tab":
                    parts.append("\t")
                elif lt == "br":
                    parts.append("\n")
            line = "".join(parts).strip()
            if line:
                paragraphs.append(line)
    return "\n\n".join(paragraphs)


def _xlsx_col_index(cell_ref: str) -> int:
    col = 0
    for ch in cell_ref:
        if "A" <= ch <= "Z":
            col = col * 26 + (ord(ch) - ord("A") + 1)
        elif "a" <= ch <= "z":
            col = col * 26 + (ord(ch) - ord("a") + 1)
        else:
            break
    return max(0, col - 1)


def _extract_xlsx(data: bytes) -> str:
    entries = _safe_zip_read_entries(
        data,
        lambda n: n == "xl/sharedStrings.xml"
        or bool(re.match(r"^xl/worksheets/sheet\d+\.xml$", n)),
    )
    shared: List[str] = []
    ss_bytes = entries.get("xl/sharedStrings.xml")
    if ss_bytes:
        ss_root = _safe_xml_fromstring(ss_bytes)
        for si in ss_root.iter():
            if _local_tag(si.tag) == "si":
                shared.append("".join(t.text or "" for t in si.iter() if _local_tag(t.tag) == "t"))

    sheet_names = sorted(
        (n for n in entries if n.startswith("xl/worksheets/")),
        key=_natural_key,
    )
    if not sheet_names:
        raise ValueError("XLSX missing worksheets")

    sections: List[str] = []
    for sname in sheet_names:
        sroot = _safe_xml_fromstring(entries[sname])
        rows_out: List[str] = []
        for row_el in sroot.iter():
            if _local_tag(row_el.tag) != "row":
                continue
            row_vals: Dict[int, str] = {}
            max_col = -1
            for c_el in list(row_el):
                if _local_tag(c_el.tag) != "c":
                    continue
                ref = c_el.attrib.get("r", "")
                cidx = _xlsx_col_index(ref) if ref else (max_col + 1)
                ctype = c_el.attrib.get("t", "")
                val = ""
                if ctype == "inlineStr":
                    val = "".join(t.text or "" for t in c_el.iter() if _local_tag(t.tag) == "t")
                else:
                    v_el = next((ch for ch in list(c_el) if _local_tag(ch.tag) == "v"), None)
                    if v_el is not None and v_el.text is not None:
                        if ctype == "s":
                            try:
                                si_idx = int(v_el.text)
                                val = shared[si_idx] if 0 <= si_idx < len(shared) else v_el.text
                            except ValueError:
                                val = v_el.text
                        elif ctype == "b":
                            val = "TRUE" if v_el.text == "1" else "FALSE"
                        else:
                            val = v_el.text
                row_vals[cidx] = val.replace("\t", " ").replace("\n", " ")
                if cidx > max_col:
                    max_col = cidx
            if max_col >= 0:
                cells = [row_vals.get(i, "") for i in range(max_col + 1)]
                if any(c.strip() for c in cells):
                    rows_out.append("\t".join(cells))
        label = Path(sname).stem
        if rows_out:
            sections.append(f"### Sheet: {label}\n" + "\n".join(rows_out))
    return "\n\n".join(sections)


def _extract_pptx(data: bytes) -> str:
    entries = _safe_zip_read_entries(
        data,
        lambda n: bool(re.match(r"^ppt/slides/slide\d+\.xml$", n)),
    )
    slide_names = sorted(entries.keys(), key=_natural_key)
    if not slide_names:
        raise ValueError("PPTX missing slides")
    slides_out: List[str] = []
    for idx, sname in enumerate(slide_names, 1):
        root = _safe_xml_fromstring(entries[sname])
        lines: List[str] = []
        for elem in root.iter():
            if _local_tag(elem.tag) == "p":
                txt = "".join(sub.text or "" for sub in elem.iter() if _local_tag(sub.tag) == "t").strip()
                if txt:
                    lines.append(txt)
        if lines:
            slides_out.append(f"### Slide {idx}\n" + "\n".join(lines))
    return "\n\n".join(slides_out)


def _extract_odt(data: bytes) -> str:
    entries = _safe_zip_read_entries(data, lambda n: n == "content.xml")
    xml_bytes = entries.get("content.xml")
    if not xml_bytes:
        raise ValueError("ODT missing content.xml")
    root = _safe_xml_fromstring(xml_bytes)
    lines: List[str] = []
    for elem in root.iter():
        if _local_tag(elem.tag) in ("p", "h"):
            txt = "".join(elem.itertext()).strip()
            if txt:
                lines.append(txt)
    return "\n\n".join(lines)


def _extract_pdf(data: bytes) -> Tuple[str, str]:
    if not data.startswith(b"%PDF-"):
        raise ValueError("Invalid PDF file (missing %PDF- header)")

    # 1. Try PyMuPDF (fitz)
    try:
        import fitz  # type: ignore

        doc = fitz.open(stream=data, filetype="pdf")
        try:
            pages = [page.get_text("text") for page in doc]
        finally:
            doc.close()
        text = "\n\n".join(f"--- Page {i + 1} ---\n{p.strip()}" for i, p in enumerate(pages) if p.strip())
        if text:
            return text, ""
    except Exception:
        pass

    # 2. Try pypdf
    try:
        from pypdf import PdfReader  # type: ignore

        reader = PdfReader(io.BytesIO(data))
        pages = [page.extract_text() or "" for page in reader.pages]
        text = "\n\n".join(f"--- Page {i + 1} ---\n{p.strip()}" for i, p in enumerate(pages) if p.strip())
        if text:
            return text, ""
    except Exception:
        pass

    # 3. Try pdfplumber
    try:
        import pdfplumber  # type: ignore

        with pdfplumber.open(io.BytesIO(data)) as pdf:
            pages = [page.extract_text() or "" for page in pdf.pages]
        text = "\n\n".join(f"--- Page {i + 1} ---\n{p.strip()}" for i, p in enumerate(pages) if p.strip())
        if text:
            return text, ""
    except Exception:
        pass

    # 4. Graceful fallback for simple uncompressed literal strings
    raw_latin = data.decode("latin-1", errors="ignore")
    chunks = re.findall(r"\(([^()\\]{3,})\)\s*Tj", raw_latin)
    if chunks:
        return "\n".join(chunks), "Basic PDF text fallback used (install pypdf for full extraction)"
    return "", "PDF text extraction needs pypdf — file attached as metadata"


def process_attachment(filename: str, data: bytes, claimed_mime: str = "") -> Dict[str, Any]:
    """Validate and process a raw uploaded file into SQLite-ready metadata + content."""
    clean_name = sanitize_filename(filename)
    if not data:
        raise ValueError("Attachment is empty")
    if len(data) > MAX_FILE_BYTES:
        raise ValueError(f"Attachment too large ({len(data)} bytes > {MAX_FILE_BYTES} bytes limit)")

    ext = Path(clean_name).suffix.lower()
    digest = hashlib.sha256(data).hexdigest()
    warning = ""

    # Images: verify magic bytes strictly!
    if ext in IMAGE_EXTS or (claimed_mime or "").lower().startswith("image/"):
        if len(data) > MAX_IMAGE_BYTES:
            raise ValueError(
                f"Image attachment too large ({len(data)} bytes > {MAX_IMAGE_BYTES} bytes limit)"
            )
        detected = detect_image_mime_and_size(data)
        if detected is None:
            raise ValueError(f"Unsupported or corrupted image file: {clean_name}")
        mime, width, height = detected
        desc = f"{clean_name} ({width}x{height}, {mime})" if (width and height) else f"{clean_name} ({mime})"
        return {
            "filename": clean_name,
            "mime_type": mime,
            "kind": "image",
            "size_bytes": len(data),
            "sha256": digest,
            "extracted_text": desc,
            "full_text": "",
            "full_chars": 0,
            "blob": data,
            "width": width,
            "height": height,
            "warning": warning,
            "preview": desc,
        }

    # Office OOXML/ODF
    if ext in OFFICE_EXTS:
        if ext == ".docx":
            raw_text = _extract_docx(data)
        elif ext == ".xlsx":
            raw_text = _extract_xlsx(data)
        elif ext == ".pptx":
            raw_text = _extract_pptx(data)
        else:
            raw_text = _extract_odt(data)
        norm_full = normalize_corpus_text(raw_text)[:MAX_FULL_TEXT_CHARS]
        text, truncated = truncate_text(norm_full)
        if truncated:
            warning = f"Indexed {len(norm_full):,} chars in document corpus (full text via doc_search/doc_read_range)"
        return {
            "filename": clean_name,
            "mime_type": _MIME_BY_EXT.get(ext, "application/octet-stream"),
            "kind": "document",
            "size_bytes": len(data),
            "sha256": digest,
            "extracted_text": text,
            "full_text": norm_full,
            "full_chars": len(norm_full),
            "blob": data,
            "width": 0,
            "height": 0,
            "warning": warning,
            "preview": text[:280],
        }

    # PDF
    if ext == ".pdf" or (claimed_mime or "").lower() == "application/pdf":
        raw_text, pdf_warn = _extract_pdf(data)
        norm_full = normalize_corpus_text(raw_text)[:MAX_FULL_TEXT_CHARS]
        text, truncated = truncate_text(norm_full)
        if pdf_warn:
            warning = pdf_warn
        elif truncated:
            warning = f"Indexed {len(norm_full):,} chars in document corpus (full text via doc_search/doc_read_range)"
        return {
            "filename": clean_name,
            "mime_type": "application/pdf",
            "kind": "document",
            "size_bytes": len(data),
            "sha256": digest,
            "extracted_text": text,
            "full_text": norm_full,
            "full_chars": len(norm_full),
            "blob": data,
            "width": 0,
            "height": 0,
            "warning": warning,
            "preview": text[:280] if text else pdf_warn,
        }

    # Text / Code / Config / Logs
    if ext in TEXT_EXTS or (claimed_mime or "").lower().startswith("text/"):
        if b"\x00" in data[:8192]:
            raise ValueError(f"Binary content rejected for text file: {clean_name}")
        raw_text = data.decode("utf-8", errors="replace")
        norm_full = normalize_corpus_text(raw_text)[:MAX_FULL_TEXT_CHARS]
        text, truncated = truncate_text(norm_full)
        if truncated:
            warning = f"Indexed {len(norm_full):,} chars in document corpus (full text via doc_search/doc_read_range)"
        return {
            "filename": clean_name,
            "mime_type": _MIME_BY_EXT.get(ext, "text/plain"),
            "kind": "document",
            "size_bytes": len(data),
            "sha256": digest,
            "extracted_text": text,
            "full_text": norm_full,
            "full_chars": len(norm_full),
            "blob": data,
            "width": 0,
            "height": 0,
            "warning": warning,
            "preview": text[:280],
        }

    raise ValueError(f"Unsupported attachment type: {clean_name}")


def parse_multipart_file(content_type: str, body: bytes) -> Tuple[str, str, bytes]:
    """Pure-stdlib multipart/form-data single-file extractor (Python 3.13 compatible)."""
    m = re.search(r'boundary=(?:"([^"]+)"|([^;\s]+))', content_type or "", re.I)
    if not m:
        raise ValueError("Missing multipart boundary")
    boundary = (m.group(1) or m.group(2)).encode("latin-1")
    delim = b"--" + boundary
    parts = body.split(delim)
    for part in parts[1:]:
        if part.startswith(b"--"):
            break
        part = part.lstrip(b"\r\n")
        sep = b"\r\n\r\n"
        idx = part.find(sep)
        if idx < 0:
            sep = b"\n\n"
            idx = part.find(sep)
        if idx < 0:
            continue
        hdr_raw = part[:idx].decode("latin-1", errors="replace")
        payload = part[idx + len(sep) :]
        if payload.endswith(b"\r\n"):
            payload = payload[:-2]
        elif payload.endswith(b"\n"):
            payload = payload[:-1]
        fn_match = re.search(r'filename="([^"]+)"', hdr_raw, re.I)
        if not fn_match:
            continue
        ct_match = re.search(r"^Content-Type:\s*(.+)$", hdr_raw, re.I | re.M)
        mime = ct_match.group(1).strip() if ct_match else ""
        return sanitize_filename(fn_match.group(1)), mime, payload
    raise ValueError("No file field found in multipart payload")


def format_attachment_prompt_content(
    user_text: str,
    attachments: List[Dict[str, Any]],
    vision_enabled: bool = False,
    blob_loader: Optional[Callable[[str], Optional[bytes]]] = None,
) -> Any:
    """Build deterministic KV-cache-safe prompt content for a user turn with attachments."""
    if not attachments:
        return user_text

    doc_blocks: List[str] = []
    image_notes: List[str] = []
    image_parts: List[Dict[str, Any]] = []

    for att in attachments:
        fname = sanitize_filename(str(att.get("filename") or "attachment"))
        mime = str(att.get("mime_type") or "application/octet-stream")
        kind = str(att.get("kind") or "document")
        ext_text = str(att.get("extracted_text") or "")

        if kind == "image":
            if vision_enabled and blob_loader is not None:
                import base64

                raw_blob = blob_loader(str(att["id"]))
                if raw_blob:
                    b64 = base64.b64encode(raw_blob).decode("ascii")
                    image_parts.append(
                        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}
                    )
                    continue
            desc = ext_text if ext_text else f"{fname} ({mime})"
            image_notes.append(f"[Attached image: {desc}]")
        else:
            render_mode = str(att.get("render_mode") or "").strip().lower()
            if render_mode == "manifest":
                doc_blocks.append(build_corpus_manifest_block(att))
            else:
                safe_name = fname.replace('"', "'")
                safe_type = mime.replace('"', "'")
                body_text = str(att.get("inline_text") or "") or ext_text
                doc_blocks.append(f'<attachment name="{safe_name}" type="{safe_type}">\n{body_text}\n</attachment>')

    sections: List[str] = []
    if doc_blocks:
        sections.append("\n\n".join(doc_blocks))
    if image_notes:
        sections.append("\n".join(image_notes))
    if user_text:
        sections.append(user_text)
    full_text = "\n\n".join(sections)

    if vision_enabled and image_parts:
        parts: List[Dict[str, Any]] = [{"type": "text", "text": full_text}]
        parts.extend(image_parts)
        return parts
    return full_text
