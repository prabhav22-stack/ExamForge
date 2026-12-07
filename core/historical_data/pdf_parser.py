"""
core/historical_data/pdf_parser.py
Bilingual 2-Column BPSC Booklet Parser & Answer-Key Aligner.
100% Zero-LLM deterministic extraction:
- For selectable-text PDFs: PyMuPDF bounding-box column splitting + Devanagari stripping.
- For scanned image-only official BPSC PDFs: deterministic Windows.Media.Ocr (offline) with
  Y-band X-sorted word reconstruction, English-vs-Hindi page detection, and SHA-256 cached transcripts.
- Explicitly flags deleted questions (is_deleted=True) while maintaining 150 sequential slots.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import pymupdf
from PIL import Image, ImageEnhance

from core.ingestion.layout_extractor import column_boxes
from core.ingestion.text_hygiene import (
    apply_ocr_repair_rules,
    audit_pdf_fonts,
    evaluate_hindi_sanity,
    load_ocr_repair_rules,
    normalize_english_text,
)


DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]+")
OPTION_LINE_RE = re.compile(r"^\s*\(([A-Ea-e])\)\s*(.*)$")
# Match question headers allowing OCR homoglyphs (S->5, I/l->1, O->0) and dot/paren/comma separators (never colon like 6:00)
Q_START_RE = re.compile(r"^\s*([0-9IlSO]{1,3}(?:\s+[0-9IlSO]{1,2})?)\s*(?:[\.\)]|,(?=\s+[A-Z]))\s*(.*)$")


def _normalize_ocr_qnum(token: str) -> Optional[int]:
    t = re.sub(r"\s+", "", token).replace("I", "1").replace("l", "1").replace("S", "5").replace("O", "0")
    if t.isdigit():
        val = int(t)
        return val if 1 <= val <= 150 else None
    return None

COMMON_EN_WORDS = {
    "the", "of", "in", "and", "to", "is", "are", "was", "were", "which", "following",
    "what", "who", "whom", "whose", "where", "when", "with", "from", "for", "by",
    "that", "this", "these", "not", "one", "more", "than", "above", "none", "below",
    "india", "indian", "bihar", "between", "under", "among", "during", "after", "into",
}


def strip_devanagari(text: str) -> str:
    cleaned = DEVANAGARI_RE.sub(" ", text)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def devanagari_ratio(text: str) -> float:
    if not text:
        return 0.0
    dev = len("".join(DEVANAGARI_RE.findall(text)))
    non_ws = len(re.sub(r"\s+", "", text))
    return dev / max(1, non_ws)


def is_english_column(text: str) -> bool:
    """Distinguishes genuine English question columns from Hindi/KrutiDev/instruction pages."""
    if not text or devanagari_ratio(text) >= 0.30:
        return False
    # Reject KrutiDev legacy-font Hindi blocks & instruction pages (never match '_' fill-in-the-blank!)
    kruti_hits = len(re.findall(r"(?:[‡Òß›©µ]|H\$|Am°|Ho\$|go\s+H|‡ÌZ)", text))
    if kruti_hits >= 4:
        return False
    if "IMPORTANT INSTRUCTIONS" in text.upper() or "ENGLISH VERSION OF THE INSTRUCTIONS" in text.upper():
        return False
    words = re.findall(r"\b[a-z]{2,}\b", text.lower())
    if not words:
        return False
    stop_hits = sum(1 for w in words if w in COMMON_EN_WORDS)
    long_alpha = sum(1 for w in words if len(w) >= 4)
    return stop_hits >= 3 and long_alpha >= 5


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class WindowsOfflineOCR:
    """Offline Windows.Media.Ocr batch runner returning Y-band X-sorted reconstructed lines."""

    @staticmethod
    def is_available() -> bool:
        if os.name != "nt":
            return False
        try:
            out = subprocess.check_output(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "Add-Type -AssemblyName System.Runtime.WindowsRuntime; "
                    "[Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime] | Out-Null; "
                    "$e = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages(); "
                    "if ($e) { 'OK' }",
                ],
                text=True,
                timeout=15,
            )
            return "OK" in out
        except Exception:
            return False

    @staticmethod
    def _reconstruct_lines(words: List[Dict[str, Any]], y_tol: float = 13.0) -> str:
        if not words:
            return ""
        words_sorted = sorted(words, key=lambda w: float(w["Y"]))
        rows: List[List[Dict[str, Any]]] = []
        for w in words_sorted:
            if rows and abs(float(w["Y"]) - float(rows[-1][0]["Y"])) <= y_tol:
                rows[-1].append(w)
            else:
                rows.append([w])
        lines_out: List[str] = []
        for r in rows:
            r.sort(key=lambda w: float(w["X"]))
            lines_out.append(" ".join(str(w["T"]) for w in r))
        return "\n".join(lines_out)

    @classmethod
    def ocr_images(cls, image_paths: List[Path]) -> Dict[str, str]:
        if not image_paths:
            return {}
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
            json.dump([str(p) for p in image_paths], tf)
            list_json_path = tf.name

        ps_script = f"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {{ $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' }})[0]
function Await($WinRtTask, $ResultType) {{
    $asTask = $asTaskGeneric.MakeGenericMethod($ResultType)
    $netTask = $asTask.Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    return $netTask.Result
}}
$ocr = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
$paths = Get-Content -Raw -Path "{list_json_path}" | ConvertFrom-Json
$out = @{{}}
foreach ($p in $paths) {{
    $sf = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($p)) ([Windows.Storage.StorageFile])
    $st = Await ($sf.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
    $dec = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($st)) ([Windows.Graphics.Imaging.BitmapDecoder])
    $bmp = Await ($dec.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
    $res = Await ($ocr.RecognizeAsync($bmp)) ([Windows.Media.Ocr.OcrResult])
    $words = @()
    foreach ($line in $res.Lines) {{
        foreach ($w in $line.Words) {{
            $words += [PSCustomObject]@{{ X=[math]::Round($w.BoundingRect.X,1); Y=[math]::Round($w.BoundingRect.Y,1); T=$w.Text }}
        }}
    }}
    $out[$p] = $words
    $st.Dispose()
}}
$out | ConvertTo-Json -Depth 4 -Compress
"""
        try:
            raw_json = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", ps_script],
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=600,
            )
            raw_map = json.loads(raw_json) if raw_json.strip() else {}
            out: Dict[str, str] = {}
            for p_str, words in raw_map.items():
                if isinstance(words, dict):
                    words = [words]
                out[p_str] = cls._reconstruct_lines(words or [])
            return out
        finally:
            try:
                os.remove(list_json_path)
            except OSError:
                pass


class BilingualBPSCParser:
    """Parses BPSC Prelims booklets (PDF, structured JSON, or structured CSV) into 150-slot records."""

    def __init__(
        self,
        cache_dir: Optional[Path] = None,
        enable_ocr: bool = True,
        ocr_rules_path: Optional[Path] = None,
    ):
        self.cache_dir = Path(cache_dir) if cache_dir else Path(".ocr_cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.enable_ocr = enable_ocr
        if ocr_rules_path is None:
            ocr_rules_path = Path(__file__).resolve().parent.parent.parent / "data" / "registry" / "ocr_repair_rules.yaml"
        self.ocr_rules = load_ocr_repair_rules(Path(ocr_rules_path))
        self.font_audits: Dict[str, Any] = {}
        self.ocr_repairs_log: List[Dict[str, str]] = []

    def parse_source(
        self,
        cycle: str,
        exam_date: str,
        source_path: Path,
        key_path: Optional[Path] = None,
        booklet_series: Optional[str] = None,
        deleted_questions: Optional[List[int]] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        ext = source_path.suffix.lower()
        if ext == ".json":
            return self._parse_structured_json(cycle, exam_date, source_path, deleted_questions=deleted_questions)
        if ext == ".csv":
            return self._parse_structured_csv(cycle, exam_date, source_path, deleted_questions=deleted_questions)
        if ext == ".pdf":
            return self._parse_pdf_booklet(
                cycle, exam_date, source_path,
                key_path=key_path,
                booklet_series=booklet_series,
                deleted_questions=deleted_questions,
            )
        raise ValueError(f"Unsupported PYQ source extension: {source_path}")

    def _parse_structured_json(
        self, cycle: str, exam_date: str, path: Path, deleted_questions: Optional[List[int]] = None
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        items = payload.get("questions", payload) if isinstance(payload, dict) else payload
        del_set = set(int(x) for x in (deleted_questions or []))
        rows_by_q: Dict[int, Dict[str, Any]] = {}
        for item in items:
            q_num = int(item.get("q_num") or item.get("question_number"))
            opts = item.get("options", {})
            correct = item.get("correct_answer") or item.get("correct_option")
            is_del = (
                bool(item.get("is_deleted", False))
                or str(correct).strip().upper() in {"DELETED", "CANCELLED", "X", "*"}
                or q_num in del_set
            )
            rows_by_q[q_num] = {
                "exam_cycle": cycle,
                "exam_date": exam_date,
                "q_num": q_num,
                "question_text": strip_devanagari(str(item.get("question_text") or item.get("question_en") or item.get("question") or "")),
                "option_a": strip_devanagari(str(item.get("option_a") or opts.get("A") or "")),
                "option_b": strip_devanagari(str(item.get("option_b") or opts.get("B") or "")),
                "option_c": strip_devanagari(str(item.get("option_c") or opts.get("C") or "")),
                "option_d": strip_devanagari(str(item.get("option_d") or opts.get("D") or "")),
                "option_e": strip_devanagari(str(item.get("option_e") or opts.get("E") or "")) or None,
                "correct_answer": None if is_del else (str(correct).strip().upper() if correct else None),
                "is_deleted": is_del,
                "parse_status": "OFFICIAL_DELETED" if is_del else "OK",
                "source_mode": "structured_json",
            }
        rows = self._finalize_150_slots(cycle, exam_date, rows_by_q, "structured_json")
        return rows, self._build_parse_stats(rows, "structured_json")

    def _parse_structured_csv(
        self, cycle: str, exam_date: str, path: Path, deleted_questions: Optional[List[int]] = None
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        df = pd.read_csv(path, dtype=str).fillna("")
        del_set = set(int(x) for x in (deleted_questions or []))
        rows_by_q: Dict[int, Dict[str, Any]] = {}
        for _, r in df.iterrows():
            q_num = int(r.get("q_num") or r.get("question_number"))
            correct = r.get("correct_answer") or r.get("correct_option") or ""
            is_del = (
                str(r.get("is_deleted", "")).lower() in {"true", "1", "yes"}
                or correct.strip().upper() in {"DELETED", "CANCELLED", "X", "*"}
                or q_num in del_set
            )
            rows_by_q[q_num] = {
                "exam_cycle": cycle,
                "exam_date": exam_date,
                "q_num": q_num,
                "question_text": strip_devanagari(str(r.get("question_text") or r.get("question_en") or "")),
                "option_a": strip_devanagari(str(r.get("option_a", ""))),
                "option_b": strip_devanagari(str(r.get("option_b", ""))),
                "option_c": strip_devanagari(str(r.get("option_c", ""))),
                "option_d": strip_devanagari(str(r.get("option_d", ""))),
                "option_e": strip_devanagari(str(r.get("option_e", ""))) or None,
                "correct_answer": None if is_del else (correct.strip().upper() or None),
                "is_deleted": is_del,
                "source_mode": "structured_csv",
            }
        rows = self._finalize_150_slots(cycle, exam_date, rows_by_q, "structured_csv")
        return rows, self._build_parse_stats(rows, "structured_csv")

    def _extract_pdf_column_streams(self, pdf_path: Path, cycle: str) -> Tuple[List[str], str]:
        self.font_audits[cycle] = audit_pdf_fonts(pdf_path)
        doc = pymupdf.open(pdf_path)
        native_chars = sum(len(doc[i].get_text("text").strip()) for i in range(min(5, len(doc))))

        if native_chars >= 200:
            streams: List[str] = []
            for pno in range(len(doc)):
                page = doc[pno]
                ordered_cols = column_boxes(page, header_margin=0.0, footer_margin=0.925, no_image_text=True)
                by_col: Dict[int, List[str]] = {}
                for blk in ordered_cols:
                    by_col.setdefault(int(blk["col_idx"]), []).extend(blk["lines"])
                for col_idx in sorted(by_col.keys()):
                    col_text = "\n".join(l.strip() for l in by_col[col_idx] if l.strip())
                    if col_text and devanagari_ratio(col_text) < 0.45 and is_english_column(col_text):
                        streams.append(strip_devanagari(col_text))
            return streams, "pymupdf_text_blocks"

        pdf_sha = _file_sha256(pdf_path)
        cache_file = self.cache_dir / f"{cycle}_{pdf_sha[:12]}_v2.json"
        if cache_file.exists():
            with open(cache_file, "r", encoding="utf-8") as f:
                cached = json.load(f)
            return cached.get("streams", []), "cached_ocr_blocks_v2"

        if not self.enable_ocr or not WindowsOfflineOCR.is_available():
            return [], "scanned_pdf_no_ocr"

        streams = []
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)

            # Detect whether English pages live on odd or even page indices by probing pages 1..4
            probe_paths: List[Tuple[int, Path]] = []
            for pno in range(1, min(5, len(doc))):
                page = doc[pno]
                mid_x = page.rect.width * 0.5
                pix = page.get_pixmap(matrix=pymupdf.Matrix(2.2, 2.2), clip=pymupdf.Rect(0, 0, mid_x, page.rect.height))
                img = ImageEnhance.Contrast(Image.frombytes("RGB", [pix.width, pix.height], pix.samples).convert("L")).enhance(1.8)
                p = td_path / f"probe_{pno}.png"
                img.save(p)
                probe_paths.append((pno, p))

            probe_res = WindowsOfflineOCR.ocr_images([p for _, p in probe_paths])
            odd_en = any((pno % 2 == 1) and is_english_column(probe_res.get(str(p), "")) for pno, p in probe_paths)
            even_en = any((pno % 2 == 0) and is_english_column(probe_res.get(str(p), "")) for pno, p in probe_paths)

            if odd_en and not even_en:
                target_pages = [pno for pno in range(1, len(doc)) if pno % 2 == 1]
            elif even_en and not odd_en:
                target_pages = [pno for pno in range(2, len(doc)) if pno % 2 == 0]
            else:
                target_pages = list(range(1, len(doc)))

            img_paths: List[Path] = []
            for pno in target_pages:
                page = doc[pno]
                mid_x = page.rect.width * 0.5
                for side, clip in [
                    ("L", pymupdf.Rect(0, 0, min(page.rect.width, mid_x + 12), page.rect.height)),
                    ("R", pymupdf.Rect(max(0, mid_x - 16), 0, page.rect.width, page.rect.height)),
                ]:
                    pix = page.get_pixmap(matrix=pymupdf.Matrix(2.5, 2.5), clip=clip)
                    img = ImageEnhance.Contrast(Image.frombytes("RGB", [pix.width, pix.height], pix.samples).convert("L")).enhance(1.8)
                    out_img = td_path / f"p{pno:03d}_{side}.png"
                    img.save(out_img)
                    img_paths.append(out_img)

            ocr_map: Dict[str, str] = {}
            for i in range(0, len(img_paths), 25):
                ocr_map.update(WindowsOfflineOCR.ocr_images(img_paths[i : i + 25]))

            for p in img_paths:
                txt = ocr_map.get(str(p), "")
                if txt and is_english_column(txt):
                    streams.append(strip_devanagari(txt))

        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump({"cycle": cycle, "pdf_sha256": pdf_sha, "streams": streams}, f)
        return streams, "windows_offline_ocr_v2"

    @staticmethod
    def _parse_question_stream(streams: List[str]) -> Dict[int, Dict[str, Any]]:
        """Stitches sequential 1..150 questions from Y-ordered English column streams."""
        lines: List[str] = []
        noise_re = re.compile(
            r"^(?:\[P\.T\.O\.|\[Contd\.|SPACE FOR ROUGH|DO NOT OPEN|GENERAL STUDIES|"
            r"Booklet Series|Candidate|\d{2}[–\-/][A-Z]+/)",
            re.I,
        )
        for chunk in streams:
            if not is_english_column(chunk):
                continue
            for raw_line in chunk.splitlines():
                line = raw_line.strip()
                if not line or noise_re.match(line):
                    continue
                # Split merged trailing question headers after Option E / option text
                split_m = re.search(
                    r"(?:of the above(?:\s*/\s*More than one of the above)?|\([D-E]\))\s+(?:['\"\'\*•a-z0-9]{1,5}\s+)?[\*\•\|]?([0-9OIlS]{1,3}\.\s+[A-Z].*)$",
                    line,
                )
                if split_m:
                    head = line[: split_m.start(1)].rstrip("*•| ").strip()
                    tail = split_m.group(1).strip()
                    if head:
                        lines.append(head)
                    lines.append(tail)
                    continue
                # Split unnumbered stem immediately following "None of the above" / "More than one of the above"
                unnum_m = re.search(
                    r"^(.*?(?:None of the above(?:\s*/\s*More than one of the above)?|More than one of the above))\s+([A-Z][a-z]{2,}\s+[a-z].{15,})$",
                    line,
                )
                if unnum_m:
                    lines.append(unnum_m.group(1).strip())
                    lines.append(unnum_m.group(2).strip())
                    continue
                # Strip stray short gutter noise token before a question header or option letter (e.g. "irecV (E)", "'in 14.", "loli 12.")
                line = re.sub(r"^(?:[•\*±=\-\.\'\"`]+|[A-Za-z\'\"•\*±\$]{1,6})\s+(\d{1,3}\.\s+[A-Z]|\([A-Ea-e]\))", r"\1", line)
                # Normalize clipped opening paren on "(E) None of the above" -> ") None of the above"
                line = re.sub(r"^\)\s*(None of the above)", r"(E) \1", line, flags=re.I)
                line = re.sub(r"^\)\s*(More than one of the above)", r"(D) \1", line, flags=re.I)
                # Strip single stray char glued onto question number (e.g. "s31.", "*54.", "$7.")
                line = re.sub(r"^[s\*•\|](\d{1,3}\.\s+[A-Z])", r"\1", line)
                line = re.sub(r"^\$(\d{1,2}\.\s+[A-Z])", lambda m: "4" + m.group(1), line)
                lines.append(line)

        questions: Dict[int, Dict[str, Any]] = {}
        cur_q: Optional[int] = None
        cur_opt: Optional[str] = None
        expected_q = 1

        def ensure_q(qn: int) -> Dict[str, Any]:
            if qn not in questions:
                questions[qn] = {
                    "q_num": qn,
                    "stem_lines": [],
                    "options": {"A": [], "B": [], "C": [], "D": [], "E": []},
                }
            return questions[qn]

        for line in lines:
            qm = Q_START_RE.match(line)
            if qm:
                cand_num = _normalize_ocr_qnum(qm.group(1))
                rest = qm.group(2).strip()
                prev_has_options = cur_q is not None and (
                    bool(questions[cur_q]["options"]["C"])
                    or bool(questions[cur_q]["options"]["D"])
                )
                # Bare number with no stem on same line: valid if >=6 and advancing reasonably (not an in-question 1..5 item)
                if not rest:
                    if cand_num is None or (cand_num <= 5 and cur_opt in {"A", "B", "C"}) or (cand_num != expected_q and cur_opt in {"A", "B", "C"}):
                        cand_num = None

                # Recover leading-digit gutter clips only when prior Q completed (D/E) AND current line carries real stem text
                raw_norm = re.sub(r"\s+", "", qm.group(1)).replace("I", "1").replace("l", "1").replace("S", "5").replace("O", "0")
                if len(rest) >= 8 and raw_norm.isdigit() and (cur_opt in {"D", "E"} or cur_q is None):
                    rd = int(raw_norm)
                    if rd > 150 or rd == 0 or (cand_num is not None and cand_num < expected_q):
                        # Only recover if exact cand_num itself isn't an unseen real question nearby
                        if cand_num is None or cand_num > 150 or cand_num == 0 or cand_num in questions or abs(cand_num - expected_q) > 8:
                            for delta in range(0, 4):
                                probe = expected_q + delta
                                if probe <= 150 and (probe % 100 == rd % 100 or probe % 10 == rd or rd % 100 == probe):
                                    cand_num = probe
                                    break

                is_sequential = cand_num is not None and (
                    (cand_num == expected_q)
                    or (cand_num >= 6 and cand_num not in questions and abs(cand_num - expected_q) <= 10 and (len(rest) >= 8 or prev_has_options or cur_opt in {"D", "E"}))
                    or (len(rest) >= 6 and expected_q < cand_num <= expected_q + 4 and (cur_q is None or prev_has_options or cur_opt is not None))
                    or (len(rest) >= 6 and cand_num > expected_q and cand_num <= 150 and cur_opt in {"D", "E"})
                )
                if cand_num is not None and 1 <= cand_num <= 150 and is_sequential and cand_num not in questions:
                    cur_q = cand_num
                    expected_q = max(expected_q, cand_num + 1)
                    cur_opt = None
                    rec = ensure_q(cur_q)
                    if rest:
                        rec["stem_lines"].append(rest)
                    continue

            if cur_q is None:
                continue

            # Implicit next question when a clear sentence or garbled-number header ("ZMI. Which...", "O. The...") starts after Option (E)/(D)
            garbled_q_m = re.match(r"^[A-Z0-9\$]{1,4}\.\s+([A-Z][a-z]{2,}\s+.{14,})$", line)
            if (
                cur_opt in {"D", "E"}
                and expected_q <= 150
                and expected_q not in questions
                and not OPTION_LINE_RE.match(line)
                and not re.match(r"^(?:None of the above|More than one|of the above|above|\d+\s*$)", line, re.I)
                and (
                    garbled_q_m is not None
                    or (
                        len(line) >= 22
                        and re.match(r"^[A-Z][a-z]{2,}\s+[a-z]", line)
                        and (cur_opt == "E" or line.endswith("?") or line.endswith(":") or re.match(r"^(?:Which|Who|What|Where|When|Consider|Match|Arrange|How|Why)\b", line))
                    )
                )
            ):
                cur_q = expected_q
                expected_q += 1
                cur_opt = None
                rec = ensure_q(cur_q)
                rec["stem_lines"].append(garbled_q_m.group(1).strip() if garbled_q_m else line)
                continue

            # Inline multi-option line check
            inline_opts = list(re.finditer(r"\(([A-Ea-e])\)\s*", line))
            if inline_opts and (len(inline_opts) >= 2 or OPTION_LINE_RE.match(line)):
                for idx, m in enumerate(inline_opts):
                    opt_letter = m.group(1).upper()
                    start = m.end()
                    end = inline_opts[idx + 1].start() if idx + 1 < len(inline_opts) else len(line)
                    seg = line[start:end].strip()
                    if seg:
                        questions[cur_q]["options"][opt_letter].append(seg)
                    cur_opt = opt_letter
                continue

            if cur_opt is not None:
                questions[cur_q]["options"][cur_opt].append(line)
            else:
                questions[cur_q]["stem_lines"].append(line)

        parsed: Dict[int, Dict[str, Any]] = {}
        for qn, data in questions.items():
            parsed[qn] = {
                "q_num": qn,
                "question_text": re.sub(r"\s+", " ", " ".join(data["stem_lines"])).strip(),
                "option_a": re.sub(r"\s+", " ", " ".join(data["options"]["A"])).strip(),
                "option_b": re.sub(r"\s+", " ", " ".join(data["options"]["B"])).strip(),
                "option_c": re.sub(r"\s+", " ", " ".join(data["options"]["C"])).strip(),
                "option_d": re.sub(r"\s+", " ", " ".join(data["options"]["D"])).strip(),
                "option_e": re.sub(r"\s+", " ", " ".join(data["options"]["E"])).strip() or None,
                "correct_answer": None,
                "is_deleted": False,
            }
        return parsed

    def _align_answer_key(
        self,
        parsed: Dict[int, Dict[str, Any]],
        key_path: Optional[Path],
        booklet_series: Optional[str] = None,
        deleted_questions: Optional[List[int]] = None,
    ) -> None:
        key_map: Dict[int, str] = {}
        if key_path and key_path.exists():
            ext = key_path.suffix.lower()
            if ext == ".json":
                with open(key_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                for k, v in data.items():
                    if str(k).isdigit():
                        key_map[int(k)] = str(v).strip().upper()
            elif ext == ".csv":
                df = pd.read_csv(key_path, dtype=str).fillna("")
                for _, r in df.iterrows():
                    qn = int(r.get("q_num") or r.get("question_number"))
                    ans = str(r.get("correct_answer") or r.get("answer") or "").strip().upper()
                    key_map[qn] = ans
            elif ext == ".pdf":
                import pdfplumber
                with pdfplumber.open(key_path) as kpdf:
                    full_txt = "\n".join((p.extract_text() or "") for p in kpdf.pages)
                col_idx = 0
                hdr_sets = re.findall(r"(SET\s*[-]?\s*[A-Z])", full_txt[:1500], re.I)
                if booklet_series:
                    target_norm = re.sub(r"[^A-Z0-9]", "", booklet_series.upper())
                    for idx, hs in enumerate(hdr_sets[:4]):
                        if re.sub(r"[^A-Z0-9]", "", hs.upper()) == target_norm:
                            col_idx = idx
                            break
                for ln in full_txt.splitlines():
                    ln_s = ln.strip()
                    # Match 4-column table rows: "14 C 14 Deleted 14 D 14 A" OR "11. Delete d 41. Deleted 111. Deleted 136. Deleted"
                    pairs = re.findall(r"\b(\d{1,3})\.?\s+(Delete\s*d|[A-EX*])\b", ln_s, re.I)
                    if len(pairs) >= 2 and col_idx < len(pairs):
                        qn = int(pairs[col_idx][0])
                        ans_raw = re.sub(r"\s+", "", pairs[col_idx][1]).upper()
                        if 1 <= qn <= 150:
                            key_map[qn] = "DELETED" if ans_raw.startswith("DELETE") else ans_raw
                if not key_map and len(hdr_sets) < 2:
                    for m in re.finditer(r"\b(\d{1,3})\.?\s+(Delete\s*d|[A-EX*])\b", full_txt, re.I):
                        qn = int(m.group(1))
                        if 1 <= qn <= 150 and qn not in key_map:
                            ans_raw = re.sub(r"\s+", "", m.group(2)).upper()
                            key_map[qn] = "DELETED" if ans_raw.startswith("DELETE") else ans_raw

        for qn in (deleted_questions or []):
            key_map[int(qn)] = "DELETED"

        for qn, ans in key_map.items():
            if qn in parsed:
                if ans in {"DELETED", "CANCELLED", "X", "*"}:
                    parsed[qn]["is_deleted"] = True
                    parsed[qn]["correct_answer"] = None
                    parsed[qn]["parse_status"] = "OFFICIAL_DELETED"
                elif ans in {"A", "B", "C", "D", "E"}:
                    parsed[qn]["correct_answer"] = ans

    def _parse_pdf_booklet(
        self,
        cycle: str,
        exam_date: str,
        pdf_path: Path,
        key_path: Optional[Path] = None,
        booklet_series: Optional[str] = None,
        deleted_questions: Optional[List[int]] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        streams, mode = self._extract_pdf_column_streams(pdf_path, cycle)
        parsed = self._parse_question_stream(streams)
        self._align_answer_key(parsed, key_path, booklet_series=booklet_series, deleted_questions=deleted_questions)
        rows = self._finalize_150_slots(
            cycle,
            exam_date,
            parsed,
            mode,
            ocr_rules=self.ocr_rules,
            ocr_log=self.ocr_repairs_log,
            has_corrupted_hindi_fonts=bool(self.font_audits.get(cycle, {}).get("has_corrupted_hindi_fonts", False)),
        )
        return rows, self._build_parse_stats(rows, mode)

    @staticmethod
    def _finalize_150_slots(
        cycle: str,
        exam_date: str,
        rows_by_q: Dict[int, Dict[str, Any]],
        mode: str,
        ocr_rules: Optional[List[Dict[str, str]]] = None,
        ocr_log: Optional[List[Dict[str, str]]] = None,
        has_corrupted_hindi_fonts: bool = False,
    ) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        rules = ocr_rules or []
        for q_num in range(1, 151):
            base = rows_by_q.get(
                q_num,
                {
                    "q_num": q_num,
                    "question_text": "",
                    "option_a": "",
                    "option_b": "",
                    "option_c": "",
                    "option_d": "",
                    "option_e": None,
                    "correct_answer": None,
                    "is_deleted": False,
                    "parse_status": "EMPTY_UNRECOVERABLE",
                },
            )
            qid = f"{cycle}_Q{q_num:03d}"
            q_text = normalize_english_text(str(base.get("question_text", "")))
            q_text, rep_q = apply_ocr_repair_rules(q_text, rules, question_id=qid, cycle=cycle)
            if ocr_log is not None and rep_q:
                ocr_log.extend(rep_q)

            opts_clean: Dict[str, Optional[str]] = {}
            for ok in ("option_a", "option_b", "option_c", "option_d", "option_e"):
                ov = base.get(ok)
                if ov is None and ok == "option_e":
                    opts_clean[ok] = None
                    continue
                ov_norm = normalize_english_text(str(ov or ""))
                ov_norm, rep_o = apply_ocr_repair_rules(ov_norm, rules, question_id=qid, cycle=cycle)
                if ocr_log is not None and rep_o:
                    ocr_log.extend(rep_o)
                opts_clean[ok] = (ov_norm or None) if ok == "option_e" else ov_norm

            raw_hi_str = str(base.get("raw_hi", "") or "")
            hi_eval = evaluate_hindi_sanity(raw_hi_str)
            if has_corrupted_hindi_fonts:
                hi_valid = False
                hi_score = 0.0
            else:
                hi_valid = bool(hi_eval["hindi_text_valid"])
                hi_score = float(hi_eval["hindi_quality_score"])

            is_del = bool(base.get("is_deleted", False))
            if is_del:
                parse_status = str(base.get("parse_status") or "OFFICIAL_DELETED")
            elif len(q_text) < 8:
                is_del = True
                parse_status = "EMPTY_UNRECOVERABLE"
            else:
                parse_status = "OK"
            rows.append(
                {
                    "exam_cycle": cycle,
                    "exam_date": exam_date,
                    "q_num": q_num,
                    "question_text": q_text,
                    "option_a": opts_clean["option_a"] or "",
                    "option_b": opts_clean["option_b"] or "",
                    "option_c": opts_clean["option_c"] or "",
                    "option_d": opts_clean["option_d"] or "",
                    "option_e": opts_clean["option_e"],
                    "correct_answer": None if is_del else base.get("correct_answer"),
                    "is_deleted": is_del,
                    "parse_status": parse_status,
                    "source_mode": mode,
                    "hindi_quality_score": hi_score,
                    "hindi_text_valid": hi_valid,
                }
            )
        return rows

    @staticmethod
    def _build_parse_stats(rows: List[Dict[str, Any]], mode: str) -> Dict[str, Any]:
        active = [r for r in rows if not r["is_deleted"]]
        deleted = [r for r in rows if r["is_deleted"]]
        empty_unrec = [r for r in rows if r.get("parse_status") == "EMPTY_UNRECOVERABLE"]
        official_del = [r for r in rows if r.get("parse_status") == "OFFICIAL_DELETED"]
        non_empty_active = [r for r in active if len(str(r["question_text"]).strip()) >= 8]
        completeness = len(non_empty_active) / max(1, len(active))
        return {
            "source_mode": mode,
            "total_slots": len(rows),
            "active_slots": len(active),
            "deleted_slots": len(deleted),
            "official_deleted_slots": len(official_del),
            "empty_unrecoverable_slots": len(empty_unrec),
            "non_empty_active_slots": len(non_empty_active),
            "active_completeness": round(completeness, 4),
            "passed_99pct_gate": (len(rows) == 150 and completeness >= 0.99),
        }
