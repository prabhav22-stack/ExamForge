"""WP44.2: .apkg (genanki) and Markdown-notes exporters.

Deck/model IDs are stable hashes of the deck name so re-importing an
updated deck updates existing cards instead of duplicating them.
"""

from __future__ import annotations

import hashlib
import html
import re
import tempfile
from pathlib import Path
from typing import List

from backend.study_schemas import AtomicAnkiCard, RevisionNotePacket

_CARD_CSS = """
.card {
  font-family: -apple-system, "Segoe UI", Roboto, sans-serif;
  font-size: 19px;
  line-height: 1.55;
  text-align: left;
  color: #1a1a2e;
  background: #f8f9ff;
  padding: 18px 14px;
}
@media (prefers-color-scheme: dark) {
  .card { color: #e8eaf6; background: #141824; }
}
.cloze { font-weight: 700; color: #4f46e5; border-bottom: 2px solid #6366f1; }
@media (prefers-color-scheme: dark) { .cloze { color: #a5b4fc; } }
hr#answer { border: 0; border-top: 2px solid #6366f1; margin: 16px 0; }
.tag { color: #818cf8; font-size: 12px; }
"""


def _stable_id(name: str) -> int:
    return int(hashlib.sha256(name.encode("utf-8")).hexdigest()[:8], 16) & 0x3FFFFFFF


def _card_guid(card_id: str) -> str:
    return hashlib.md5(card_id.encode("utf-8")).hexdigest()[:10]


def deck_id_for(deck_name: str) -> int:
    return _stable_id(f"ExamForge deck::{deck_name}")


def basic_model_id() -> int:
    return _stable_id("ExamForge Contrast QA v1")


def cloze_model_id() -> int:
    return _stable_id("ExamForge Cloze v1")


_CLOZE_RE = re.compile(r"\{\{c\d+::.+?\}\}", re.DOTALL)


def _format_card_html(text: str) -> str:
    escaped = html.escape(str(text or "").strip(), quote=False)
    return escaped.replace("\r\n", "\n").replace("\r", "\n").replace("\n", "<br>")


def _ensure_cloze_front(front: str, back: str) -> str:
    front_html = _format_card_html(front)
    if _CLOZE_RE.search(front_html):
        return front_html
    back_clean = str(back or "").strip()
    if back_clean and len(back_clean) <= 60:
        back_esc = html.escape(back_clean, quote=False)
        idx = front_html.lower().find(back_esc.lower())
        if idx >= 0:
            matched = front_html[idx : idx + len(back_esc)]
            return f"{front_html[:idx]}{{{{c1::{matched}}}}}{front_html[idx + len(back_esc):]}"
        return f"{front_html}<br>{{{{c1::{back_esc}}}}}"
    return f"{{{{c1::{front_html or 'Review'}}}}}"


def _sanitize_tags(tags: List[str] | None) -> List[str]:
    clean: List[str] = []
    for t in tags or []:
        tok = re.sub(r"\s+", "_", str(t or "").strip())
        if tok and tok not in clean:
            clean.append(tok)
    return clean


def export_anki_apkg(cards: List[AtomicAnkiCard], deck_name: str = "ExamForge Revision") -> bytes:
    if not cards:
        raise ValueError("Cannot export an empty Anki deck.")

    import genanki

    basic_model = genanki.Model(
        basic_model_id(),
        "ExamForge Contrast QA",
        fields=[{"name": "Front"}, {"name": "Back"}],
        templates=[{
            "name": "Card 1",
            "qfmt": "{{Front}}",
            "afmt": '{{FrontSide}}<hr id="answer">{{Back}}',
        }],
        css=_CARD_CSS,
    )
    cloze_model = genanki.Model(
        cloze_model_id(),
        "ExamForge Cloze",
        fields=[{"name": "Text"}, {"name": "Extra"}],
        templates=[{
            "name": "Cloze 1",
            "qfmt": "{{cloze:Text}}",
            "afmt": '{{cloze:Text}}<hr id="answer">{{Extra}}',
        }],
        css=_CARD_CSS,
        model_type=genanki.Model.CLOZE,
    )
    deck = genanki.Deck(deck_id=deck_id_for(deck_name), name=deck_name)
    for card in cards:
        back_html = _format_card_html(card.back)
        if card.card_type == "CLOZE":
            model, fields = cloze_model, [_ensure_cloze_front(card.front, card.back), back_html]
        else:
            model, fields = basic_model, [_format_card_html(card.front), back_html]
        deck.add_note(genanki.Note(model=model, fields=fields, tags=_sanitize_tags(list(card.tags or [])),
                                   guid=_card_guid(card.card_id)))
    deck.add_model(basic_model)
    deck.add_model(cloze_model)

    tmp = tempfile.NamedTemporaryFile(suffix=".apkg", delete=False)
    tmp_path = Path(tmp.name)
    tmp.close()
    try:
        deck.write_to_file(str(tmp_path))
        return tmp_path.read_bytes()
    finally:
        tmp_path.unlink(missing_ok=True)


def _md_cell(text: object) -> str:
    return str(text or "").replace("|", "\\|").replace("\n", " ").strip()


def export_notes_markdown(packet: RevisionNotePacket) -> str:
    lines: List[str] = [f"# {packet.title}", ""]
    meta = []
    if packet.subject_id:
        meta.append(f"**Subject:** {packet.subject_id}")
    if packet.unit_ids:
        meta.append("**Units:** " + ", ".join(packet.unit_ids))
    if packet.booklet_refs:
        meta.append("**WP22 Booklet:** " + "; ".join(packet.booklet_refs))
    if meta:
        lines += ["  ".join(meta), ""]

    if packet.core_distillate:
        lines += ["## Core Distillate", ""]
        lines += [f"- {d}" for d in packet.core_distillate]
        lines.append("")

    table = packet.confusable_comparison_table
    if table.rows and table.columns:
        lines += ["## Confusable Pairs", ""]
        lines.append("| " + " | ".join(_md_cell(c) for c in table.columns) + " |")
        lines.append("| " + " | ".join("---" for _ in table.columns) + " |")
        for row in table.rows:
            cells = [_md_cell(row[i]) if i < len(row) else "" for i in range(len(table.columns))]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")

    if packet.connected_pyq_links:
        lines += ["## Connected PYQs", ""]
        for link in packet.connected_pyq_links:
            reason = f" — {link.connection_reason}" if link.connection_reason else ""
            lines.append(f"- **{link.question_id}** ({link.exam_cycle}){reason}: {link.one_line_takeaway}")
        lines.append("")

    if packet.possible_72nd_angles:
        lines += ["## Possible 72nd Angles", ""]
        for angle in packet.possible_72nd_angles:
            lines.append(f"- **{angle.angle_title}** [{angle.origin_tag}] — {angle.why_likely} "
                         f"Remember: {angle.key_fact_to_remember}")
        lines.append("")

    if packet.memory_hooks:
        lines += ["## Memory Hooks", ""]
        lines += [f"- 🧠 {h}" for h in packet.memory_hooks]
        lines.append("")

    return "\n".join(lines)
