"""Shared presentation for checked answers and saved questions."""
import json
import re
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlsplit

import streamlit as st

from ui.labels import booklet_label


def preview_explanation(text: Any, limit: int = 700) -> Tuple[str, bool]:
    """First ~limit chars of an explanation (sentence-boundary cut) + flag.

    Some bank explanations are whole booklet chunks (4k-18k chars). The UI
    shows this preview and offers the full text behind an expander instead
    of pushing the next question a full screen down. Lives here (not in
    exam_runner) so this module needs no circular import.
    """
    full = str(text or "").strip()
    if len(full) <= limit:
        return full, False
    cut = full.rfind(". ", 0, limit)
    if cut < limit // 2:
        cut = limit
    return full[:cut].rstrip() + " …", True


def clean_text(value):
    text = str(value or "").strip()
    if text.lower() in {"nan", "none", "external_prep"}:
        return ""
    return re.sub(r"【[^】]*†[^】]*】", "", text).strip()


def structured_explanation(row) -> Optional[Dict[str, Any]]:
    """Parse WP43 structured explanation JSON if present and sane."""
    raw = row.get("explanation_structured_json") if hasattr(row, "get") else None
    data = raw if isinstance(raw, dict) else None
    if data is None and isinstance(raw, str) and raw.strip() not in ("", "nan", "None", "{}"):
        try:
            parsed = json.loads(raw)
            data = parsed if isinstance(parsed, dict) else None
        except Exception:
            data = None
    if not data or not str(data.get("core_answer") or "").strip():
        return None
    return data


def solution(row):
    structured = structured_explanation(row)
    text = clean_text(row.get("explanation_text"))
    if structured:
        st.markdown("**Explanation**")
        with st.container(border=True):
            st.markdown("**Core Answer**")
            st.write(clean_text(structured.get("core_answer")))
        facts = [clean_text(f) for f in (structured.get("key_facts") or []) if clean_text(f)]
        if facts:
            st.markdown("**Key Exam Facts**")
            for fact in facts:
                st.markdown(f"- {fact}")
        elim = [clean_text(e) for e in (structured.get("option_elimination") or []) if clean_text(e)]
        if elim:
            st.markdown("**Option Breakdown**")
            for entry in elim:
                st.markdown(f"- {entry}")
        hook = clean_text(structured.get("memory_hook"))
        if hook:
            st.caption(f"🧠 Memory hook — {hook}")
    elif text:
        summary, long = preview_explanation(text)
        st.markdown("**Explanation**")
        st.write(summary)
        if long:
            with st.expander("Read full explanation"):
                st.write(text)
    for key, label in [("distractor_explanation", "Why the other options are incorrect"),
                       ("key_takeaway", "Key takeaway")]:
        detail = clean_text(row.get(key))
        if detail:
            with st.expander(label):
                st.write(detail)
    url = clean_text(row.get("ca_source_url"))
    try:
        source = urlsplit(url)
        if source.scheme in {"http", "https"} and source.hostname:
            st.link_button(f"Source · {source.hostname.removeprefix('www.')}", url,
                           icon=":material/open_in_new:")
    except ValueError:
        pass
    ref = clean_text(row.get("booklet_refs"))
    if ref:
        st.caption(booklet_label(ref))
