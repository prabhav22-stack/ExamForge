"""Shared presentation for checked answers and saved questions."""
import re
from typing import Any, Tuple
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


def solution(row):
    text = clean_text(row.get("explanation_text"))
    if text:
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
