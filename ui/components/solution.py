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


@st.cache_resource(show_spinner=False)
def _cached_concept_graph():
    try:
        from pathlib import Path as _P

        from core.practice.analytics import playable_questions
        from core.practice.concept_graph import load_or_build
        from core.practice.question_bank import load_question_bank

        return load_or_build(playable_questions(load_question_bank(_P(__file__).resolve().parents[2])))
    except Exception:
        return None


def _reason_label(reason: str) -> str:
    if reason.startswith("DISTRACTOR_BRIDGE:"):
        return f"Distractor Bridge · {reason.split(':', 1)[1]}"
    if reason.startswith("SAME_BOOKLET_PAGE:"):
        return "Same Booklet Page"
    if reason.startswith("SEMANTIC_DIRECT_REPEAT:"):
        return f"Direct Repeat · TF-IDF {reason.split(':', 1)[1]}"
    if reason.startswith("SEMANTIC_SIBLING_CONCEPT:"):
        return "Sibling Concept"
    if reason == "SAME_SUBTOPIC":
        return "Same Subtopic"
    if reason.startswith("ARTICLE_ADJACENCY:"):
        return "Adjacent Articles"
    if reason == "CHRONOLOGY_ADJACENT":
        return "Chronology Adjacent"
    return reason


def _connected_concepts_section(row, graph, attempted_ids, allow_practise: bool) -> None:
    qid = str(row.get("question_id") or "")
    try:
        from core.practice.concept_graph import query_connected_concepts

        cluster = query_connected_concepts(
            graph, qid, top_k=5,
            attempted_ids={str(q) for q in (attempted_ids or [])},
        )
    except Exception:
        return
    if not cluster.direct_connected_pyqs and not cluster.possible_adjacent_angles:
        st.caption("No connected questions available.")
        return
    if cluster.direct_connected_pyqs:
        st.markdown("**Directly Connected PYQs**")
        for d in cluster.direct_connected_pyqs:
            reasons = " · ".join(_reason_label(r) for r in (d.get("edge_reasons") or []))
            st.write(f"**{d['question_id']}** ({d.get('exam_cycle') or 'PYQ'}) — {reasons}")
            if d.get("one_line_takeaway"):
                st.caption(d["one_line_takeaway"])
        if allow_practise:
            ids = [d["question_id"] for d in cluster.direct_connected_pyqs]
            if st.button("Practise Connected Set", key=f"practise_connected_{qid}", width="stretch"):
                st.session_state["wp42_drill_ids"] = ids
                st.session_state["wp42_drill_label"] = f"Connected to {qid}"
                st.session_state.pop("wp31_quiz", None)
                st.session_state.pop("active_session", None)
                st.rerun()
    if cluster.possible_adjacent_angles:
        st.markdown("**Possible 72nd Angles**")
        for a in cluster.possible_adjacent_angles[:5]:
            st.markdown(f"- **{a.get('angle_title')}** — {a.get('why_likely')}")


def solution(row, *, graph=None, store=None, attempted_ids=None, mastered_ids=None, allow_practise: bool = False):
    structured = structured_explanation(row)
    text = clean_text(row.get("explanation_text"))
    if structured:
        with st.container(border=True):
            st.markdown("#### Why this answer is correct")
            st.write(clean_text(structured.get("core_answer")))
        facts = [clean_text(f) for f in (structured.get("key_facts") or []) if clean_text(f)]
        if facts:
            st.markdown("**Key Exam Facts**")
            st.markdown("\n".join(f"- {fact}" for fact in facts))
        elim = [clean_text(e) for e in (structured.get("option_elimination") or []) if clean_text(e)]
        if elim:
            with st.expander("Compare the other options"):
                st.markdown("\n".join(f"- {entry}" for entry in elim))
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
    elif not row.get("distractor_explanation") and not row.get("key_takeaway"):
        st.caption("The source provides an answer key only.")
    for key, label in [("distractor_explanation", "Why the other options are incorrect"),
                       ("key_takeaway", "Key takeaway")]:
        detail = clean_text(row.get(key))
        if detail:
            with st.expander(label):
                st.write(detail)
    # WP44: connected concepts (instant zero-LLM PPR; graph is cached).
    qid = str(row.get("question_id") or "")
    if qid and not qid.startswith("QB_"):
        with st.expander("Connected Concepts & Possible 72nd Angles", key=f"connections_{qid}",
                         on_change="rerun") as panel:
            if panel.open:
                linked = graph if graph is not None else _cached_concept_graph()
                if linked is None or qid not in getattr(linked, "index_of", {}):
                    st.caption("No connected questions available.")
                else:
                    _connected_concepts_section(row, linked, attempted_ids, allow_practise)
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
