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


@st.cache_data(show_spinner=False)
def _correction_sources():
    from pathlib import Path
    import json

    path = Path(__file__).resolve().parents[2] / "data/registry/correction_history.jsonl"
    if not path.exists():
        return {}
    return {item["question_id"]: item["source"] for item in
            (json.loads(line) for line in path.read_text("utf8").splitlines() if line)}


def solution(row, *, graph=None, store=None, attempted_ids=None, mastered_ids=None, allow_practise: bool = False):
    structured = structured_explanation(row)
    text = clean_text(row.get("explanation_text"))
    qid = str(row.get("question_id", ""))
    cycle = clean_text(row.get("exam_cycle"))
    source = "Question bank key" if qid.startswith("QB_") else f"{cycle} · Answer key"
    if clean_text(row.get("booklet_keys")):
        source = "68th BPSC · 2023 · Series A · [Final key](https://bpsc.bihar.gov.in/Archive/2023/NB-2023-03-17-02.pdf)"
    if row.get("is_72nd_ca_counterpart") and qid.startswith("CA72_"):
        source = f"Editorial current affairs · Event {clean_text(row.get('ca_event_date'))}"
    elif row.get("subject_id") == "CURRENT_AFFAIRS":
        source += " · Historical answer at exam time"
    verified = clean_text(row.get("verified_as_of"))
    if verified:
        source += f" · Verified {verified}"
    if structured or text:
        title = "Why this answer"
        if row.get("subject_id") == "MENTAL_ABILITY":
            title = "Worked solution"
        elif "statement" in str(row.get("stem_en", "")).lower():
            title = "Statement analysis"
        elif row.get("subject_id") == "POLITY":
            title = "Governing rule"
        st.markdown(f"#### {title}")
        core = clean_text(structured["core_answer"]) if structured else text
        summary, long = preview_explanation(core)
        if qid == "68th_Q150" and re.search(r"15\D+20\D+32\D+62\D+118\D+248", str(row.get("stem_en", ""))) and (
            clean_text(row.get("option_" + clean_text(row.get("correct_option")).lower())) == "428"
        ):
            st.markdown("The gaps are **5, 12, 30, 56, 130**. Each uses the next prime squared plus the next odd number.")
            st.latex(r"2^2+1=5,\quad 3^2+3=12,\quad 5^2+5=30")
            st.latex(r"7^2+7=56,\quad 11^2+9=130")
            st.latex(r"248+(13^2+11)=\boxed{428}")
        else:
            st.markdown(summary)
        if long:
            with st.expander("Full explanation", key=f"explanation_full_{qid}", on_change="rerun") as panel:
                if panel.open:
                    st.markdown(core)
        st.caption(source + " · Editorial explanation")
        details = structured or {}
        facts = [clean_text(f) for f in details.get("key_facts") or [] if clean_text(f)]
        hook = clean_text(details.get("memory_hook"))
        if facts or hook:
            with st.expander("Key exam facts and memory hook", key=f"explanation_facts_{qid}",
                             on_change="rerun") as panel:
                if panel.open:
                    for fact in dict.fromkeys(facts):
                        st.markdown(f"- {fact}")
                    if hook:
                        st.write(hook)
        if details.get("option_elimination") and not clean_text(row.get("option_order")):
            with st.expander("Compare the other options"):
                for entry in details["option_elimination"]:
                    st.markdown(f"- {clean_text(entry)}")
    else:
        st.caption(source + " · Explanation pending")
    for key, label in [("distractor_explanation", "Why the other options are incorrect"),
                       ("key_takeaway", "Key takeaway")]:
        detail = clean_text(row.get(key))
        if detail:
            with st.expander(label):
                st.write(detail)
    if clean_text(row.get("booklet_keys")):
        with st.expander("Original booklet keys"):
            st.write(row["booklet_keys"])
            st.caption("Letters refer to the original booklets. Shuffled practice uses the displayed order.")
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
    url = clean_text(row.get("ca_source_url")) or _correction_sources().get(qid, "")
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
