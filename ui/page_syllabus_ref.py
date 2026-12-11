"""
ui/page_syllabus_ref.py
WP38.5 Page 4: Searchable Subject Accordion, Reliability Pills
(INFORMATIVE-ROBUST / PRIOR-DRIVEN / FRAGILE), WP22 Booklet Page Badges,
Missing from booklets & Common confusing options.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from core.practice.analytics import compute_streak_and_coverage

REL_CLASS_BADGE = {
    "INFORMATIVE-ROBUST": "ef-badge-success",
    "PRIOR-DRIVEN": "ef-badge-accent",
    "FRAGILE": "ef-badge-warn",
}


@st.fragment
def render_syllabus_ref_page(
    bank_df: pd.DataFrame,
    attempts_df: pd.DataFrame,
    master: Dict[str, Any],
    root_dir: Path,
    practice_page=None,
) -> None:
    st.title("Syllabus")
    t_syl, t_bs, t_dw = st.tabs(["Subjects", "Missing from booklets", "Common confusing options"], key="syllabus_tab", on_change="rerun")

    if t_syl.open:
        with t_syl:
            r3_path = root_dir / "data" / "processed" / "round3_audit_report.json"
            r3 = json.loads(r3_path.read_text(encoding="utf-8")) if r3_path.exists() else {}
            r3_u_map = {u["unit_id"]: u for u in r3.get("p3_unit_classifications", [])}

            cov = compute_streak_and_coverage(bank_df, attempts_df)
            subj_cov = cov["subject_coverage"]

            brief_map = {b["unit_id"]: b for b in master.get("unit_intelligence_briefs", [])}
            units_by_subj: Dict[str, List[Dict[str, Any]]] = {}
            for u in sorted(master["unit_forecast"]["units"], key=lambda x: -float(x["expected_q_reconciled"])):
                units_by_subj.setdefault(str(u["subject_id"]), []).append(u)

            q_syl = st.text_input("Search Subject, Unit, or Booklet Citation", key="wp38_syl_search", placeholder="e.g. Modern, Gandhian, UDAAN, FRAGILE...")
            q_low = q_syl.strip().lower()

            subj_rows = []
            for s in sorted(master["subject_forecast"]["subjects"], key=lambda x: -float(x["expected_count"])):
                sid = str(s["subject_id"])
                sc = subj_cov.get(sid, {"cleared": 0, "total": 0, "pct": 0.0})
                subj_rows.append({
                    "subject_id": sid,
                    "subject_name": s["subject_name"],
                    "expected_q": round(float(s["expected_count"]), 2),
                    "pi_80": f"[{s['q10']:.0f}, {s['q90']:.0f}]",
                    "pyqs_cleared": f"{sc['cleared']}/{sc['total']} ({sc['pct']:.1f}%)",
                })
            with st.expander("Subject coverage", expanded=False):
                st.dataframe(pd.DataFrame(subj_rows), width="stretch", hide_index=True)

            st.markdown("##### Choose a unit")
            for s in sorted(master["subject_forecast"]["subjects"], key=lambda x: -float(x["expected_count"])):
                sid = str(s["subject_id"])
                sc = subj_cov.get(sid, {"cleared": 0, "total": 0, "pct": 0.0})
                s_units = units_by_subj.get(sid, [])

                matched_units = []
                for u in s_units:
                    uid = str(u["unit_id"])
                    br = brief_map.get(uid, {})
                    uname = str(br.get("unit_name", uid))
                    refs = "; ".join(r["citation"] for r in br.get("booklet_refs", []) if r.get("citation")) or "Additional reading required"
                    rel = str(r3_u_map.get(uid, {}).get("reliability_class", "N/A"))
                    blob = f"{sid} {s['subject_name']} {uid} {uname} {refs} {rel}".lower()
                    if not q_low or q_low in blob:
                        matched_units.append((u, uname, refs, r3_u_map.get(uid, {})))

                if not matched_units:
                    continue

                answered = attempts_df[attempts_df.subject_id.eq(sid) & attempts_df.outcome.isin(["CORRECT","WRONG"])]
                accuracy = f"{answered.outcome.eq('CORRECT').mean():.0%}" if len(answered) else "—"
                hdr = (f"{s['subject_name']} · ~{s['expected_count']:.0f} questions · "
                       f"{sc['pct']:.0f}% covered · {accuracy} accuracy")
                with st.expander(hdr, expanded=bool(q_low), key=f"units_{sid}_{bool(q_low)}", on_change="rerun") as section:
                    if not section.open:
                        continue
                    for u, uname, refs, r3u in matched_units:
                        uid = str(u["unit_id"])
                        rel = str(r3u.get("reliability_class", "N/A"))
                        rel_cls = REL_CLASS_BADGE.get(rel, "")
                        ci_txt = str(r3u.get("boot_80_ci", "-"))
                        _rel_lbl = {"INFORMATIVE-ROBUST": "Stronger historical evidence", "PRIOR-DRIVEN": "Limited historical evidence", "FRAGILE": "Uncertain estimate"}.get(rel, rel)
                        pool = bank_df[bank_df.unit_id.eq(uid)]
                        seen = set(attempts_df.question_id)
                        pool = pool.sort_values("question_id",key=lambda ids: ids.isin(seen),kind="stable")
                        left,right = st.columns([3,1])
                        left.write(f"**{uname}**")
                        left.caption(f"~{u['expected_q_reconciled']:.1f} questions · {_rel_lbl} · 80% range {ci_txt}")
                        left.write(refs)
                        right.caption(f"{pool.question_id.isin(seen).sum()} / {len(pool)} seen")
                        if right.button("Practise",key=f"syllabus_{uid}",disabled=pool.empty or practice_page is None):
                            st.session_state["wp42_drill_ids"] = pool.question_id.head(10).tolist()
                            st.session_state["wp42_drill_label"] = uname
                            st.switch_page(practice_page)
                        st.divider()

    if t_bs.open:
        with t_bs:
            bs_p = root_dir / "data" / "processed" / "booklet_blind_spots.csv"
            if bs_p.exists():
                bs_df = pd.read_csv(bs_p)
                q_bs = st.text_input("Filter Blind Spots", key="bs_search")
                if q_bs.strip():
                    bs_df = bs_df[bs_df.astype(str).apply(lambda r: q_bs.strip().lower() in " ".join(r).lower(), axis=1)]
                st.caption(f"Showing {min(len(bs_df), 100)} of {len(bs_df)} blind spots — filter above to narrow down.")
                st.dataframe(bs_df.head(100), width="stretch", hide_index=True)
            else:
                st.info("`booklet_blind_spots.csv` not found.")

    if t_dw.open:
        with t_dw:
            dw_p = root_dir / "outputs" / "72nd_distractor_watchlist.csv"
            if dw_p.exists():
                dw_df = pd.read_csv(dw_p)
                q_dw = st.text_input("Filter Common confusing options", key="dw_search")
                if q_dw.strip():
                    dw_df = dw_df[dw_df.astype(str).apply(lambda r: q_dw.strip().lower() in " ".join(r).lower(), axis=1)]
                st.caption(f"Showing {min(len(dw_df), 150)} of {len(dw_df)} watchlist questions — filter above to narrow down.")
                st.dataframe(dw_df.head(150), width="stretch", hide_index=True)
            else:
                st.info("`72nd_distractor_watchlist.csv` not found.")
