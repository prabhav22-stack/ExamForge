"""
tools/groq_label_auditor.py
WP24.6 + WP24.7: Strictly Offline, Token-Efficient Groq API Label & OCR Auditor
with External Macro-Benchmark Checksum & Surgical Airtight Targeting.

NON-NEGOTIABLE GUARDRAILS:
  - Never imported by core/, scripts/, or app.py (Zero-LLM core preserved).
  - Never silently mutates data/registry/ or verified_labels.csv; writes proposals
    to data/processed/groq_audit_proposals.csv. Promotion requires explicit
    --promote-agreed or --promote-singles <csv_path>.
  - Reads GROQ_API_KEY strictly from environment variables.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.syllabus.registry import CanonicalBPSCRegistry, SyllabusRegistryError
from core.classification.eduteria_verifier import verify_eduteria_chapter_parity


PRIMARY_MODEL = "openai/gpt-oss-120b"
SCREENER_MODEL = "openai/gpt-oss-20b"
FALLBACK_MODEL = "qwen/qwen3.8-27b"

MA_HUNT_RE = re.compile(
    r"\b(?:series|code|coded|clock|calendar|rank|triangle|ratio|average|speed|train|"
    r"profit|interest|age|brother|sister|direction|odd\s+one|missing\s+number|alphabetical)\b",
    re.I,
)
CA_HUNT_RE = re.compile(
    r"\b(?:202[2-5]|survey|budget|report|index|portal|scheme|mission|award|summit|"
    r"plfs|nfhs|isfr|gva|fdi|exports|reserves)\b",
    re.I,
)

# Byte-identical static system prompt (~450 tokens) for prefix-stable prompt caching
STATIC_SYSTEM_PROMPT = (
    "You are a strict BPSC Prelims taxonomy auditor. Classify each MCQ into the best "
    "canonical (unit_id, subtopic_id) from its pruned candidates, or output u='OTHER' only if none fit.\n"
    "ORTHOGONAL RULES:\n"
    "1. MENTAL_ABILITY: Pure quantitative math or logical reasoning ONLY (series, coding, blood relation, "
    "direction, clock/calendar, profit/loss, algebra, geometry). NEVER Geography/Economy/GK.\n"
    "2. CURRENT_AFFAIRS: Time-bound events, budgets, economic surveys, indices, schemes, summits, awards, "
    "appointments near the exam window. NEVER timeless textbook definitions (e.g. 'Revenue deficit implies').\n"
    "3. is_bihar_context (b=1): True if question/options explicitly concern Bihar history, geography, economy, "
    "polity, census, or Bihar CA; orthogonal to primary subject.\n"
    "4. Output ONLY compact JSON matching schema: "
    '{"r":[{"id":str,"u":str,"s":str,"b":0|1,"ca":0|1,"c":float}]} where c in [0,1] is confidence.'
)

RESPONSE_JSON_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "bpsc_audit_batch",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "r": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "u": {"type": "string"},
                            "s": {"type": "string"},
                            "b": {"type": "integer", "enum": [0, 1]},
                            "ca": {"type": "integer", "enum": [0, 1]},
                            "c": {"type": "number"},
                        },
                        "required": ["id", "u", "s", "b", "ca", "c"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["r"],
            "additionalProperties": False,
        },
    },
}

CHAPTER_SYSTEM_PROMPT = (
    STATIC_SYSTEM_PROMPT
    + "\n5. CHAPTER TAG (et): Select the single best EduTeria chapter tag from each item's `et_cands` list "
    "(or output the closest valid chapter tag). Output JSON with extra field `et`."
)

CHAPTER_AUDIT_JSON_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "bpsc_chapter_audit_batch",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "r": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "u": {"type": "string"},
                            "s": {"type": "string"},
                            "b": {"type": "integer", "enum": [0, 1]},
                            "ca": {"type": "integer", "enum": [0, 1]},
                            "c": {"type": "number"},
                            "et": {"type": "string"},
                        },
                        "required": ["id", "u", "s", "b", "ca", "c", "et"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["r"],
            "additionalProperties": False,
        },
    },
}


def _estimate_tokens(text: str) -> int:
    return max(1, int(len(text) / 3.8))


def _parse_reset_seconds(val: Optional[str]) -> float:
    if not val:
        return 10.0
    s = str(val).strip().lower()
    total = 0.0
    for m_m in re.finditer(r"(\d+(?:\.\d+)?)m", s):
        total += float(m_m.group(1)) * 60.0
    for s_m in re.finditer(r"(\d+(?:\.\d+)?)s", s):
        total += float(s_m.group(1))
    if total == 0.0:
        try:
            total = float(s)
        except ValueError:
            total = 10.0
    return min(65.0, max(1.0, total))


def _init_sqlite_cache(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS audit_cache (
            question_id TEXT NOT NULL,
            stem_sha256 TEXT NOT NULL,
            model_id TEXT NOT NULL,
            unit_id TEXT NOT NULL,
            subtopic_id TEXT NOT NULL,
            is_bihar INTEGER NOT NULL,
            is_ca INTEGER NOT NULL,
            confidence REAL NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (question_id, stem_sha256, model_id)
        )
        """
    )
    conn.commit()
    return conn


def run_macro_check(registry: CanonicalBPSCRegistry, verbose: bool = True) -> pd.DataFrame:
    """
    WP24.7: Deterministic WP21-bridged macro reconciliation against external
    EduTeria p. II & Online Consensus benchmarks (no API call required).
    """
    proc_dir = REPO_ROOT / "data" / "processed"
    cls_df = pd.read_csv(proc_dir / "bpsc_classified_corpus.csv")
    active = cls_df[~cls_df["is_deleted"].astype(bool)].copy()

    bm = registry.external_macro_benchmarks or {}
    edu_bench = bm.get("eduteria_p_ii", {}) or {}
    online_bench = bm.get("online_consensus", {}) or {}
    del_slots = bm.get("deleted_slots_by_cycle", {}) or {}
    subject_ids = [s["subject_id"] for s in registry.get_subjects(include_ca=True)]
    static_roll_sids = {"HISTORY", "GEOGRAPHY", "POLITY", "ECONOMY"}

    rows: List[Dict[str, Any]] = []
    for cyc, grp in active.groupby("exam_cycle", sort=False):
        cyc_s = str(cyc)
        if cyc_s not in edu_bench and cyc_s not in online_bench:
            continue
        orth_counts = grp["subject_id"].value_counts().to_dict()
        bhr_roll = grp[(grp["is_bihar_context"].astype(bool)) & (grp["subject_id"].isin(static_roll_sids))]
        bridged = {k: int(orth_counts.get(k, 0)) for k in subject_ids}
        rolled_total = 0
        for sid_r in static_roll_sids:
            c_r = int((bhr_roll["subject_id"] == sid_r).sum())
            bridged[sid_r] = bridged.get(sid_r, 0) - c_r
            rolled_total += c_r
        bridged["BIHAR_SPECIAL"] = bridged.get("BIHAR_SPECIAL", 0) + rolled_total

        edu_c = edu_bench.get(cyc_s, {}) or {}
        onl_c = (online_bench.get(cyc_s, {}) or {}).get("counts", {}) or {}
        d_slots = int(del_slots.get(cyc_s, 0))

        for sid in subject_ids:
            eo = int(orth_counts.get(sid, 0))
            eb = int(bridged.get(sid, 0))
            ed_val = edu_c.get(sid)
            on_val = onl_c.get(sid)
            delta = (eb - int(ed_val)) if ed_val is not None else None
            flag = False
            if sid == "MENTAL_ABILITY" and ed_val is not None and (int(ed_val) - eb) >= 1:
                flag = True
            elif delta is not None and abs(delta) >= 3:
                flag = True
            rows.append({
                "exam_cycle": cyc_s,
                "subject_id": sid,
                "engine_orthogonal": eo,
                "engine_bridged": eb,
                "eduteria_count": int(ed_val) if ed_val is not None else "",
                "online_consensus_count": int(on_val) if on_val is not None else "",
                "delta_bridged_vs_eduteria": delta if delta is not None else "",
                "deleted_slots_in_cycle": d_slots,
                "flag_discrepancy": flag,
            })

    out_df = pd.DataFrame(rows)
    out_csv = proc_dir / "macro_benchmark_reconciliation.csv"
    out_df.to_csv(out_csv, index=False)

    if verbose:
        print("=" * 88)
        print("WP24.7 MACRO BENCHMARK RECONCILIATION (WP21 BRIDGED vs EDUTERIA P.II / ONLINE)")
        print("=" * 88)
        flagged = out_df[out_df["flag_discrepancy"].astype(bool)]
        print(f"Total cells: {len(out_df)} | Flagged discrepancies (|delta|>=3 or MA deficit>=1): {len(flagged)}")
        print("-" * 88)
        print(f"{'Cycle':12s} | {'Subject':16s} | {'Orth':>4s} | {'Brdg':>4s} | {'EduT':>4s} | {'Onln':>4s} | {'Delta':>5s} | {'Del':>3s} | Flag")
        print("-" * 88)
        for _, r in flagged.iterrows():
            print(
                f"{str(r['exam_cycle']):12s} | {str(r['subject_id']):16s} | "
                f"{int(r['engine_orthogonal']):4d} | {int(r['engine_bridged']):4d} | "
                f"{str(r['eduteria_count']):>4s} | {str(r['online_consensus_count']):>4s} | "
                f"{str(r['delta_bridged_vs_eduteria']):>5s} | {int(r['deleted_slots_in_cycle']):3d} | YES"
            )
        print(f"\nExported full table to {out_csv}")
    return out_df


def _load_target_items(
    mode: str,
    registry: CanonicalBPSCRegistry,
) -> List[Dict[str, Any]]:
    proc_dir = REPO_ROOT / "data" / "processed"
    out_dir = REPO_ROOT / "outputs"

    cls_df = pd.read_csv(proc_dir / "bpsc_classified_corpus.csv")
    active = cls_df[~cls_df["is_deleted"].astype(bool)].copy()
    active["qid"] = active["exam_cycle"].astype(str) + "_Q" + active["q_num"].astype(int).apply(lambda x: f"{x:03d}")

    ms_path = proc_dir / "multisource_reconciliation_audit.csv"
    ms_map: Dict[str, Dict[str, Any]] = {}
    if ms_path.exists():
        for _, r in pd.read_csv(ms_path).iterrows():
            ms_map[str(r["question_id"])] = r.to_dict()

    pw_path = proc_dir / "booklet_reconciliation_audit.csv"
    pw_map: Dict[str, Dict[str, Any]] = {}
    if pw_path.exists():
        for _, r in pd.read_csv(pw_path).iterrows():
            pw_map[str(r["question_id"])] = r.to_dict()

    rq_path = out_dir / "manual_review_queue.csv"
    rq_qids: set[str] = set()
    if rq_path.exists():
        rq_df = pd.read_csv(rq_path)
        for _, r in rq_df.iterrows():
            rq_qids.add(f"{r['exam_cycle']}_Q{int(r['q_num']):03d}")

    # Macro benchmark deficit cycles for --mode airtight
    ma_deficit_cycles: set[str] = set()
    ca_deficit_cycles: set[str] = set()
    if mode == "airtight":
        macro_df = run_macro_check(registry, verbose=False)
        for _, mr in macro_df.iterrows():
            if not mr["flag_discrepancy"]:
                continue
            if mr["subject_id"] == "MENTAL_ABILITY":
                ma_deficit_cycles.add(str(mr["exam_cycle"]))
            elif mr["subject_id"] == "CURRENT_AFFAIRS" and str(mr["delta_bridged_vs_eduteria"]) not in {"", "None"}:
                if int(mr["delta_bridged_vs_eduteria"]) < -2:
                    ca_deficit_cycles.add(str(mr["exam_cycle"]))

    drift_chapter_pairs: set[Tuple[str, str]] = set()
    if mode == "chapter_audit":
        cp_path = proc_dir / "eduteria_chapter_parity_audit.csv"
        if cp_path.exists():
            cp_df = pd.read_csv(cp_path)
        else:
            verify_eduteria_chapter_parity(cls_df, registry, cp_path)
            cp_df = pd.read_csv(cp_path) if cp_path.exists() else pd.DataFrame()
        if not cp_df.empty:
            for _, cr in cp_df.iterrows():
                if str(cr.get("status", "")) == "DRIFT_GE_2" and int(cr.get("delta", 0)) >= 2:
                    drift_chapter_pairs.add((str(cr["exam_cycle"]), str(cr["eduteria_chapter_tag"])))

    selected_rows: List[Tuple[pd.Series, str]] = []
    for _, row in active.iterrows():
        qid = str(row["qid"])
        cyc = str(row["exam_cycle"])
        subj = str(row["subject_id"])
        ms = ms_map.get(qid, {})
        pw = pw_map.get(qid, {})
        ag3 = str(ms.get("agreement_type", ""))
        ag_pw = str(pw.get("agreement_level", ""))
        is_cl = bool(ms.get("is_confident_label_error", False))
        margin = float(row.get("confidence_margin", 1.0))

        in_rq = (
            qid in rq_qids
            or ag_pw == "CONFLICT"
            or ag3 in {"3-WAY SPLIT", "2-WAY CONFLICT"}
            or is_cl
            or margin < 0.08
        )

        if mode == "all":
            selected_rows.append((row, "ALL"))
        elif mode == "single_source":
            if ag3 == "SINGLE_SOURCE":
                selected_rows.append((row, "SINGLE_SOURCE"))
        elif mode == "chapter_audit":
            et_tag = str(row.get("eduteria_chapter_tag", "") or "")
            if (cyc, et_tag) in drift_chapter_pairs:
                selected_rows.append((row, "CHAPTER_DRIFT_GE_2"))
        elif mode == "airtight":
            hunt_reason = ""
            full_txt = " ".join(str(row.get(c, "") or "") for c in ["question_text", "option_a", "option_b", "option_c", "option_d"])
            if cyc in ma_deficit_cycles and subj != "MENTAL_ABILITY":
                if bool(row.get("is_numeric_option_set", False)) or MA_HUNT_RE.search(full_txt):
                    hunt_reason = "MA_DEFICIT_HUNT"
            if not hunt_reason and cyc in ca_deficit_cycles and subj in {"ECONOMY", "GEOGRAPHY", "POLITY"}:
                if CA_HUNT_RE.search(full_txt):
                    hunt_reason = "CA_DEFICIT_HUNT"
            if in_rq or hunt_reason:
                selected_rows.append((row, hunt_reason or "REVIEW_QUEUE"))
        else:  # review_queue
            if in_rq:
                selected_rows.append((row, "REVIEW_QUEUE"))

    all_units = registry.get_units(include_ca=True)
    items: List[Dict[str, Any]] = []
    for row, reason in selected_rows:
        qid = str(row["qid"])
        stem = re.sub(r"\s+", " ", str(row.get("question_text", ""))).strip()[:240]
        opts = " | ".join(
            f"{lbl}:{re.sub(r'\\s+', ' ', str(row.get(col, '') or '')).strip()[:26]}"
            for lbl, col in [("A", "option_a"), ("B", "option_b"), ("C", "option_c"), ("D", "option_d")]
            if str(row.get(col, "") or "").strip()
        )[:120]

        cand_pairs: List[Tuple[str, str]] = []
        eng_u = str(row.get("unit_id", ""))
        eng_s = str(row.get("subtopic_id", ""))
        if eng_u and eng_s:
            cand_pairs.append((eng_u, eng_s))

        raw_top3 = str(row.get("top3_subtopic_probs", "") or "")
        for part in raw_top3.split(";"):
            stid = part.split(":")[0].strip()
            if stid in registry.subtopics_by_id:
                st_meta = registry.subtopics_by_id[stid]
                pair = (str(st_meta["unit_id"]), stid)
                if pair not in cand_pairs:
                    cand_pairs.append(pair)

        pw = pw_map.get(qid, {})
        ms = ms_map.get(qid, {})
        pw_u = str(pw.get("booklet_unit", "") or "")
        pw_s = str(pw.get("booklet_subtopic", "") or "")
        if pw_u in registry.units_by_id:
            if pw_s in registry.subtopics_by_id and (pw_u, pw_s) not in cand_pairs:
                cand_pairs.append((pw_u, pw_s))
            elif registry.get_subtopics(pw_u):
                pair = (pw_u, registry.get_subtopics(pw_u)[0]["subtopic_id"])
                if pair not in cand_pairs:
                    cand_pairs.append(pair)

        ed_s = str(ms.get("eduteria_subject", "") or "")
        if ed_s in registry.subjects_by_id:
            u_list = registry.get_units_by_subject(ed_s)
            if u_list:
                u0 = u_list[0]["unit_id"]
                st_list = registry.get_subtopics(u0)
                if st_list and (u0, st_list[0]["subtopic_id"]) not in cand_pairs:
                    cand_pairs.append((u0, st_list[0]["subtopic_id"]))

        # Append hunted subject candidates so Groq doesn't trigger "OTHER" fallback
        if reason == "MA_DEFICIT_HUNT":
            for ma_u, ma_s in [
                ("MA_ARITHMETIC_WORD_PROBLEMS", "MA_ARITH_PERCENT_PROFIT"),
                ("MA_REASONING_ALGEBRA_GEOM", "MA_REAS_SERIES_CODING_LOGIC"),
            ]:
                if ma_u in registry.units_by_id and (ma_u, ma_s) not in cand_pairs:
                    cand_pairs.append((ma_u, ma_s))
        elif reason == "CA_DEFICIT_HUNT":
            for ca_u, ca_s in [
                ("CA_BUDGET_SURVEY", "CA_BUD_ECO_SURVEY_MACRO"),
                ("CA_NATIONAL_SCHEMES", "CA_NAT_WELFARE_SCHEMES"),
            ]:
                if ca_u in registry.units_by_id and (ca_u, ca_s) not in cand_pairs:
                    cand_pairs.append((ca_u, ca_s))

        et_cands: List[str] = []
        if mode == "chapter_audit":
            cur_et = str(row.get("eduteria_chapter_tag", "") or "")
            if cur_et:
                et_cands.append(cur_et)
            row_subj = str(row.get("subject_id", ""))
            for tag_name, tag_meta in (registry.eduteria_tag_map.get("chapters", {}) or {}).items():
                if str(tag_meta.get("subject_id", "")) == row_subj and tag_name not in et_cands:
                    et_cands.append(tag_name)
                if len(et_cands) >= 5:
                    break

        stem_sha = hashlib.sha256(stem.encode("utf-8")).hexdigest()[:16]
        items.append({
            "id": qid,
            "exam_cycle": str(row["exam_cycle"]),
            "q_num": int(row["q_num"]),
            "stem": stem,
            "opts": opts,
            "stem_sha256": stem_sha,
            "cands": [{"u": u, "s": s} for u, s in cand_pairs[:6]],
            "et_cands": et_cands,
            "pw_hint": str(pw.get("booklet_subject", "") or ""),
            "eduteria_hint": ed_s,
            "agreement_type_3src": str(ms.get("agreement_type", "")),
            "target_reason": reason,
            "engine_subject": str(row.get("subject_id", "")),
            "engine_unit": eng_u,
            "engine_subtopic": eng_s,
            "all_unit_ids": [u["unit_id"] for u in all_units],
        })
    return items


def _build_batch_prompt(batch: List[Dict[str, Any]], full_unit_fallback: bool = False) -> str:
    payload = []
    for it in batch:
        rec: Dict[str, Any] = {
            "id": it["id"],
            "cyc": it["exam_cycle"],
            "stem": it["stem"],
            "opts": it["opts"],
            "cands": it["all_unit_ids"] if full_unit_fallback else it["cands"],
        }
        if it["pw_hint"]:
            rec["pw"] = it["pw_hint"]
        if it["eduteria_hint"]:
            rec["edu"] = it["eduteria_hint"]
        if it.get("et_cands"):
            rec["et_cands"] = it["et_cands"]
        payload.append(rec)
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False)


def _call_groq_with_pacing(
    client: Any,
    model: str,
    user_prompt: str,
    max_completion_tokens: int = 2000,
    usage_acc: Optional[Dict[str, int]] = None,
    system_prompt: str = STATIC_SYSTEM_PROMPT,
    response_schema: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    raw_resp = client.with_raw_response.chat.completions.create(
        model=model,
        temperature=0.0,
        max_completion_tokens=max_completion_tokens,
        response_format=response_schema or RESPONSE_JSON_SCHEMA,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    headers = {k.lower(): v for k, v in raw_resp.headers.items()}
    rem_tok = headers.get("x-ratelimit-remaining-tokens")
    rem_req = headers.get("x-ratelimit-remaining-requests")
    reset_tok = headers.get("x-ratelimit-reset-tokens")
    retry_after = headers.get("retry-after")

    if retry_after:
        time.sleep(min(65.0, float(retry_after) + 0.5))
    elif rem_tok is not None and int(float(rem_tok)) < 2500:
        time.sleep(_parse_reset_seconds(reset_tok))
    elif rem_req is not None and int(float(rem_req)) <= 1:
        time.sleep(6.5)

    parsed_obj = raw_resp.parse()
    if usage_acc is not None and getattr(parsed_obj, "usage", None) is not None:
        usage_acc["prompt_tokens"] += int(getattr(parsed_obj.usage, "prompt_tokens", 0) or 0)
        usage_acc["completion_tokens"] += int(getattr(parsed_obj.usage, "completion_tokens", 0) or 0)
        usage_acc["total_tokens"] += int(getattr(parsed_obj.usage, "total_tokens", 0) or 0)
    content = parsed_obj.choices[0].message.content
    return json.loads(content)


def _merge_into_verified_labels(new_rows: List[Dict[str, Any]], verified_csv: Path) -> int:
    if not new_rows:
        print("Zero rows met promotion criteria.")
        return 0
    new_df = pd.DataFrame(new_rows)
    if verified_csv.exists():
        old_df = pd.read_csv(verified_csv, dtype=str).fillna("")
        merged = pd.concat([old_df, new_df.astype(str)], ignore_index=True)
        merged = merged.drop_duplicates(subset=["exam_cycle", "q_num"], keep="last")
    else:
        merged = new_df
    merged["_q_int"] = merged["q_num"].astype(int)
    merged = merged.sort_values(["exam_cycle", "_q_int"]).drop(columns=["_q_int"])
    verified_csv.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(verified_csv, index=False)
    print(f"Promoted {len(new_rows)} rows into {verified_csv} (total verified rows: {len(merged)}).")
    return 0


def _promote_agreed_proposals(
    proposals_csv: Path,
    verified_csv: Path,
    registry: CanonicalBPSCRegistry,
    min_conf: float = 0.90,
) -> int:
    if not proposals_csv.exists():
        print(f"ERROR: Proposals file not found: {proposals_csv}")
        return 1

    prop_df = pd.read_csv(proposals_csv)
    if prop_df.empty:
        print("No proposals to promote.")
        return 0

    agreed_rows = []
    for _, r in prop_df.iterrows():
        conf = float(r.get("groq_confidence", 0.0))
        if conf < min_conf:
            continue
        g_subj = str(r.get("groq_subject_id", "")).strip()
        g_unit = str(r.get("groq_unit_id", "")).strip()
        g_sub = str(r.get("groq_subtopic_id", "")).strip()
        pw_s = str(r.get("pw_hint", "") or "").strip()
        ed_s = str(r.get("eduteria_hint", "") or "").strip()
        if g_subj and (g_subj == pw_s or g_subj == ed_s):
            try:
                registry.validate_classification_ids(g_subj, g_unit, g_sub or None)
                agreed_rows.append({
                    "exam_cycle": str(r["exam_cycle"]),
                    "q_num": int(r["q_num"]),
                    "verified_subject_id": g_subj,
                    "verified_unit_id": g_unit,
                    "verified_subtopic_id": g_sub,
                    "provenance": f"groq_agreed_{r.get('model_id', '')}_conf_{conf:.2f}",
                })
            except SyllabusRegistryError:
                continue

    return _merge_into_verified_labels(agreed_rows, verified_csv)


def _export_singles_for_signoff(proposals_csv: Path, out_singles_csv: Path, min_conf: float = 0.92) -> int:
    if not proposals_csv.exists():
        print(f"ERROR: Proposals file not found: {proposals_csv}")
        return 1
    prop_df = pd.read_csv(proposals_csv)
    cls_df = pd.read_csv(REPO_ROOT / "data" / "processed" / "bpsc_classified_corpus.csv")
    stem_map = {
        f"{r['exam_cycle']}_Q{int(r['q_num']):03d}": str(r["question_text"])[:140]
        for _, r in cls_df.iterrows()
    }

    rows = []
    for _, r in prop_df.iterrows():
        conf = float(r.get("groq_confidence", 0.0))
        pw_s = str(r.get("pw_hint", "") or "").strip()
        ed_s = str(r.get("eduteria_hint", "") or "").strip()
        is_single = (not pw_s) and (not ed_s)
        if conf >= min_conf and is_single and str(r.get("groq_unit_id")) != str(r.get("engine_unit")):
            qid = str(r["question_id"])
            rows.append({
                "question_id": qid,
                "exam_cycle": str(r["exam_cycle"]),
                "q_num": int(r["q_num"]),
                "stem_short": stem_map.get(qid, ""),
                "engine_unit": str(r["engine_unit"]),
                "groq_subject_id": str(r["groq_subject_id"]),
                "groq_unit": str(r["groq_unit_id"]),
                "groq_subtopic_id": str(r["groq_subtopic_id"]),
                "groq_conf": conf,
                "macro_discrepancy_reason": str(r.get("target_reason", "SINGLE_SOURCE")),
            })
    out_singles_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_singles_csv, index=False)
    print(f"Exported {len(rows)} high-confidence single-source disagreements to {out_singles_csv}")
    return 0


def _promote_singles_csv(singles_csv: Path, verified_csv: Path, registry: CanonicalBPSCRegistry) -> int:
    if not singles_csv.exists():
        print(f"ERROR: Singles signoff CSV not found: {singles_csv}")
        return 1
    df = pd.read_csv(singles_csv)
    rows = []
    for _, r in df.iterrows():
        g_subj = str(r.get("groq_subject_id", "")).strip()
        g_unit = str(r.get("groq_unit") or r.get("groq_unit_id") or "").strip()
        g_sub = str(r.get("groq_subtopic_id", "")).strip()
        try:
            registry.validate_classification_ids(g_subj, g_unit, g_sub or None)
            rows.append({
                "exam_cycle": str(r["exam_cycle"]),
                "q_num": int(r["q_num"]),
                "verified_subject_id": g_subj,
                "verified_unit_id": g_unit,
                "verified_subtopic_id": g_sub,
                "provenance": f"groq_single_signed_off_conf_{float(r.get('groq_conf', 0.0)):.2f}",
            })
        except SyllabusRegistryError:
            continue
    return _merge_into_verified_labels(rows, verified_csv)


def _valid_eduteria_tags(registry: CanonicalBPSCRegistry) -> set[str]:
    tags = set((registry.eduteria_tag_map.get("chapters", {}) or {}).keys())
    tags.add("Mathematics and Reasoning")
    slices = registry.eduteria_tag_map.get("bihar_special_slices", []) or []
    if isinstance(slices, dict):
        for s in slices.keys():
            tags.add(str(s))
    else:
        for s in slices:
            if isinstance(s, dict):
                tags.add(str(s.get("tag") or s.get("name") or ""))
            else:
                tags.add(str(s))
    tags.discard("")
    return tags


def _run_chapter_check(registry: CanonicalBPSCRegistry) -> int:
    proc_dir = REPO_ROOT / "data" / "processed"
    cls_df = pd.read_csv(proc_dir / "bpsc_classified_corpus.csv")
    out_csv = proc_dir / "eduteria_chapter_parity_audit.csv"
    summary = verify_eduteria_chapter_parity(cls_df, registry, out_csv)
    print("=" * 72)
    print("WP24.8 EDUTERIA CHAPTER-LEVEL PARITY CHECKSUM")
    print("=" * 72)
    print(
        f"Total Cells : {summary['total_cells']} | "
        f"EXACT={summary['exact_count']} ({summary['exact_rate']:.1%}) | "
        f"WITHIN_1={summary['within_1_count']} ({summary['within_1_rate']:.1%}) | "
        f"DRIFT_GE_2={summary['drift_ge_2_count']} | MAE={summary['mae']:.3f}"
    )
    print(f"L1 Drift by Cycle: {summary['l1_drift_by_cycle']}")
    print("\nTop 15 DRIFT_GE_2 Discrepancies:")
    for row in summary.get("top_15_drift_ge_2", []):
        print(
            f"  {row.get('exam_cycle')} | {row.get('eduteria_section')} :: {row.get('eduteria_chapter_tag')} "
            f"| eng={row.get('engine_count')} vs edu={row.get('eduteria_count')} (delta={row.get('delta'):+d})"
        )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="ExamForge WP24.6/WP24.7/WP24.8 Offline Groq Label Auditor.")
    ap.add_argument("--mode", choices=["review_queue", "airtight", "chapter_audit", "single_source", "all"], default="review_queue")
    ap.add_argument("--model", default=None, help=f"Override model (default: {PRIMARY_MODEL} or {SCREENER_MODEL} for single_source)")
    ap.add_argument("--batch-size", type=int, default=None, help="Batch size (default: 10 for review_queue/airtight/chapter_audit, 15 for bulk)")
    ap.add_argument("--dry-run", action="store_true", help="Compute exact batch/token budget without making API calls.")
    ap.add_argument("--macro-check", action="store_true", help="Run WP21-bridged macro benchmark reconciliation (no API calls).")
    ap.add_argument("--chapter-check", action="store_true", help="Run WP24.8 chapter-level parity check (no API calls).")
    ap.add_argument("--promote-agreed", action="store_true", help="Promote conf>=0.90 agreed Groq proposals into verified_labels.csv.")
    ap.add_argument("--export-singles", action="store_true", help="Export conf>=0.92 single-source disagreements for human signoff.")
    ap.add_argument("--promote-singles", default=None, help="Promote signed-off singles CSV into verified_labels.csv.")
    args = ap.parse_args()

    registry = CanonicalBPSCRegistry(registry_dir=str(REPO_ROOT / "data" / "registry"))
    proposals_csv = REPO_ROOT / "data" / "processed" / "groq_audit_proposals.csv"
    singles_csv = REPO_ROOT / "data" / "processed" / "groq_singles_for_signoff.csv"
    verified_csv = REPO_ROOT / "data" / "overrides" / "verified_labels.csv"

    if args.macro_check:
        run_macro_check(registry, verbose=True)
        return 0
    if args.chapter_check:
        return _run_chapter_check(registry)
    if args.promote_agreed:
        return _promote_agreed_proposals(proposals_csv, verified_csv, registry)
    if args.export_singles:
        return _export_singles_for_signoff(proposals_csv, singles_csv)
    if args.promote_singles:
        return _promote_singles_csv(Path(args.promote_singles), verified_csv, registry)

    model_id = args.model or (SCREENER_MODEL if args.mode == "single_source" else PRIMARY_MODEL)
    batch_size = args.batch_size or (15 if args.mode in {"single_source", "all"} else 10)

    items = _load_target_items(args.mode, registry)
    cache_db = REPO_ROOT / "data" / "processed" / "groq_audit_cache.sqlite"
    conn = _init_sqlite_cache(cache_db)

    cached_results: Dict[str, Dict[str, Any]] = {}
    pending: List[Dict[str, Any]] = []
    for it in items:
        cur = conn.execute(
            "SELECT unit_id, subtopic_id, is_bihar, is_ca, confidence FROM audit_cache WHERE question_id=? AND stem_sha256=? AND model_id=?",
            (it["id"], it["stem_sha256"], model_id),
        ).fetchone()
        if cur:
            cached_results[it["id"]] = {
                "u": cur[0], "s": cur[1], "b": cur[2], "ca": cur[3], "c": cur[4]
            }
        else:
            pending.append(it)

    batches = [pending[i : i + batch_size] for i in range(0, len(pending), batch_size)]
    sys_prompt = CHAPTER_SYSTEM_PROMPT if args.mode == "chapter_audit" else STATIC_SYSTEM_PROMPT
    resp_schema = CHAPTER_AUDIT_JSON_SCHEMA if args.mode == "chapter_audit" else RESPONSE_JSON_SCHEMA
    valid_et = _valid_eduteria_tags(registry)

    sys_tok = _estimate_tokens(sys_prompt)
    est_in_tok = sum(sys_tok + _estimate_tokens(_build_batch_prompt(b)) for b in batches)
    est_out_tok = len(pending) * 32
    est_tot_tok = est_in_tok + est_out_tok
    est_minutes = round(max(len(batches) / 10.0, est_tot_tok / 8000.0), 1)

    reason_counts = pd.Series([it["target_reason"] for it in items]).value_counts().to_dict() if items else {}
    print("=" * 72)
    print(f"EXAMFORGE WP24.7 GROQ AUDITOR ({'DRY-RUN' if args.dry_run else 'LIVE'})")
    print("=" * 72)
    print(f"Mode           : {args.mode}")
    print(f"Model          : {model_id} (fallback: {FALLBACK_MODEL})")
    print(f"Target Items   : {len(items)} (cached={len(cached_results)}, pending={len(pending)}) | Breakdown={reason_counts}")
    print(f"Batches        : {len(batches)} (batch_size={batch_size})")
    print(f"Est. Tokens    : input={est_in_tok:,} | output={est_out_tok:,} | total={est_tot_tok:,}")
    print(f"Est. Runtime   : ~{est_minutes} min (8,000 TPM / 10 RPM free-tier pacing)")
    if batches:
        print(f"Sample Payload : {_build_batch_prompt(batches[0][:1])[:220]}...")

    if args.dry_run:
        conn.close()
        return 0

    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        conn.close()
        print("ERROR: GROQ_API_KEY environment variable is not set.")
        print("Set it in your shell (e.g. `$env:GROQ_API_KEY='gsk_...'` in PowerShell) and re-run.")
        return 1

    from groq import Groq

    client = Groq(api_key=api_key)
    usage_acc = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    initial_cache_hits = len(cached_results)
    for b_idx, batch in enumerate(batches, 1):
        prompt = _build_batch_prompt(batch)
        active_model = model_id
        try:
            resp = _call_groq_with_pacing(
                client, model_id, prompt,
                max_completion_tokens=min(2500, 220 * len(batch)),
                usage_acc=usage_acc,
                system_prompt=sys_prompt,
                response_schema=resp_schema,
            )
        except Exception as exc:
            print(f"[Batch {b_idx}/{len(batches)}] Primary model failed ({exc}); retrying fallback {FALLBACK_MODEL} ...")
            active_model = FALLBACK_MODEL
            resp = _call_groq_with_pacing(
                client, FALLBACK_MODEL, prompt,
                max_completion_tokens=min(2500, 220 * len(batch)),
                usage_acc=usage_acc,
                system_prompt=sys_prompt,
                response_schema=resp_schema,
            )

        by_id = {str(r["id"]): r for r in resp.get("r", [])}
        for it in batch:
            rec = by_id.get(it["id"])
            if not rec:
                continue
            u_id, s_id = str(rec["u"]), str(rec["s"])
            if u_id == "OTHER":
                fb_prompt = _build_batch_prompt([it], full_unit_fallback=True)
                try:
                    f_resp = _call_groq_with_pacing(
                        client, active_model, fb_prompt,
                        max_completion_tokens=800,
                        usage_acc=usage_acc,
                        system_prompt=sys_prompt,
                        response_schema=resp_schema,
                    )
                except Exception:
                    f_resp = _call_groq_with_pacing(
                        client, FALLBACK_MODEL, fb_prompt,
                        max_completion_tokens=800,
                        usage_acc=usage_acc,
                        system_prompt=sys_prompt,
                        response_schema=resp_schema,
                    )
                if f_resp.get("r"):
                    rec = f_resp["r"][0]
                    u_id, s_id = str(rec["u"]), str(rec["s"])
            if u_id in registry.units_by_id:
                if s_id not in registry.subtopics_by_id or registry.subtopics_by_id[s_id]["unit_id"] != u_id:
                    sts = registry.get_subtopics(u_id)
                    s_id = sts[0]["subtopic_id"] if sts else ""
                et_val = str(rec.get("et", "") or "").strip()
                if et_val and et_val not in valid_et:
                    et_val = ""
                cached_results[it["id"]] = {
                    "u": u_id, "s": s_id, "b": int(rec["b"]), "ca": int(rec["ca"]), "c": float(rec["c"]), "et": et_val
                }
                conn.execute(
                    "INSERT OR REPLACE INTO audit_cache (question_id, stem_sha256, model_id, unit_id, subtopic_id, is_bihar, is_ca, confidence) VALUES (?,?,?,?,?,?,?,?)",
                    (it["id"], it["stem_sha256"], model_id, u_id, s_id, int(rec["b"]), int(rec["ca"]), float(rec["c"])),
                )
        conn.commit()
        print(f"  Batch {b_idx}/{len(batches)} checkpointed ({len(cached_results)}/{len(items)} done).", flush=True)

    conn.close()
    print(f"Audit Usage: cache_hits={initial_cache_hits}, prompt_tokens={usage_acc['prompt_tokens']:,}, completion_tokens={usage_acc['completion_tokens']:,}, total_tokens={usage_acc['total_tokens']:,}")

    prop_rows = []
    for it in items:
        res = cached_results.get(it["id"])
        if not res:
            continue
        u_id = res["u"]
        subj_id = registry.units_by_id[u_id]["subject_id"] if u_id in registry.units_by_id else ""
        prop_rows.append({
            "question_id": it["id"],
            "exam_cycle": it["exam_cycle"],
            "q_num": it["q_num"],
            "target_reason": it["target_reason"],
            "engine_subject": it["engine_subject"],
            "engine_unit": it["engine_unit"],
            "engine_subtopic": it["engine_subtopic"],
            "pw_hint": it["pw_hint"],
            "eduteria_hint": it["eduteria_hint"],
            "groq_subject_id": subj_id,
            "groq_unit_id": u_id,
            "groq_subtopic_id": res["s"],
            "groq_is_bihar": bool(res["b"]),
            "groq_is_ca": bool(res["ca"]),
            "groq_confidence": round(float(res["c"]), 4),
            "groq_eduteria_tag": res.get("et", ""),
            "model_id": model_id,
        })

    proposals_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(prop_rows).to_csv(proposals_csv, index=False)
    print(f"Saved {len(prop_rows)} proposals to {proposals_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
