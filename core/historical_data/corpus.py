"""
core/historical_data/corpus.py
BPSC Prelims Historical Corpus Loader, Schema Validator & Raw Audit Gate.
Never fabricates missing questions. Enforces 150 slots/paper, ISO dates,
unique (exam_cycle, q_num), and >=99% active question_text completeness.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd


ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
OPTION_BLEED_RE = re.compile(r"(?:^|\n)\s*(?:Q\.?\s*)?\d{1,3}[\.\)]\s+[A-Z]")

REQUIRED_RAW_COLUMNS = [
    "exam_cycle",
    "exam_date",
    "q_num",
    "question_text",
    "option_a",
    "option_b",
    "option_c",
    "option_d",
    "option_e",
    "correct_answer",
    "is_deleted",
    "parse_status",
    "source_mode",
]


class CorpusValidationError(Exception):
    """Raised when raw or classified corpus violates cleanroom audit gates."""


class BPSCCorpus:
    def __init__(self, path: Optional[Path] = None):
        if path is None:
            root = Path(__file__).resolve().parent.parent.parent
            parquet_p = root / "data" / "processed" / "bpsc_raw_corpus.parquet"
            csv_p = root / "data" / "processed" / "bpsc_classified_corpus.csv"
            self.path = csv_p if csv_p.exists() else parquet_p
        else:
            self.path = Path(path)

        self.df: pd.DataFrame = self._load(self.path)

    @staticmethod
    def _load(path: Path) -> pd.DataFrame:
        if not path.exists():
            raise FileNotFoundError(f"Corpus file not found: {path}")
        if path.suffix.lower() == ".parquet":
            df = pd.read_parquet(path)
        else:
            df = pd.read_csv(path)
        return df

    @staticmethod
    def validate_raw_dataframe(
        df: pd.DataFrame,
        cycle_rules: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        missing_cols = [c for c in REQUIRED_RAW_COLUMNS if c not in df.columns]
        if missing_cols:
            raise CorpusValidationError(f"Missing required raw corpus columns: {missing_cols}")

        if df.empty:
            raise CorpusValidationError("Raw corpus dataframe is empty")

        if df.duplicated(subset=["exam_cycle", "q_num"]).any():
            dups = df[df.duplicated(subset=["exam_cycle", "q_num"])][["exam_cycle", "q_num"]].to_dict("records")
            raise CorpusValidationError(f"Duplicate (exam_cycle, q_num) keys detected: {dups[:10]}")

        bad_dates = [d for d in df["exam_date"].astype(str).unique() if not ISO_DATE_RE.match(d)]
        if bad_dates:
            raise CorpusValidationError(f"Invalid ISO exam_date values: {bad_dates}")

        # Default expected option counts by cycle if cycle_rules not passed
        default_opts = {"66th": 5, "67th_cancelled": 5, "67th_reexam": 5, "68th": 5, "69th": 4, "70th": 4, "70th_reexam": 4, "71st": 4}
        cycles_meta = (cycle_rules or {}).get("cycles", cycle_rules or {})

        stem_seen_global: Dict[str, List[str]] = {}
        paper_reports: Dict[str, Any] = {}
        failed_papers: List[str] = []
        for cycle, grp in df.groupby("exam_cycle", sort=False):
            cyc_s = str(cycle)
            q_nums = sorted(int(x) for x in grp["q_num"].tolist())
            seq_ok = q_nums == list(range(1, 151))
            active_grp = grp[~grp["is_deleted"].astype(bool)]
            del_grp = grp[grp["is_deleted"].astype(bool)]
            non_empty = int((active_grp["question_text"].fillna("").astype(str).str.strip().str.len() >= 8).sum())
            active_count = len(active_grp)

            if "parse_status" in grp.columns:
                official_del = int((del_grp["parse_status"].astype(str) == "OFFICIAL_DELETED").sum())
                quarantined = int((del_grp["parse_status"].astype(str) != "OFFICIAL_DELETED").sum())
                empty_unrec = int((grp["parse_status"].astype(str) == "EMPTY_UNRECOVERABLE").sum())
            else:
                official_del = int(len(del_grp))
                quarantined = 0
                empty_unrec = 0

            slot_sum_eq_150 = (active_count + official_del + quarantined) == 150

            exp_opts = int(cycles_meta.get(cyc_s, {}).get("num_options", default_opts.get(cyc_s, 4)))
            opt_cols = ["option_a", "option_b", "option_c", "option_d"] + (["option_e"] if exp_opts == 5 else [])
            opt_violations = 0
            opt_bleed = 0
            within_hashes: set[str] = set()
            within_dups = 0

            for _, r in active_grp.iterrows():
                filled_opts = sum(1 for oc in opt_cols if str(r.get(oc) or "").strip() != "")
                if filled_opts < exp_opts:
                    opt_violations += 1
                for oc in ["option_a", "option_b", "option_c", "option_d", "option_e"]:
                    ov = str(r.get(oc) or "")
                    if ov and OPTION_BLEED_RE.search(ov):
                        opt_bleed += 1
                        break
                stem_norm = re.sub(r"\s+", " ", str(r.get("question_text") or "").lower()).strip()
                sh = hashlib.sha256(stem_norm.encode("utf-8")).hexdigest()[:16]
                if sh in within_hashes:
                    within_dups += 1
                within_hashes.add(sh)
                stem_seen_global.setdefault(sh, []).append(f"{cyc_s}_Q{int(r['q_num']):03d}")

            comp = non_empty / max(1, active_count)
            passed = seq_ok and slot_sum_eq_150 and (comp >= 0.99)
            if not passed:
                failed_papers.append(cyc_s)
            paper_reports[cyc_s] = {
                "total_slots": len(grp),
                "sequential_1_to_150": seq_ok,
                "slot_sum_eq_150": slot_sum_eq_150,
                "active_slots": active_count,
                "deleted_slots": int(len(grp) - active_count),
                "official_deleted_slots": official_del,
                "quarantined_slots": quarantined,
                "empty_unrecoverable_slots": empty_unrec,
                "expected_options": exp_opts,
                "option_count_violations": opt_violations,
                "option_bleed_count": opt_bleed,
                "within_paper_stem_duplicates": within_dups,
                "non_empty_active": non_empty,
                "completeness": round(comp, 4),
                "passed_gate": passed,
            }

        cross_paper_dups = [
            {"stem_sha": sh, "occurrences": occ}
            for sh, occ in stem_seen_global.items()
            if len({o.split("_Q")[0] for o in occ}) > 1
        ]

        return {
            "status": "PASS" if not failed_papers else "FAIL",
            "total_papers": len(paper_reports),
            "failed_papers": failed_papers,
            "cross_paper_stem_duplicates_count": len(cross_paper_dups),
            "cross_paper_stem_duplicates": cross_paper_dups[:25],
            "papers": paper_reports,
        }

    def get_active_questions(self) -> pd.DataFrame:
        return self.df[~self.df["is_deleted"].astype(bool)].copy()

    def get_ordered_cycles(self) -> List[str]:
        ordered = (
            self.df[["exam_cycle", "exam_date"]]
            .drop_duplicates()
            .sort_values("exam_date")
        )
        return ordered["exam_cycle"].tolist()
