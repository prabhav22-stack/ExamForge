"""
core/historical_data/corpus.py
BPSC Prelims Historical Corpus Loader, Schema Validator & Raw Audit Gate.
Never fabricates missing questions. Enforces 150 slots/paper, ISO dates,
unique (exam_cycle, q_num), and >=99% active question_text completeness.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd


ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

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
    def validate_raw_dataframe(df: pd.DataFrame) -> Dict[str, Any]:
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

        paper_reports: Dict[str, Any] = {}
        failed_papers: List[str] = []
        for cycle, grp in df.groupby("exam_cycle", sort=False):
            q_nums = sorted(int(x) for x in grp["q_num"].tolist())
            seq_ok = q_nums == list(range(1, 151))
            active_grp = grp[~grp["is_deleted"].astype(bool)]
            non_empty = int((active_grp["question_text"].fillna("").astype(str).str.strip().str.len() >= 8).sum())
            active_count = len(active_grp)
            empty_unrec = int((grp["parse_status"].astype(str) == "EMPTY_UNRECOVERABLE").sum()) if "parse_status" in grp.columns else 0
            comp = non_empty / max(1, active_count)
            passed = seq_ok and (comp >= 0.99)
            if not passed:
                failed_papers.append(str(cycle))
            paper_reports[str(cycle)] = {
                "total_slots": len(grp),
                "sequential_1_to_150": seq_ok,
                "active_slots": active_count,
                "deleted_slots": int(len(grp) - active_count),
                "empty_unrecoverable_slots": empty_unrec,
                "non_empty_active": non_empty,
                "completeness": round(comp, 4),
                "passed_gate": passed,
            }

        return {
            "status": "PASS" if not failed_papers else "FAIL",
            "total_papers": len(paper_reports),
            "failed_papers": failed_papers,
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
