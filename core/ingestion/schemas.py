"""
core/ingestion/schemas.py
WP23.5: Strict Zero-Dependency DataFrame Contracts with Lazy Error Collection.
Validates bpsc_raw_corpus.parquet, booklet_index.parquet, and booklet_pyq_anchors.parquet
before any Parquet artifact is written or consumed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set

import pandas as pd


class ContractValidationError(Exception):
    """Raised when a DataFrame violates its strict Stage 1 data contract."""

    def __init__(self, contract_name: str, errors: List[str]):
        self.contract_name = contract_name
        self.errors = errors
        msg = f"[{contract_name}] Data contract failed with {len(errors)} error(s): " + " | ".join(errors[:8])
        super().__init__(msg)


@dataclass(frozen=True)
class ColumnSpec:
    name: str
    kind: str  # "str", "int", "float", "bool", "any"
    nullable: bool = False


@dataclass
class DataFrameContract:
    """Deterministic lazy-validating DataFrame contract (pandera-compatible semantics)."""

    name: str
    columns: List[ColumnSpec]
    primary_key: Optional[Sequence[str]] = None
    strict: bool = True
    checks: List[Tuple[str, Callable[[pd.DataFrame], Optional[str]]]] = field(default_factory=list)

    def validate(self, df: pd.DataFrame, lazy: bool = True) -> Dict[str, Any]:
        errors: List[str] = []

        if df is None or not isinstance(df, pd.DataFrame):
            raise ContractValidationError(self.name, ["Input is not a pandas DataFrame"])

        if df.empty:
            errors.append("DataFrame is empty")

        expected_names = [c.name for c in self.columns]
        actual_names = list(df.columns)
        missing = [c for c in expected_names if c not in actual_names]
        if missing:
            errors.append(f"Missing required columns: {missing}")

        if self.strict:
            extra = [c for c in actual_names if c not in expected_names]
            if extra:
                errors.append(f"Unexpected extra columns (strict=True): {extra}")

        for spec in self.columns:
            if spec.name not in df.columns:
                continue
            s = df[spec.name]
            if not spec.nullable and s.isna().any():
                n_na = int(s.isna().sum())
                errors.append(f"Column '{spec.name}' has {n_na} null value(s) (nullable=False)")

            if spec.kind == "int":
                if not pd.api.types.is_integer_dtype(s.dropna()):
                    try:
                        pd.to_numeric(s.dropna(), downcast="integer", errors="raise")
                    except Exception:
                        errors.append(f"Column '{spec.name}' is not integer-compatible")
            elif spec.kind == "float":
                if not pd.api.types.is_numeric_dtype(s.dropna()):
                    errors.append(f"Column '{spec.name}' is not numeric")
            elif spec.kind == "bool":
                if not pd.api.types.is_bool_dtype(s.dropna()):
                    errors.append(f"Column '{spec.name}' is not boolean")

        if self.primary_key and all(k in df.columns for k in self.primary_key):
            dups = df.duplicated(subset=list(self.primary_key))
            if dups.any():
                errors.append(f"Duplicate primary key {list(self.primary_key)}: {int(dups.sum())} row(s)")

        for chk_name, chk_fn in self.checks:
            if not errors or lazy:
                try:
                    err = chk_fn(df)
                    if err:
                        errors.append(f"{chk_name}: {err}")
                except Exception as exc:
                    errors.append(f"{chk_name} raised {exc}")

        if errors:
            raise ContractValidationError(self.name, errors)

        return {
            "contract": self.name,
            "status": "PASS",
            "rows": int(len(df)),
            "columns": len(actual_names),
        }


from typing import Tuple

VALID_EXAM_CYCLES: Set[str] = {
    "64th", "65th", "66th", "67th_cancelled", "67th_reexam", "68th", "69th", "70th", "70th_reexam", "71st"
}


def _check_raw_cycles(df: pd.DataFrame) -> Optional[str]:
    if "exam_cycle" not in df.columns:
        return None
    bad = sorted(set(df["exam_cycle"].astype(str)) - VALID_EXAM_CYCLES)
    return f"Invalid exam_cycle values: {bad}" if bad else None


def _check_raw_qnum_range(df: pd.DataFrame) -> Optional[str]:
    if "q_num" not in df.columns:
        return None
    bad = df[(df["q_num"] < 1) | (df["q_num"] > 150)]
    return f"{len(bad)} row(s) with q_num outside [1, 150]" if len(bad) > 0 else None


def _check_page_spans(df: pd.DataFrame) -> Optional[str]:
    if not {"page_start", "page_end"}.issubset(df.columns):
        return None
    bad = df[(df["page_start"] < 1) | (df["page_end"] < df["page_start"])]
    return f"{len(bad)} row(s) with invalid page_start/page_end" if len(bad) > 0 else None


def _check_anchor_page_num(df: pd.DataFrame) -> Optional[str]:
    if "page_num" not in df.columns:
        return None
    bad = df[df["page_num"] < 1]
    return f"{len(bad)} row(s) with page_num < 1" if len(bad) > 0 else None


RAW_CORPUS_CONTRACT = DataFrameContract(
    name="bpsc_raw_corpus",
    columns=[
        ColumnSpec("exam_cycle", "str", nullable=False),
        ColumnSpec("exam_date", "str", nullable=False),
        ColumnSpec("q_num", "int", nullable=False),
        ColumnSpec("question_text", "str", nullable=False),
        ColumnSpec("option_a", "str", nullable=False),
        ColumnSpec("option_b", "str", nullable=False),
        ColumnSpec("option_c", "str", nullable=False),
        ColumnSpec("option_d", "str", nullable=False),
        ColumnSpec("option_e", "str", nullable=True),
        ColumnSpec("correct_answer", "str", nullable=True),
        ColumnSpec("is_deleted", "bool", nullable=False),
        ColumnSpec("parse_status", "str", nullable=False),
        ColumnSpec("source_mode", "str", nullable=False),
        ColumnSpec("hindi_quality_score", "float", nullable=False),
        ColumnSpec("hindi_text_valid", "bool", nullable=False),
    ],
    primary_key=("exam_cycle", "q_num"),
    strict=True,
    checks=[
        ("valid_exam_cycles", _check_raw_cycles),
        ("q_num_range_1_150", _check_raw_qnum_range),
    ],
)

BOOKLET_INDEX_CONTRACT = DataFrameContract(
    name="booklet_index",
    columns=[
        ColumnSpec("chunk_id", "str", nullable=False),
        ColumnSpec("booklet_id", "str", nullable=False),
        ColumnSpec("pdf_name", "str", nullable=False),
        ColumnSpec("chapter_num", "int", nullable=False),
        ColumnSpec("chapter_title", "str", nullable=False),
        ColumnSpec("section_heading", "str", nullable=False),
        ColumnSpec("page_start", "int", nullable=False),
        ColumnSpec("page_end", "int", nullable=False),
        ColumnSpec("printed_page_start", "int", nullable=False),
        ColumnSpec("printed_page_end", "int", nullable=False),
        ColumnSpec("token_count", "int", nullable=False),
        ColumnSpec("table_count", "int", nullable=False),
        ColumnSpec("clean_text", "str", nullable=False),
    ],
    primary_key=("chunk_id",),
    strict=True,
    checks=[
        ("positive_page_spans", _check_page_spans),
    ],
)

BOOKLET_PYQ_ANCHORS_CONTRACT = DataFrameContract(
    name="booklet_pyq_anchors",
    columns=[
        ColumnSpec("anchor_id", "str", nullable=False),
        ColumnSpec("booklet_id", "str", nullable=False),
        ColumnSpec("chapter_num", "int", nullable=False),
        ColumnSpec("chapter_title", "str", nullable=False),
        ColumnSpec("section_heading", "str", nullable=False),
        ColumnSpec("page_num", "int", nullable=False),
        ColumnSpec("parsed_cycles", "any", nullable=False),
        ColumnSpec("parsed_cycles_str", "str", nullable=False),
        ColumnSpec("anchor_type", "str", nullable=False),
        ColumnSpec("anchor_snippet", "str", nullable=False),
    ],
    primary_key=("anchor_id",),
    strict=True,
    checks=[
        ("positive_page_num", _check_anchor_page_num),
    ],
)

EDUTERIA_PYQ_CONTRACT = DataFrameContract(
    name="eduteria_pyq_reference",
    columns=[
        ColumnSpec("eduteria_id", "str", nullable=False),
        ColumnSpec("eduteria_section", "str", nullable=False),
        ColumnSpec("canonical_subject_hint", "str", nullable=False),
        ColumnSpec("cycle_label", "str", nullable=False),
        ColumnSpec("is_pre_66th", "bool", nullable=False),
        ColumnSpec("q_num", "int", nullable=False),
        ColumnSpec("pdf_page", "int", nullable=False),
        ColumnSpec("stem_en", "str", nullable=False),
        ColumnSpec("option_a", "str", nullable=False),
        ColumnSpec("option_b", "str", nullable=False),
        ColumnSpec("option_c", "str", nullable=False),
        ColumnSpec("option_d", "str", nullable=False),
        ColumnSpec("option_e", "str", nullable=True),
        ColumnSpec("official_answer", "str", nullable=True),
        ColumnSpec("is_deleted_by_bpsc", "bool", nullable=False),
        ColumnSpec("explanation_text", "str", nullable=False),
    ],
    primary_key=("eduteria_id",),
    strict=True,
)
