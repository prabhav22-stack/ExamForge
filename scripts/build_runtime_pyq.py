"""Build the runtime PYQ bank with `python -m scripts.build_runtime_pyq`."""
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from core.practice.precompiled_bank import ARTIFACT, FINGERPRINT, source_fingerprint
from core.practice.question_bank import load_unified_question_bank


def main():
    root = Path(__file__).resolve().parents[1]
    processed = root / "data" / "processed"
    fingerprint = source_fingerprint(root)
    bank = load_unified_question_bank(
        processed / "bpsc_classified_corpus.csv",
        processed / "eduteria_pyq_reference.parquet",
        master_json_path=processed / "72ND_BPSC_FORECAST_MASTER.json",
        curated_parquet_path=processed / "practice_bank_curated.parquet",
    )
    if fingerprint != source_fingerprint(root):
        raise RuntimeError("PYQ sources changed during the build. Run the build again.")
    table = pa.Table.from_pandas(bank, preserve_index=False)
    table = table.replace_schema_metadata({**(table.schema.metadata or {}), FINGERPRINT: fingerprint})
    target = root / ARTIFACT
    temporary = target.with_suffix(".tmp")
    pq.write_table(table, temporary, compression="zstd")
    temporary.replace(target)
    print(f"Prepared {len(bank):,} PYQs in {target.name}")


if __name__ == "__main__":
    main()
