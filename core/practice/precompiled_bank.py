"""Load the sanitized PYQ release only when it matches its source data."""
from hashlib import sha256
from pathlib import Path

import pyarrow.parquet as pq


ARTIFACT = Path("data/processed/practice_bank_runtime.parquet")
FINGERPRINT = b"examforge-pyq-source"


def source_fingerprint(root: Path) -> bytes:
    digest = sha256()
    sources = (
        root / "data/processed/practice_bank_curated.parquet",
        root / "data/processed/72ND_BPSC_FORECAST_MASTER.json",
        Path(__file__).with_name("question_bank.py"),
        Path(__file__).with_name("garble_gate.py"),
    )
    for source in sources:
        data = source.read_bytes()
        if source.suffix != ".parquet":
            data = data.replace(b"\r\n", b"\n")
        digest.update(source.name.encode())
        digest.update(sha256(data).digest())
    return digest.hexdigest().encode()


def read_precompiled_bank(root: Path):
    path = root / ARTIFACT
    if not path.is_file():
        return None
    try:
        with pq.ParquetFile(path) as artifact:
            metadata = artifact.schema_arrow.metadata or {}
            if metadata.get(FINGERPRINT) != source_fingerprint(root):
                return None
            return artifact.read().to_pandas()
    except (OSError, ValueError):
        return None
