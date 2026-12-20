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
        root / "data/registry/pyq_labels.csv",
        root / "data/registry/unit_registry.csv",
        root / "data/registry/subtopic_registry.csv",
        Path(__file__).parents[1] / "pyq_labels.py",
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


def is_precompiled_bank_fresh(root: Path) -> bool:
    """Return True if the precompiled runtime Parquet exists and matches current sources."""
    path = root / ARTIFACT
    if not path.is_file():
        return False
    try:
        with pq.ParquetFile(path) as artifact:
            metadata = artifact.schema_arrow.metadata or {}
            return metadata.get(FINGERPRINT) == source_fingerprint(root)
    except (OSError, ValueError):
        return False


def read_precompiled_bank(root: Path, columns=None):
    path = root / ARTIFACT
    if not path.is_file():
        return None
    try:
        with pq.ParquetFile(path) as artifact:
            metadata = artifact.schema_arrow.metadata or {}
            if metadata.get(FINGERPRINT) != source_fingerprint(root):
                return None
            if columns is not None:
                avail = set(artifact.schema_arrow.names)
                cols = [c for c in columns if c in avail]
                return artifact.read(columns=cols).to_pandas()
            return artifact.read().to_pandas()
    except (OSError, ValueError):
        return None
