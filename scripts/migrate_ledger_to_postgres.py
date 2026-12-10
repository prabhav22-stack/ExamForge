"""Verify / seed the Postgres ledger backend (Supabase/Neon).

Usage:
    python scripts/migrate_ledger_to_postgres.py [--url URL] [--import-json PATH]

Without --import-json this only verifies connectivity: AttemptStore loads
the DB row and auto-seeds a fresh database from the existing GitHub ledger
(or local JSON) on first load — that seed IS the migration. With
--import-json PATH the given ledger file replaces the DB document
(version-checked save with merge-retry).

DATABASE_URL is read from the environment or .streamlit/secrets.toml when
--url is omitted. Never commit a real connection string.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.practice.attempt_store import AttemptStore, resolve_database_url  # noqa: E402
from core.practice.github_store import normalize_ledger_doc  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default=None, help="Postgres URL (default: DATABASE_URL env/secret)")
    ap.add_argument("--import-json", default=None, help="Ledger JSON file to force-import into Postgres")
    args = ap.parse_args()

    url = args.url or resolve_database_url()
    if not url:
        print("No DATABASE_URL configured (env or .streamlit/secrets.toml).", file=sys.stderr)
        return 2

    store = AttemptStore(database_url=url)
    if not store.is_postgres:
        print(f"Postgres backend failed to initialise; fell back to: {store.backend_label}", file=sys.stderr)
        return 1

    if args.import_json:
        doc = normalize_ledger_doc(json.loads(Path(args.import_json).read_text(encoding="utf-8")))
        store._doc = doc
        store._commit_postgres()
        print(f"Imported {args.import_json} into Postgres (version -> {store._pg_version}).")

    sessions = store.load_sessions_df()
    attempts = store.load_attempts_df()
    vault = store.load_vault_df()
    print(f"backend={store.backend_label} version={store._pg_version}")
    print(f"sessions={len(sessions)} attempts={len(attempts)} vault={len(vault)}")
    print("OK: Postgres ledger reachable" + (" (auto-seeded from existing ledger)" if not args.import_json else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
