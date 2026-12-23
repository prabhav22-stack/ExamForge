"""Exercise the actual web parser on every runtime question without touching the ledger."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from backend import workspace_service as ws
from backend.plan_pool import extras
from backend.routine import ca_bank


@pytest.mark.skipif(not shutil.which("node"), reason="Needs Node with TypeScript support")
def test_runtime_bank_format(tmp_path):
    banks = [ws._original_pyq_bank(), ws._original_qb_bank(), extras(), ca_bank()]
    rows = []
    for bank in banks:
        for row in bank.to_dict("records"):
            options = [row.get("option_" + k, "") for k in "abcde"]
            rows.append([row["question_id"], row["stem_en"], options, row["correct_option"]])
    path = tmp_path / "bank.json"
    path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf8")
    active = set(ws.get_pyq_bank().question_id) | set(ws.get_qb_bank().question_id)
    assert not active.intersection(ws.REVIEW_REQUIRED)
    assert set(ws._find_questions_by_ids(list(ws.REVIEW_REQUIRED)).question_id) == ws.REVIEW_REQUIRED
    script = Path(__file__).with_name("audit_question_bank.mjs")
    subprocess.run(["node", str(script), str(path), *sorted(ws.REVIEW_REQUIRED)], check=True)
