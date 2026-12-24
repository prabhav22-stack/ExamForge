import json
from pathlib import Path

import pytest

from tools.study_lab import template

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("count", [1, 20, 25, 30, 50, 51, 100, 101, 150])
def test_paper_coordinates(count):
    sheet = template(count)
    assert sheet["pageDimensions"] == [595, 842]
    assert sheet["bubbleDimensions"] == [10, 10]
    numbers = []
    for col, block in enumerate(sheet["fieldBlocks"].values()):
        assert block["fieldType"] == "QTYPE_MCQ5"
        assert block["origin"] == [62 + 181 * col - 5, 115 - 5]
        assert (block["labelsGap"], block["bubblesGap"]) == (14, 25)
        endpoints = block["fieldLabels"][0].split("..")
        numbers.extend(range(int(endpoints[0][1:]), int(endpoints[-1].removeprefix("q")) + 1))
    assert numbers == list(range(1, count + 1))


@pytest.mark.parametrize("count", [0, 151])
def test_invalid_sheet_size(count):
    with pytest.raises(ValueError):
        template(count)


def test_local_tools_stay_out_of_vercel():
    config = json.loads((ROOT / "vercel.json").read_text())
    glob = config["services"]["backend"]["functions"]["backend/api.py"]["excludeFiles"]
    ignored = (ROOT / ".vercelignore").read_text().splitlines()
    for directory in ("tools", "content_engine"):
        assert directory + "/**" in glob.strip("{}").split(",")
        assert directory + "/" in ignored
    assert "outputs/" in ignored
