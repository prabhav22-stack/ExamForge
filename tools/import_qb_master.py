"""Build the compact ExamForge QB overlay from the supplied 7,099-question edition."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re

import pandas as pd
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT / "data/processed/qb_practice_bank.parquet"
TARGET = ROOT / "core/practice/qb_master.json.gz"
HEADER = re.compile(r"^Q(\d+) · (QB_ET-\d+) · .*? \[(EXPLAINED|CORRECTED|EDITED|VERIFIED)\]\n", re.M)
FIELDS = ("stem_en", "option_a", "option_b", "option_c", "option_d", "correct_option")


def clean(text):
    return " ".join(text.split())


def extract(path):
    with pymupdf.open(path) as doc:
        pages = [re.sub(r"ExamForge Complete Explained \(7,099 Qs\)\nPage \d+ of 983\s*$", "", p.get_text()) for p in doc]
    text = "\n".join(pages)
    headers = list(HEADER.finditer(text))
    seen = set()
    for i, match in enumerate(headers):
        number, qid, status = match.groups()
        if int(number) != i + 1 or qid in seen:
            raise ValueError(f"Duplicate or missing at {qid}")
        seen.add(qid)
        block = text[match.end():headers[i+1].start() if i+1 < len(headers) else None]
        body, explanation = block.split("\nExplanation: ")
        explanation, _, note = explanation.partition("\nNote: ")
        body, answer = body.split("\nAnswer: ")
        # Six adjacent choices share a line in the PDF text layer.
        parts = re.split(r"\n\(([ABCD])\) ", body)
        if len(parts) < 9:
            parts = re.split(r"\s\(([ABCD])\) ", body)
        if parts[1::2] != list("ABCD"):
            raise ValueError(f"Malformed choices at {qid}")
        values = list(map(clean, parts[::2]))
        answer = clean(answer)
        if not re.match(r"^\([A-D]\) ", answer) or values[" ABCD".index(answer[1])] != answer[4:]:
            raise ValueError(f"Key and text disagree at {qid}")
        row = dict(zip(FIELDS, values + [answer[1]], strict=True))
        row["explanation_text"] = clean(explanation)
        if not all(row.values()) or "ExamForge Complete" in explanation:
            raise ValueError(f"Bad extraction at {qid}")
        yield qid, status, row, clean(note)


# In these cases the explanation supplies the correction but the PDF still
# prints an old key, malformed choice or missing cell. Preserve the original ID.
REPAIRS = {
    "2451": dict(option_a="Spain", explanation_text="Spain leads world olive production, ahead of Italy."),
    "6312": dict(option_c="Trellis", option_d="Parallel", correct_option="B", explanation_text="Dendritic drainage is widespread in peninsular India. Trellis patterns are associated with folded terrain."),
    "5583": dict(correct_option="C", explanation_text="Much of peninsular India has dendritic drainage across granite and gneiss. Trellis patterns occur in folded regions."),
    "4078": dict(option_c="50th", explanation_text="The 50th session at Faizpur in December 1936 was the first rural session. The 51st was at Haripura in 1938."),
    "4664": dict(stem_en="Which Mughal ruler introduced Mashrut (conditional) jagirs?", explanation_text="Aurangzeb introduced conditional jagirs tied to specific temporary duties or offices."),
    "3186": dict(stem_en="Which is the longest cell in the human body?", explanation_text="A nerve cell can extend over long distances through its axon. Length and volume are different measures of cell size."),
    "5168": dict(stem_en="Which instrument is used to measure or maintain orientation in a rotating system?", explanation_text="A gyroscope measures or maintains orientation and can detect angular motion."),
    "3593": dict(stem_en="Accumulation of urate crystals in joints causes which condition?", option_a="Gouty arthritis", explanation_text="Deposits of urate crystals in joints trigger the inflammation characteristic of gouty arthritis."),
    "6959": dict(stem_en="Which of the following is a complex permanent plant tissue?", explanation_text="Xylem contains several cell types. Collenchyma is simple permanent tissue, while cambium and apical meristem are meristematic."),
    "2458": dict(stem_en="In a vacuum, which properties of monochromatic light are related to its colour?", correct_option="D", explanation_text="Both wavelength and frequency are related to colour. In a vacuum their product is the speed of light."),
    "2921": dict(stem_en="Which group contains the three secondary colours of additive light mixing?", option_b="Cyan, magenta and yellow", explanation_text="Mixing pairs of the primary light colours red, green and blue produces cyan, magenta and yellow."),
    "5873": dict(option_d="Lipase", explanation_text="Diastase contains amylase enzymes that break starch down into smaller sugars including maltose."),
    "0646": dict(stem_en="What are the individual spreadsheet pages in an Excel workbook called?", explanation_text="An Excel workbook can contain multiple worksheets. Each worksheet is a spreadsheet page."),
    "3554": dict(stem_en="Which vitamin involved in blood clotting can be produced by bacteria in the large intestine?", explanation_text="Gut bacteria produce forms of vitamin K, which is needed for normal blood clotting."),
    "0326": dict(option_d="Source of an alternating magnetic field", explanation_text="A solenoid carrying a steady direct current produces a magnetic field that does not change with time."),
    "0565": dict(stem_en="Which gymnosperm reproduces vegetatively by bulbils on its stem?", explanation_text="Cycas can form bulbils on the stem that detach and develop into new plants."),
    "6912": dict(explanation_text="The Acid Rain Information Centre was established in Manchester, United Kingdom."),
    "7211": dict(stem_en="Match List I with List II correctly. List I List II (I) Vijay Ghat (a) Shankar Dayal Sharma (II) Abhay Ghat (b) BR Ambedkar (III) Chaitya Bhumi (c) Lal Bahadur Shastri (IV) Karma Bhoomi (d) Morarji Desai"),
    "1411": dict(stem_en="Match List-I with List-II. List-I List-II (a) Angel Falls 1. Venezuela (b) Yosemite Falls 2. California (c) Niagara Falls 3. Zambia and Zimbabwe (d) Victoria Falls 4. USA and Canada"),
    "1529": dict(stem_en="Match List-I with List-II. List-I List-II (a) Rule of law 1. Germany (b) Directive Principles 2. Australia (c) Concurrent List 3. Ireland (d) Suspension of fundamental rights during an emergency 4. Britain"),
    "2512": dict(stem_en="Match List-I with List-II. List-I List-II (a) Tenth Schedule 1. Languages (b) Eighth Schedule 2. Anti-defection (c) Ninth Schedule 3. Panchayats (d) Eleventh Schedule 4. Land reform laws"),
    "2032": dict(stem_en="Match List-I with List-II. List-I List-II (a) Absolute Advantage 1. Paul Rosenstein-Rodan (b) Big Push 2. Adam Smith (c) Low-Level Equilibrium Trap 3. Richard Nelson (d) Vicious Circle of Poverty 4. Ragnar Nurkse"),
    "2826": dict(option_b="2 3 1 4", option_d="4 3 1 2"),
    "5324": dict(option_b="3 4 1 2", option_c="3 4 2 1", option_d="4 3 1 2"),
    "5508": dict(stem_en="Match List-I with List-II. List-I List-II (a) Copper sulphate 1. Fertilizer (b) Penicillin 2. Insecticide (c) Urea 3. Fungicide (d) Malathion 4. Antibiotic",
                 option_a="1 2 3 4", option_b="3 4 1 2", option_c="3 4 2 1", option_d="4 3 1 2"),
    "6003": dict(stem_en="Which of the following cause temporary hardness of water? 1. Mg(HCO₃)₂ 2. Ca(HCO₃)₂ 3. CaCl₂ 4. MgSO₄ Select the correct answer."),
    "6660": dict(stem_en="Which of these noble gases is short-lived and radioactive? 1. Argon 2. Xenon 3. Radon 4. Krypton Select the correct answer.", explanation_text="Radon is the short-lived radioactive noble gas in statement 3."),
    "1512": dict(stem_en="In which year was the Indian rupee symbol (₹) adopted?", explanation_text="The Union Cabinet adopted the ₹ symbol designed by D. Udaya Kumar on 15 July 2010."),
    "5017": dict(correct_option="D", explanation_text="Land revenue is a state revenue source. Income tax, customs duty and corporation tax are levied by the Union."),
    "3528": dict(option_c="Alfred Marshall", explanation_text="Alfred Marshall developed and popularised the concept of consumer surplus, building on the work of Jules Dupuit."),
    "5591": dict(option_d="Net National Product at factor cost", correct_option="D", explanation_text="In traditional national accounting, national income is net national product at factor cost."),
    "2366": dict(stem_en="In which budget was Minimum Alternate Tax under Section 115JA introduced?", option_d="1996–97", correct_option="D", explanation_text="The 1996–97 budget introduced MAT under Section 115JA. The earlier minimum corporate tax under Section 115J dated from 1987–88."),
    "3529": dict(option_d="Narasimham Working Group"),
    "4572": dict(correct_option="B", explanation_text="CRISIL, ICRA and CARE are credit rating agencies. IFCI is a financial institution."),
    "2954": dict(stem_en="Which ministry coordinates Ek Bharat Shreshtha Bharat as its nodal ministry?", option_d="Ministry of Education (formerly HRD)", correct_option="D"),
    "0710": dict(option_c="Variable winds", explanation_text="Cyclones and anticyclones are classified as secondary or variable winds."),
    "1908": dict(stem_en="The Dauki Fault lies along the southern margin of the Shillong Plateau in which Indian state?", correct_option="D", explanation_text="The Dauki Fault runs along the southern margin of the Shillong Plateau in Meghalaya."),
    "3429": dict(correct_option="D"),
    "4505": dict(option_d="None of these", correct_option="D"),
    "3120": dict(option_c="Mehrauli Iron Pillar", explanation_text="The Mehrauli Iron Pillar inscription records the victory of King Chandra, generally identified with Chandragupta II, over Vanga (Bengal)."),
    "5869": dict(option_a="Kumaragupta I", explanation_text="Shakraditya is identified with Kumaragupta I in accounts of the founding of Nalanda. Skandagupta bore the title Kramaditya."),
    "3073": dict(option_d="Only 2"),
    "3610": dict(stem_en="Match List-I with List-II. List-I List-II (a) Citizenship 1. Part II (b) Panchayats 2. Part XVII (c) Official language 3. Part IX (d) Co-operative societies 4. Part IXB"),
    "5058": dict(stem_en="A spherical droplet of water in air acts like which optical device?", correct_option="B", explanation_text="A spherical droplet of water in air converges light like a convex lens."),
    "6946": dict(stem_en="What is added during vulcanization to harden natural rubber?", correct_option="B", explanation_text="Sulphur forms cross-links between rubber chains in vulcanization, hardening the material."),
    "7104": dict(option_a="Ablation", explanation_text="Ablation is the loss of glacial ice through processes such as melting and sublimation."),
    "7152": dict(option_a="Mercalli scale", explanation_text="The Mercalli scale describes observed intensity. The Richter scale measures magnitude."),
}

for code in ("5324", "5508"):
    REPAIRS[code]["explanation_text"] = "Copper sulphate is a fungicide (3), penicillin an antibiotic (4), urea a fertilizer (1) and malathion an insecticide (2). The code is 3 4 1 2."


def build(path):
    raw = pd.read_parquet(BANK).set_index("question_id")
    if not raw.index.is_unique:
        raise ValueError("Duplicate bank IDs")
    rows, held, audit = {}, [], []
    for qid, status, row, note in extract(path):
        source = raw.loc[qid]
        code = qid.removeprefix("QB_ET-")
        pdf_key = row["correct_option"]
        text = row["explanation_text"]
        row.update(REPAIRS.get(code, {}))
        if code in REPAIRS:
            row["explanation_text"] = re.sub(r"^(?:FLAGGED|CORRECTION NOTE): ", "", row["explanation_text"])
        suspect = re.search(r"flagged|defective|flawed source|correction note|(?:source|printed|original|book)\s+(?:key|marks|answer|prints)", text, re.I)
        if code not in REPAIRS and suspect and not re.search(r"key fixed|key corrected|source key incorrectly marks", text, re.I) and pdf_key == source.correct_option:
            held.append(qid)
        edits = {k:v for k,v in row.items() if k == "explanation_text" or v != clean(source[k])}
        rows[qid] = edits
        audit.append(dict(id=qid, status=status, original=source.correct_option, pdf=pdf_key,
                          final=row["correct_option"], held=qid in held, note=note,
                          edited=" ".join(key for key in edits if key != "explanation_text")))
    if len(rows) != 7099 or set(rows) != set(raw.index):
        raise ValueError("The PDF must match the complete 7,099-row source bank")
    payload = dict(source=hashlib.sha256(path.read_bytes()).hexdigest(), held=held, rows=rows)
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
    TARGET.write_bytes(gzip.compress(encoded, mtime=0))
    out = ROOT / "outputs/qb-master"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(audit).to_csv(out/"audit.csv", index=False, encoding="utf-8-sig")
    review = [dict(id=qid, question=rows[qid].get("stem_en", raw.loc[qid, "stem_en"]),
                   key=rows[qid].get("correct_option", raw.loc[qid, "correct_option"]),
                   **{key: rows[qid].get(key, raw.loc[qid, key]) for key in FIELDS[1:5]},
                   explanation=rows[qid]["explanation_text"]) for qid in held]
    pd.DataFrame(review).to_csv(out/"review.csv", index=False, encoding="utf-8-sig")
    print(len(rows), "explanations,", len(held), "held,", TARGET.stat().st_size, "bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf", type=Path)
    build(parser.parse_args().pdf)
