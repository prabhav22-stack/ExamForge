"""
scripts/diagnose_classifier_leaks.py
WP21 Phase A: Forensic inspection of 5 classifier leak buckets in bpsc_classified_corpus.csv.
"""
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_csv(ROOT / "data" / "processed" / "bpsc_classified_corpus.csv")
act = df[~df["is_deleted"].astype(bool)].copy()

print("=== BUCKET 1: SCIENCE BOUNDARY AUDIT ===")
for cyc in ["66th", "69th"]:
    sub = act[(act["exam_cycle"] == cyc) & (act["subject_id"] == "SCIENCE")]
    print(f"\n--- {cyc} SCIENCE ({len(sub)} rows) ---")
    for _, r in sub.iterrows():
        print(f"Q{int(r['q_num']):03d} [{r['unit_id']}|{r['classification_source']}|m={r['confidence_margin']:.2f}] {str(r['question_text'])[:130]}")

print("\n--- 71st NON-SCIENCE with Science cues ---")
s_cues = r"vitamin|acid|base|salt|alloy|metal|cell|bacteria|virus|disease|hormone|enzyme|si unit|newton|joule|watt|ohm|volt|lens|mirror|refraction|atom|molecule|isotope|blood|heart|kidney|photosynthesis|respiration|polymer|plastic|fertilizer|cement|glass|catalyst|ph value|sound|wave|frequency|magnet|electricity|circuit|resistance|force|momentum|gravity|density|pressure|heat|temperature|boiling|melting"
sub71 = act[(act["exam_cycle"] == "71st") & (act["subject_id"] != "SCIENCE")]
hits71 = sub71[sub71["question_text"].fillna("").str.lower().str.contains(s_cues, regex=True)]
for _, r in hits71.iterrows():
    print(f"Q{int(r['q_num']):03d} [{r['subject_id']}/{r['unit_id']}] {str(r['question_text'])[:140]}")
print("71st deleted slots:", len(df[(df["exam_cycle"] == "71st") & (df["is_deleted"].astype(bool))]))

print("\n=== BUCKET 2: DATELESS CA & BUDGET/SURVEY LEAK AUDIT ===")
for cyc, sids in [("71st", ["ECONOMY", "POLITY"]), ("70th_reexam", ["ECONOMY", "POLITY"]), ("66th", ["POLITY"])]:
    for sid in sids:
        sub = act[(act["exam_cycle"] == cyc) & (act["subject_id"] == sid)]
        print(f"\n--- {cyc} {sid} ({len(sub)} rows) ---")
        for _, r in sub.iterrows():
            print(f"Q{int(r['q_num']):03d} [{r['unit_id']}|bhr={r['is_bihar_context']}] {str(r['question_text'])[:135]}")

print("\n=== BUCKET 3: 70th_reexam GEOGRAPHY DROP AUDIT ===")
g_cues = r"river|soil|forest|mineral|mountain|pass|plateau|climate|monsoon|lake|dam|irrigation|crop|agriculture|national park|biosphere|latitude|longitude|ocean|sea|island|strait|earthquake|volcano|rock|coal|iron|bauxite|mica|tributary|delta|waterfall"
sub70r = act[(act["exam_cycle"] == "70th_reexam") & (act["subject_id"].isin(["BIHAR_SPECIAL", "SCIENCE", "ECONOMY", "CURRENT_AFFAIRS"]))]
hits70r = sub70r[sub70r["question_text"].fillna("").str.lower().str.contains(g_cues, regex=True)]
for _, r in hits70r.iterrows():
    print(f"Q{int(r['q_num']):03d} [{r['subject_id']}/{r['unit_id']}|bhr={r['is_bihar_context']}] {str(r['question_text'])[:135]}")

print("\n=== BUCKET 4: MISSING MENTAL_ABILITY AUDIT ===")
m_cues = r"coded as|written as|brother of|sister of|father of|mother of|daughter of|facing north|facing south|facing east|facing west|turns left|turns right|clockwise|missing number|missing letter|next term|odd one out|dictionary order|mirror image|syllogism|sitting in a row|clock|calendar|dice|venn|average|percentage|ratio|compound interest|train|speed|probability|area of|perimeter|angle|series"
sub_nm = act[act["subject_id"] != "MENTAL_ABILITY"]
hits_nm = sub_nm[sub_nm["question_text"].fillna("").str.lower().str.contains(m_cues, regex=True)]
for _, r in hits_nm.iterrows():
    print(f"{r['exam_cycle']} Q{int(r['q_num']):03d} [{r['subject_id']}/{r['unit_id']}] {str(r['question_text'])[:135]}")

print("\n=== BUCKET 5: ORTHOGONAL BIHAR MATRIX & RESIDUAL/CA_UNMATCHED ===")
bhr_tab = pd.crosstab(act["exam_cycle"], act["subject_id"], values=act["is_bihar_context"].astype(int), aggfunc="sum", margins=True).fillna(0).astype(int)
print(bhr_tab)
if "ca_beat_matched" in act.columns:
    ca_un = act[(act["subject_id"] == "CURRENT_AFFAIRS") & (~act["ca_beat_matched"].astype(bool)) & (act["exam_cycle"].isin(["69th", "70th", "70th_reexam", "71st"]))]
    print(f"\n--- Top 25 ca_unmatched (69th-71st, total={len(ca_un)}) ---")
    for _, r in ca_un.head(25).iterrows():
        print(f"{r['exam_cycle']} Q{int(r['q_num']):03d} [{r['unit_id']}] {str(r['question_text'])[:130]}")
