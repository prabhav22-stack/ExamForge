"""
backend/prescriptions.py
WP35.1: Deterministic Action-Plan & Prescription Card Generator.
"""

from __future__ import annotations

from typing import List

from backend.diagnostics import BIG_4_SUBJECTS
from backend.schemas import (
    GuessingEVReport,
    PacingFatigueReport,
    PrescriptionCard,
    UnitMasteryRow,
)


def generate_prescriptions(
    unit_rows: List[UnitMasteryRow],
    guessing_report: GuessingEVReport,
    pacing_report: PacingFatigueReport,
) -> List[PrescriptionCard]:
    cards: List[PrescriptionCard] = []

    # 1. Top 3 Unit Leaks paired with dominant error_tag rule
    leaking = [u for u in unit_rows if u.attempts > 0 and (u.mastery_tier in {"CRITICAL_LEAK", "NEEDS_WORK"} or u.net_bleed > 0)]
    for i, u in enumerate(leaking[:3]):
        err = u.dominant_error_tag
        if err == "FACT_GAP":
            action = f"Revise WP22 pages ({u.booklet_refs}) and clear due Mistake Vault items for {u.unit_id}."
        elif err == "CONCEPT_TRAP":
            action = f"Run 15-Q statement/option-elimination drill in {u.unit_id} and review EduTeria explanations."
        elif err == "SILLY_MISTAKE":
            action = f"Enforce minimum 20s stem-read check on {u.unit_id} before clicking an option."
        elif err == "CA_MISS":
            action = f"Route {u.unit_id} to CA Pattern Lab and attach 2026-27 Update Hooks."
        else:
            action = f"Drill 15 targeted PYQs in {u.unit_id} and review WP22 pages ({u.booklet_refs})."

        cards.append(
            PrescriptionCard(
                card_id=f"UNIT_LEAK_{i+1}_{u.unit_id}",
                severity="HIGH" if u.mastery_tier == "CRITICAL_LEAK" else "MEDIUM",
                category="SYLLABUS_LEAK",
                title=f"Fix {u.unit_id} ({u.subject_id})",
                evidence_metric=(
                    f"Mastery {u.shrunk_mastery*100:.1f}% | Bleed -{u.net_bleed:.2f} | "
                    f"Recoverable +{u.recoverable_marks:.2f} marks"
                ),
                recommended_action=action,
                booklet_refs=u.booklet_refs,
                drill_payload={
                    "mode": "CA_PATTERN_LAB" if err == "CA_MISS" else "DAILY_SUBJECT_DRILL",
                    "subjects": [u.subject_id],
                    "units": [u.unit_id],
                    "n_questions": 15,
                },
            )
        )

    # 2. Guessing & Option-E Calibration Card
    sub25_tiers = [t for t in guessing_report.tiers if t.confidence_tag in {"GUESS", "FIFTY_FIFTY"} and t.below_25pct_breakeven]
    if sub25_tiers:
        names = ", ".join(f"{t.confidence_tag} ({t.accuracy_pct:.1f}%)" for t in sub25_tiers)
        cards.append(
            PrescriptionCard(
                card_id="GUESSING_EV_BREAKEVEN",
                severity="HIGH",
                category="GUESSING_EV",
                title="Stop Sub-25% Negative-EV Guessing",
                evidence_metric=f"{names} | Recoverable +{guessing_report.total_recoverable_by_skip_e:.2f} marks via Option E",
                recommended_action="Convert blind guesses below the 25% (-1/3) breakeven into explicit Option E (0 marks).",
                drill_payload={"mode": "WEAK_UNIT_SNIPER", "subjects": [], "units": [], "n_questions": 15},
            )
        )

    # 3. Blank Penalty Alert
    if guessing_report.blank_penalized_count > 0:
        cards.append(
            PrescriptionCard(
                card_id="BLANK_PENALTY_ALERT",
                severity="HIGH",
                category="OPTION_E",
                title="Eliminate Unbubbled Blank Penalties",
                evidence_metric=f"{guessing_report.blank_penalized_count} blank(s) lost -{guessing_report.blank_marks_lost:.2f} marks",
                recommended_action="Never leave a question blank in Timed Exam Mode — mark Option E (Skip, 0 marks) if unsure.",
                drill_payload={"mode": "DAILY_MIXED_CAPSULE", "subjects": [], "units": [], "n_questions": 20},
            )
        )

    # 4. Pacing / Rushed Error Alert
    if pacing_report.rushed_mistake_count > 0 or pacing_report.time_trap_units:
        trap_str = ", ".join(t.unit_id for t in pacing_report.time_trap_units[:3]) or "None"
        cards.append(
            PrescriptionCard(
                card_id="PACING_RADAR_ALERT",
                severity="MEDIUM",
                category="PACING",
                title="Tighten Pacing & Read Discipline",
                evidence_metric=f"{pacing_report.rushed_mistake_count} rushed wrongs (<12s, {pacing_report.rushed_error_rate_pct:.1f}%) | Time Traps: {trap_str}",
                recommended_action="Slow down on <12s stems to catch 'NOT/incorrect' traps; cap >55s time-trap units via Option E.",
                drill_payload={"mode": "WEAK_UNIT_SNIPER", "subjects": [], "units": [t.unit_id for t in pacing_report.time_trap_units[:2]], "n_questions": 15},
            )
        )

    # 5. Unmeasured Core Blind Spots (top 3 untested high-weight units)
    untested_core = [u for u in unit_rows if u.blindspot_priority == "UNMEASURED_CORE"]
    untested_core.sort(
        key=lambda u: (
            u.reliability_class == "INFORMATIVE-ROBUST",
            u.subject_id in BIG_4_SUBJECTS,
            u.expected_72nd_q,
        ),
        reverse=True,
    )
    if untested_core:
        top3 = untested_core[:3]
        labels = ", ".join(f"{u.unit_id} ({u.expected_72nd_q:.1f}Q)" for u in top3)
        cards.append(
            PrescriptionCard(
                card_id="UNMEASURED_CORE_BLINDSPOTS",
                severity="MEDIUM",
                category="BLINDSPOT",
                title="Test Unmeasured High-Weight Core Units",
                evidence_metric=f"Untested core: {labels}",
                recommended_action=f"Run a 15-Q diagnostic sprint across {top3[0].unit_id} to calibrate mastery before exam day.",
                booklet_refs=top3[0].booklet_refs,
                drill_payload={
                    "mode": "DAILY_SUBJECT_DRILL",
                    "subjects": [top3[0].subject_id],
                    "units": [u.unit_id for u in top3],
                    "n_questions": 15,
                },
            )
        )

    return cards
