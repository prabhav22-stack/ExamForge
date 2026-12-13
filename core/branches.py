"""Shared subdivisions. Preserve parent IDs, mixed source labels and unknowns."""
BRANCHES = {
    "HIS_ANCIENT": "Ancient History", "HIS_MEDIEVAL": "Medieval History",
    **{f"HIS_{key}": "Modern History" for key in (
        "COLONIAL_EXPANSION_1857", "REFORMS_PRESS_EDUCATION", "INC_SWADESHI_REV",
        "GANDHIAN_MASS_MOVEMENTS", "CONSTITUTIONAL_SUBHAS_INDEP", "PEASANT_TRIBAL_BIHAR")},
    "GEO_PHYSICAL": "Physical Geography", "GEO_INDIAN": "Indian Geography",
    "GEO_WORLD_MAPPING": "World Geography", "GEO_MINERALS_ENV": "Resources & Environment",
}
SECTIONS = {"ANCIENT_HISTORY": "Ancient History", "MEDIEVAL_HISTORY": "Medieval History",
            "MODERN_HISTORY": "Modern History", "PHYSICS": "Physics", "CHEMISTRY": "Chemistry",
            "BIOLOGY_ENV": "Biology & Environment", "INDIAN_GEOGRAPHY": "Indian Geography",
            "WORLD_GEOGRAPHY": "World Geography"}


def branch(subject, unit, source="", section=""):
    if subject not in {"HISTORY", "SCIENCE", "GEOGRAPHY"}:
        return subject.replace("_", " ").title()
    if unit in BRANCHES:
        return BRANCHES[unit]
    for prefix, name in (("SCI_PHY_", "Physics"), ("SCI_CHEM_", "Chemistry"), ("SCI_BIO_", "Biology")):
        if unit.startswith(prefix):
            return name
    return source or SECTIONS.get(section, "Unclassified")


def branch_labels(frame):
    import pandas as pd

    def col(name):
        return frame[name].fillna("") if name in frame else [""] * len(frame)
    return pd.Series([branch(*args) for args in zip(col("subject_id"), col("unit_id"),
                                                   col("source_subject"), col("eduteria_section"))],
                     index=frame.index, dtype=str)
