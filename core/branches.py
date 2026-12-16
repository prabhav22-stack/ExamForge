"""Shared subdivisions. Preserve parent IDs, mixed source labels and unknowns."""
BRANCHES = {
    "HIS_ANCIENT": "Ancient History", "HIS_MEDIEVAL": "Medieval History",
    **{f"HIS_{key}": "Modern History" for key in (
        "COLONIAL_EXPANSION_1857", "REFORMS_PRESS_EDUCATION", "INC_SWADESHI_REV",
        "GANDHIAN_MASS_MOVEMENTS", "CONSTITUTIONAL_SUBHAS_INDEP", "PEASANT_TRIBAL_BIHAR")},
    "GEO_PHYSICAL": "Physical Geography", "GEO_INDIAN": "Indian Geography",
    "GEO_WORLD_MAPPING": "World Geography", "GEO_MINERALS_ENV": "Resources & Environment",
    # QB unit_id -> branch mappings
    "inc_freedom_struggle": "Modern History", "acts_commissions_governors": "Modern History",
    "british_expansion_wars": "Modern History", "press_books_personalities": "Modern History",
    "socio_religious_reforms": "Modern History", "revolt_of_1857_tribal_peasant_uprisings": "Modern History",
    "mughal_empire": "Medieval History", "delhi_sultanate": "Medieval History",
    "marathas_regional_kingdoms": "Medieval History", "medieval_sources_admin": "Medieval History",
    "bhakti_sufi_movements": "Medieval History", "vijayanagara_bahmani": "Medieval History",
    "prehistory_indus_valley": "Ancient History", "buddhism_jainism": "Ancient History",
    "mahajanapadas_maurya": "Ancient History", "vedic_period": "Ancient History",
    "post_maurya_gupta": "Ancient History", "ancient_sources_inscriptions": "Ancient History",
    "post_gupta_sangam": "Ancient History",
    "architecture_temples_stupas": "Art & Culture", "literature_philosophy_languages": "Art & Culture",
    "classical_folk_dances_music": "Art & Culture", "paintings_handicrafts": "Art & Culture",
    "festivals_unesco_heritage": "Art & Culture",
    "mechanics_gravitation": "Physics", "optics_light": "Physics",
    "electricity_magnetism": "Physics", "units_instruments_inventions": "Physics",
    "heat_thermodynamics": "Physics", "modern_nuclear_physics": "Physics", "sound_waves": "Physics",
    "chemistry_in_everyday_life": "Chemistry", "atomic_structure_periodic_table": "Chemistry",
    "chemical_bonding_reactions": "Chemistry", "metals_non_metals_alloys": "Chemistry",
    "acids_bases_salts": "Chemistry", "organic_chemistry_polymers": "Chemistry",
    "human_physiology_organ_systems": "Biology", "cell_biology_genetics": "Biology",
    "plant_kingdom_physiology": "Biology", "animal_kingdom_classification": "Biology",
    "nutrition_vitamins_diseases": "Biology", "microbiology_biotechnology": "Biology",
    "pollution_climate_change": "Environment & Ecology", "ecosystems_biomes": "Environment & Ecology",
    "env_laws_conventions_bodies": "Environment & Ecology", "biodiversity_conservation": "Environment & Ecology",
    "emerging_tech_research_institutes": "Science & Tech", "it_computers_telecom": "Science & Tech",
    "defence_drdo": "Science & Tech", "space_isro": "Science & Tech",
    "physiography_passes": "Indian Geography", "rivers_lakes_drainage": "Indian Geography",
    "soils_forests_vegetation": "Indian Geography", "transport_census_tribes": "Indian Geography",
    "minerals_energy_industries": "Indian Geography", "protected_areas_parks": "Indian Geography",
    "agriculture_irrigation": "Indian Geography", "climate_monsoon": "Indian Geography",
    "world_continents_rivers_mountains": "World Geography", "world_straits_deserts_countries": "World Geography",
    "geomorphology_rocks": "Physical Geography", "astronomy_solar_system": "Physical Geography",
    "climatology_winds": "Physical Geography", "oceanography_currents": "Physical Geography",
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
