"""
core/practice/taxonomy_ontology.py
WP40: Dynamic BPSC Taxonomy Ontology, Hindi-English Transliteration Normalizer,
and 6-Boundary Disambiguation Feature Extractor (100% Zero-LLM / Zero-Network).
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
REGISTRY_DIR = REPO_ROOT / "data" / "registry"


# ---------------------------------------------------------------------------
# Hindi-English / BPSC Transliteration Normalizer
# ---------------------------------------------------------------------------

_TRANSLITERATION_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bart\.?\s*(\d+[a-z]?)", re.IGNORECASE), r"article \1"),
    (re.compile(r"\bpanchayati\b", re.IGNORECASE), "panchayat"),
    (re.compile(r"\bpanchayats\b", re.IGNORECASE), "panchayat"),
    (re.compile(r"\bmauryan\b", re.IGNORECASE), "maurya"),
    (re.compile(r"\bkuer\b", re.IGNORECASE), "kunwar"),
    (re.compile(r"\bpatliputra\b", re.IGNORECASE), "pataliputra"),
    (re.compile(r"\bmagadh\b", re.IGNORECASE), "magadha"),
    (re.compile(r"\bvaisali\b", re.IGNORECASE), "vaishali"),
    (re.compile(r"\bvikramasila\b", re.IGNORECASE), "vikramshila"),
    (re.compile(r"\bshershah\b", re.IGNORECASE), "sher shah"),
    (re.compile(r"\bnalanda\s+mahavihara\b", re.IGNORECASE), "nalanda"),
    (re.compile(r"\bchamparan\s+satyagraha\b", re.IGNORECASE), "champaran"),
    (re.compile(r"\btinkathia\b", re.IGNORECASE), "champaran tinkathia"),
    (re.compile(r"\bzilla\s+parishad\b", re.IGNORECASE), "zila parishad"),
    (re.compile(r"\bniti\s+ayog\b", re.IGNORECASE), "niti aayog"),
    (re.compile(r"\bsultanat\b", re.IGNORECASE), "sultanate"),
    (re.compile(r"\bmogul\b", re.IGNORECASE), "mughal"),
    (re.compile(r"\basoka\b", re.IGNORECASE), "ashoka"),
    (re.compile(r"\bchanakya\b", re.IGNORECASE), "kautilya"),
    (re.compile(r"\bvidhan\s+sabha\b", re.IGNORECASE), "legislative assembly"),
    (re.compile(r"\bvidhan\s+parishad\b", re.IGNORECASE), "legislative council"),
)

_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_STRIP_RE = re.compile(r"[^\w\s\-/%]")


def normalize_bpsc_text(text: str) -> str:
    """Normalize English/transliterated Hindi BPSC question text deterministically."""
    if not text:
        return ""
    out = str(text).strip().lower()
    for pat, repl in _TRANSLITERATION_PATTERNS:
        out = pat.sub(repl, out)
    out = _PUNCT_STRIP_RE.sub(" ", out)
    out = _WHITESPACE_RE.sub(" ", out).strip()
    return out


# ---------------------------------------------------------------------------
# Structured 6-Boundary Disambiguation Regex Rules
# ---------------------------------------------------------------------------

_BOUNDARY_PATTERNS: Dict[str, Tuple[re.Pattern[str], ...]] = {
    # 1. Bihar History vs Indian History
    "bihar_history": (
        re.compile(
            r"\b(kunwar singh|veer kunwar|jagdishpur|patna kalam|rajkumar shukla|"
            r"sahajanand saraswati|bihar kisan sabha|bihar socialist party|"
            r"jayaprakash narayan|hazaribagh jail|sri krishna sinha|anugrah narayan|"
            r"bakasht|tinkathia|champaran|patna university|bihar vidyapith|"
            r"santhal rebellion|birsa munda|tana bhagat|kol uprising|"
            r"maulana mazharul haque|sachchidananda sinha|rajendra prasad|"
            r"khudabaksh|golghar|sasaram|sher shah|nalanda|vikramshila|odantapuri|"
            r"bihar provincial|muzaffarpur bomb|khudiram bose|prafulla chaki)\b",
            re.IGNORECASE,
        ),
    ),
    "indian_history": (
        re.compile(
            r"\b(indus valley|harappan|mohenjodaro|lothal|kalibangan|dholavira|"
            r"rigveda|samaveda|yajurveda|atharvaveda|upanishad|"
            r"delhi sultanate|alauddin khalji|balban|iltutmish|tughlaq|lodi|"
            r"vijayanagara|krishnadevaraya|bahmani|shivaji|maratha|ashtapradhan|"
            r"akbar|babur|humayun|jahangir|shah jahan|aurangzeb|mansabdari|iqta|"
            r"bhakti|sufi|kabir|nanak|chishti|"
            r"dandi march|salt satyagraha|jallianwala bagh|rowlatt|"
            r"cabinet mission|cripps mission|simon commission|mountbatten|"
            r"bhagat singh|subhas chandra bose|azad hind|partition of bengal|"
            r"swadeshi movement|home rule league|lucknow pact|poonah? pact|poona pact)\b",
            re.IGNORECASE,
        ),
    ),
    # 2. Bihar Geography vs Indian/World Geography
    "bihar_geography": (
        re.compile(
            r"\b(kosi|gandak|burhi gandak|bagmati|kamla|mahananda|punpun|phalgu|"
            r"karmanasa|kiul|ajay river|valmiki tiger|kanwar lake|bhimbandh|"
            r"vikramshila dolphin|kaimur|rohtas plateau|someshwar|barabar|"
            r"rajgir hills|kharagpur hills|tal region|diara|terai of bihar|"
            r"bihar census|bihar literacy|bihar sex ratio|agro-climatic zone.*bihar|"
            r"pyrite.*rohtas|mica.*nawada|triveni canal|son canal)\b",
            re.IGNORECASE,
        ),
    ),
    "indian_world_geography": (
        re.compile(
            r"\b(western ghats|eastern ghats|nilgiri|satpura|vindhya|aravalli|"
            r"godavari|krishna river|kaveri|narmada|tapi|mahanadi|brahmaputra|"
            r"indus river|sutlej|jhelum|chenab|ravi|beas|"
            r"tropic of cancer|standard meridian|indian ocean|bay of bengal|arabian sea|"
            r"el nino|la nina|itcz|monsoon|koppen|black soil|laterite|regur|"
            r"strait of|suez canal|panama canal|andes|alps|rockies|urals|"
            r"sahara|atacama|kalahari|gobi|tundra|taiga|savanna|"
            r"ocean current|gulf stream|kuroshio|humboldt|plate tectonics|"
            r"latitude|longitude|equinox|solstice|troposphere|stratosphere)\b",
            re.IGNORECASE,
        ),
    ),
    # 3. Static Economy vs CA Budget/Survey
    "static_economy": (
        re.compile(
            r"\b(gdp|gnp|nnp|ndp|repo rate|reverse repo|cash reserve ratio|crr|"
            r"statutory liquidity ratio|slr|bank rate|open market operation|"
            r"monetary policy committee|lorenz curve|gini coefficient|phillips curve|"
            r"price elasticity|stagflation|deflation|hyperinflation|"
            r"fiscal deficit|primary deficit|revenue deficit|"
            r"five year plan|mahalanobis|bombay plan|gandhian plan|"
            r"bretton woods|world bank|imf|wto|gatt|nabard|sidbi|sebi|exim bank|"
            r"disguised unemployment|structural unemployment|frictional unemployment)\b",
            re.IGNORECASE,
        ),
    ),
    "ca_budget_survey": (
        re.compile(
            r"\b(union budget|interim budget|economic survey|bihar budget|"
            r"bihar economic survey|fiscal deficit target|capex allocation|"
            r"lakh crore|y-o-y|growth projection|budget estimate|revised estimate|"
            r"2024-25|2025-26|2026-27|2023-24)\b",
            re.IGNORECASE,
        ),
    ),
    # 4. Polity Articles/Bodies vs CA Appointments/Bills
    "static_polity": (
        re.compile(
            r"\b(article\s+\d+[a-z]?|schedule\s+\d+|fundamental rights|fundamental duties|"
            r"directive principles|dpsp|writ|habeas corpus|mandamus|certiorari|"
            r"quo warranto|prohibition|panchayat raj|73rd amendment|74th amendment|"
            r"42nd amendment|44th amendment|86th amendment|101st amendment|"
            r"sarkaria commission|punchhi commission|finance commission|"
            r"election commission|comptroller and auditor general|cag|upsc|"
            r"inter-state council|anti-defection|tenth schedule|money bill|"
            r"ordinance making|president rule|emergency provision|basic structure)\b",
            re.IGNORECASE,
        ),
    ),
    "ca_polity": (
        re.compile(
            r"\b(newly appointed|appointed as|sworn in|took oath|"
            r"chief justice of india|chief election commissioner|"
            r"amendment bill 202\d|act 202\d|nari shakti vandan|106th amendment|"
            r"bharatiya nyaya sanhita|bharatiya nagarik suraksha|bharatiya sakshya|"
            r"one nation one election|waqf.*bill)\b",
            re.IGNORECASE,
        ),
    ),
    # 5. Science vs CA Space/Defence/Tech
    "static_science": (
        re.compile(
            r"\b(si unit|ohm|newton|joule|watt|pascal|hertz|decibel|ampere|volt|"
            r"concave|convex|refraction|diffraction|dispersion|total internal reflection|"
            r"ph value|periodic table|atomic number|isotope|isobar|radioactivity|"
            r"acid|alkali|polymer|bakelite|nylon|pvc|teflon|vulcanization|"
            r"vitamin|deficiency|scurvy|beriberi|rickets|pellagra|goitre|"
            r"mitochondria|chloroplast|ribosome|lysosome|photosynthesis|"
            r"hemoglobin|insulin|thyroxine|adrenaline|enzyme|xylem|phloem|"
            r"malaria|tuberculosis|cholera|typhoid|hepatitis|protozoa|bacteria|virus)\b",
            re.IGNORECASE,
        ),
    ),
    "ca_space_defence_tech": (
        re.compile(
            r"\b(chandrayaan|aditya-l1|gaganyaan|mangalyaan|nisar|spadex|"
            r"isro.*202\d|drdo.*202\d|pslv-c|gslv|lvm3|sslv|"
            r"agni-?v|agni-?5|brahmos|pralay|pinaka|tejas|ins vikrant|"
            r"military exercise|yudh abhyas|malabar exercise|surya kiran|dharma guardian|"
            r"generative ai|large language model|chatgpt|openai|gemini ai|"
            r"quantum computer|nobel prize.*202\d)\b",
            re.IGNORECASE,
        ),
    ),
    # 6. Mental Ability / Quant
    "mental_ability": (
        re.compile(
            r"\b(missing number|next term|number series|letter series|coding-decoding|"
            r"coded as|written as|blood relation|pointing to a|brother of|sister of|"
            r"directions|walks.*km|turns left|turns right|syllogism|venn diagram|"
            r"compound interest|simple interest|profit and loss|cost price|selling price|"
            r"ratio and proportion|average of|percentage|time and work|"
            r"pipes and cisterns|boats and streams|speed.*distance|train.*crosses|"
            r"permutation|combination|probability|dice|coins|clock|calendar|"
            r"area of|volume of|perimeter of|circumference|triangle|rectangle|cylinder|cone|sphere|"
            r"find the value of|solve for x|quadratic equation|arithmetic progression|geometric progression)\b",
            re.IGNORECASE,
        ),
    ),
}

# Numeric / symbol cue for Mental Ability
_MATH_SYMBOL_RE = re.compile(r"(\d+\s*[\+\-\*/=\^%]\s*\d+)|(\b\d+\s*,\s*\d+\s*,\s*\d+\s*,)")
_RECENT_YEAR_RE = re.compile(r"\b(202[4-7])\b")
_STALE_YEAR_RE = re.compile(r"\b(201[5-9]|202[0-3])\b")


@dataclass(frozen=True)
class SubjectInfo:
    subject_id: str
    subject_name: str
    is_ca_bucket: bool
    description: str


@dataclass(frozen=True)
class UnitInfo:
    unit_id: str
    subject_id: str
    unit_name: str
    keywords_positive: Tuple[str, ...]
    keywords_negative: Tuple[str, ...]
    canonical_entities: Tuple[str, ...]
    description: str


@dataclass(frozen=True)
class SubtopicInfo:
    subtopic_id: str
    unit_id: str
    subject_id: str
    subtopic_name: str
    keywords_positive: Tuple[str, ...]
    canonical_entities: Tuple[str, ...]


def _split_semicolons(raw: str) -> Tuple[str, ...]:
    if not raw:
        return ()
    return tuple(p.strip().lower() for p in str(raw).split(";") if p.strip())


class TaxonomyOntology:
    """Dynamic registry-backed BPSC taxonomy ontology and disambiguation engine."""

    def __init__(self, registry_dir: Optional[Path] = None) -> None:
        self.registry_dir = Path(registry_dir) if registry_dir else REGISTRY_DIR
        self.subjects: Dict[str, SubjectInfo] = {}
        self.units: Dict[str, UnitInfo] = {}
        self.subtopics: Dict[str, SubtopicInfo] = {}

        self._subject_to_units: Dict[str, List[str]] = {}
        self._unit_to_subtopics: Dict[str, List[str]] = {}
        self._valid_triples: Set[Tuple[str, str, str]] = set()

        self.bihar_districts: Set[str] = set()
        self.bihar_dimension_cues: Dict[str, Set[str]] = {}
        self.ca_lexicons: Dict[str, List[str]] = {}

        self._load_registry()

    def _load_registry(self) -> None:
        # 1. Subjects (8)
        with (self.registry_dir / "subject_registry.csv").open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                sid = row["subject_id"].strip()
                self.subjects[sid] = SubjectInfo(
                    subject_id=sid,
                    subject_name=row["subject_name"].strip(),
                    is_ca_bucket=str(row.get("is_ca_bucket", "")).strip().lower() == "true",
                    description=row.get("description", "").strip(),
                )
                self._subject_to_units[sid] = []

        # 2. Units (43)
        with (self.registry_dir / "unit_registry.csv").open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                uid = row["unit_id"].strip()
                sid = row["subject_id"].strip()
                self.units[uid] = UnitInfo(
                    unit_id=uid,
                    subject_id=sid,
                    unit_name=row["unit_name"].strip(),
                    keywords_positive=_split_semicolons(row.get("keywords_positive", "")),
                    keywords_negative=_split_semicolons(row.get("keywords_negative", "")),
                    canonical_entities=_split_semicolons(row.get("canonical_entities", "")),
                    description=row.get("description", "").strip(),
                )
                self._subject_to_units.setdefault(sid, []).append(uid)
                self._unit_to_subtopics[uid] = []

        # 3. Subtopics (134)
        with (self.registry_dir / "subtopic_registry.csv").open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                stid = row["subtopic_id"].strip()
                uid = row["unit_id"].strip()
                sid = row["subject_id"].strip()
                self.subtopics[stid] = SubtopicInfo(
                    subtopic_id=stid,
                    unit_id=uid,
                    subject_id=sid,
                    subtopic_name=row["subtopic_name"].strip(),
                    keywords_positive=_split_semicolons(row.get("keywords_positive", "")),
                    canonical_entities=_split_semicolons(row.get("canonical_entities", "")),
                )
                self._unit_to_subtopics.setdefault(uid, []).append(stid)
                self._valid_triples.add((sid, uid, stid))

        # 4. Bihar Gazetteer
        gaz_path = self.registry_dir / "bihar_gazetteer.yaml"
        if gaz_path.exists():
            gaz = yaml.safe_load(gaz_path.read_text(encoding="utf-8")) or {}
            self.bihar_districts = {str(d).strip().lower() for d in gaz.get("districts_38", []) if d}
            for dim_key, items in (gaz.get("dimensions") or {}).items():
                if isinstance(items, list):
                    self.bihar_dimension_cues[dim_key] = {str(x).strip().lower() for x in items if x}

        # 5. CA Lexicons
        ca_path = self.registry_dir / "ca_lexicons.yaml"
        if ca_path.exists():
            ca_data = yaml.safe_load(ca_path.read_text(encoding="utf-8")) or {}
            for k, v in ca_data.items():
                if isinstance(v, list):
                    self.ca_lexicons[k] = [str(x).strip().lower() for x in v if x]

    # -----------------------------------------------------------------------
    # Registry Validation & Hierarchy Accessors
    # -----------------------------------------------------------------------

    def validate_triple(self, subject_id: str, unit_id: str, subtopic_id: str) -> bool:
        """Return True iff (subject_id, unit_id, subtopic_id) is a valid registry triple."""
        return (subject_id, unit_id, subtopic_id) in self._valid_triples

    def get_valid_units(self, subject_id: str) -> List[str]:
        """Return ordered list of valid unit_ids for a given subject_id."""
        return list(self._subject_to_units.get(subject_id, ()))

    def get_valid_subtopics(self, unit_id: str) -> List[str]:
        """Return ordered list of valid subtopic_ids for a given unit_id."""
        return list(self._unit_to_subtopics.get(unit_id, ()))

    def get_subject_for_unit(self, unit_id: str) -> Optional[str]:
        info = self.units.get(unit_id)
        return info.subject_id if info else None

    def get_unit_for_subtopic(self, subtopic_id: str) -> Optional[str]:
        info = self.subtopics.get(subtopic_id)
        return info.unit_id if info else None

    def all_subjects(self) -> List[str]:
        return list(self.subjects.keys())

    def all_units(self) -> List[str]:
        return list(self.units.keys())

    def all_subtopics(self) -> List[str]:
        return list(self.subtopics.keys())

    # -----------------------------------------------------------------------
    # Bihar Gazetteer & 6-Boundary Disambiguation Features
    # -----------------------------------------------------------------------

    def has_bihar_gazetteer_hit(self, text: str) -> Tuple[bool, List[str]]:
        """Check whether normalized text hits Bihar districts or gazetteer dimensions."""
        norm = normalize_bpsc_text(text)
        hits: List[str] = []
        for dist in self.bihar_districts:
            if re.search(rf"\b{re.escape(dist)}\b", norm):
                hits.append(f"district:{dist}")
                break
        for dim_name, cues in self.bihar_dimension_cues.items():
            for cue in cues:
                if len(cue) >= 4 and re.search(rf"\b{re.escape(cue)}\b", norm):
                    hits.append(f"dim:{dim_name}:{cue}")
                    break
        return bool(hits), hits

    def extract_ontology_features(self, text: str, options_text: str = "") -> Dict[str, float]:
        """Extract deterministic numeric ontology & 6-boundary disambiguation features."""
        combined_raw = f"{text} {options_text}".strip()
        norm = normalize_bpsc_text(combined_raw)
        feats: Dict[str, float] = {}

        for boundary_name, patterns in _BOUNDARY_PATTERNS.items():
            hits = 0
            for pat in patterns:
                hits += len(pat.findall(norm))
            feats[f"flag_{boundary_name}"] = float(min(hits, 5))

        feats["flag_math_symbol"] = 1.0 if _MATH_SYMBOL_RE.search(combined_raw) else 0.0
        feats["flag_recent_year_2024_2027"] = 1.0 if _RECENT_YEAR_RE.search(combined_raw) else 0.0
        feats["flag_stale_year_2015_2023"] = 1.0 if _STALE_YEAR_RE.search(combined_raw) else 0.0

        has_bihar, _ = self.has_bihar_gazetteer_hit(combined_raw)
        feats["flag_bihar_gazetteer"] = 1.0 if has_bihar else 0.0

        # CA relative news cues
        rel_cues = self.ca_lexicons.get("relative_news_cues", [])
        feats["flag_ca_relative_cue"] = 1.0 if any(c in norm for c in rel_cues) else 0.0

        # Subject keyword match density (normalized count across all units in each subject)
        for sid in self.subjects:
            score = 0.0
            for uid in self._subject_to_units.get(sid, []):
                uinfo = self.units[uid]
                for kw in uinfo.keywords_positive:
                    if kw and kw in norm:
                        score += 1.0
                for ent in uinfo.canonical_entities:
                    if ent and ent in norm:
                        score += 1.5
            feats[f"kw_density_{sid.lower()}"] = min(score, 10.0)

        return feats

    def detect_ontology_conflicts(
        self,
        subject_id: str,
        unit_id: str,
        subtopic_id: str,
        text: str,
        options_text: str = "",
    ) -> List[str]:
        """Detect structural or 6-boundary semantic conflicts for a predicted triple."""
        conflicts: List[str] = []
        if not self.validate_triple(subject_id, unit_id, subtopic_id):
            conflicts.append("INVALID_REGISTRY_TRIPLE")

        feats = self.extract_ontology_features(text, options_text)

        # Boundary 1: Bihar History vs Indian History
        if subject_id == "HISTORY" and feats["flag_bihar_history"] > 0 and feats["flag_indian_history"] == 0:
            conflicts.append("BIHAR_HISTORY_IN_INDIAN_HISTORY")

        # Boundary 2: Bihar Geo vs Indian/World Geo
        if subject_id == "GEOGRAPHY" and feats["flag_bihar_geography"] > 0 and feats["flag_indian_world_geography"] == 0:
            conflicts.append("BIHAR_GEO_IN_INDIAN_WORLD_GEO")

        # Boundary 3: Static Economy vs CA Budget/Survey
        if subject_id == "ECONOMY" and feats["flag_ca_budget_survey"] > 0 and feats["flag_static_economy"] == 0:
            conflicts.append("CA_BUDGET_SURVEY_IN_STATIC_ECONOMY")

        # Boundary 4: Polity vs CA Appointments/Bills
        if subject_id == "POLITY" and feats["flag_ca_polity"] > 0 and feats["flag_static_polity"] == 0:
            conflicts.append("CA_POLITY_IN_STATIC_POLITY")

        # Boundary 5: Science vs CA Space/Defence/Tech
        if subject_id == "SCIENCE" and feats["flag_ca_space_defence_tech"] > 0 and feats["flag_static_science"] == 0:
            conflicts.append("CA_TECH_IN_STATIC_SCIENCE")

        # Boundary 6: Mental Ability
        if subject_id != "MENTAL_ABILITY" and (
            feats["flag_mental_ability"] >= 2.0 or (feats["flag_mental_ability"] >= 1.0 and feats["flag_math_symbol"] > 0)
        ):
            conflicts.append("MENTAL_ABILITY_MISMATCH")

        return conflicts


@lru_cache(maxsize=2)
def get_ontology(registry_dir: Optional[str] = None) -> TaxonomyOntology:
    """Cached singleton accessor for TaxonomyOntology."""
    return TaxonomyOntology(Path(registry_dir) if registry_dir else None)


def validate_triple(subject_id: str, unit_id: str, subtopic_id: str) -> bool:
    return get_ontology().validate_triple(subject_id, unit_id, subtopic_id)


def get_valid_units(subject_id: str) -> List[str]:
    return get_ontology().get_valid_units(subject_id)


def get_valid_subtopics(unit_id: str) -> List[str]:
    return get_ontology().get_valid_subtopics(unit_id)
