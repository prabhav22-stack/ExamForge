"""
core/classification/ca_detector.py
Exam-Date-Anchored 6-Signal Zero-LLM Current Affairs & Temporal-Lag Engine.
Every temporality classification is computed strictly relative to the paper's exam_date
(exam_year, exam_month), NEVER relative to today's calendar year.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from core.classification.text_cleaner import normalize_text


MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

YEAR_RE = re.compile(r"\b(1[0-9]{3}|20[0-2][0-9])\b")
FISCAL_YEAR_RE = re.compile(r"\b(20\d{2})\s*[-–/]\s*(?:20)?(\d{2})\b")
MONTH_YEAR_RE = re.compile(
    r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t|tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s*,?\s*(20\d{2})\b",
    re.I,
)
QUANT_RE = re.compile(
    r"(?:complete the series|find the missing|next term|missing number|wrong number in the series|"
    r"in a certain code|coded as|simple interest|compound interest|per annum|selling price|cost price|"
    r"marked price|profit\s*(?:percent|%)|percentage (?:increase|decrease)|ratio of|in the ratio|"
    r"time and work|days to complete|pipes and cisterns|fills a tank|train .* passes|km/hr|m/sec|"
    r"upstream|downstream|present age|years ago|mixture|alligation|partnership|"
    r"solve for\s+[xy]|find the value of|if x\s*[\+\-\*/=]|quadratic|roots of the equation|"
    r"arithmetic progression|geometric progression|sum of first \d+|lcm|hcf|remainder when divided|"
    r"area of (?:a|the) (?:circle|triangle|rectangle|square|trapezium|rhombus)|perimeter|volume of|"
    r"how many ways|probability that|permutation|combination|venn diagram|blood relation|"
    r"point(?:ing)? to a|walks \d+\s*(?:m|km)|facing (?:north|south|east|west)|angle between the hands|"
    r"day of the week|odd one out|circular table|syllogism|conclusions follow)",
    re.I,
)

STATIC_ORIGIN_CONTEXT_RE = re.compile(
    r"\b(?:launched\s+in|established\s+in|founded\s+in|started\s+in|introduced\s+in|"
    r"enacted\s+in|passed\s+in|adopted\s+in|set\s+up\s+in|created\s+in|formed\s+in|"
    r"since|census|base\s+year|constitutional\s+amendment|act\s+of)\b",
    re.I,
)


def extract_temporal_lag(text: str, exam_date: str) -> Dict[str, Any]:
    """
    Signal 1: Parses explicit years, fiscal years, and Month-Year mentions and
    computes lag strictly relative to exam_date (YYYY-MM-DD), excluding origin/static years.
    """
    ey, em, _ = (int(x) for x in str(exam_date).split("-"))
    text_low = normalize_text(text).lower()

    # Tuple: (ref_year, ref_month_or_None, raw_str, is_origin_static)
    candidate_events: List[Tuple[int, Optional[int], str, bool]] = []
    consumed_spans: List[Tuple[int, int]] = []

    for m in MONTH_YEAR_RE.finditer(text_low):
        mon = MONTH_MAP[m.group(1).lower()]
        yr = int(m.group(2))
        if yr <= ey + 1:
            candidate_events.append((yr, mon, m.group(0), False))
            consumed_spans.append(m.span())

    for m in FISCAL_YEAR_RE.finditer(text_low):
        y1 = int(m.group(1))
        window = text_low[max(0, m.start() - 30) : min(len(text_low), m.end() + 30)]
        if y1 == 2011 and ("base" in window or "census" in window):
            continue
        if y1 <= ey + 1:
            # Anchor fiscal year YYYY-YY to February (Union/Bihar Budget cycle) of starting year y1
            candidate_events.append((y1, 2, m.group(0), False))
            consumed_spans.append(m.span())

    for m in YEAR_RE.finditer(text_low):
        if any(s <= m.start() and m.end() <= e for s, e in consumed_spans):
            continue
        yr = int(m.group(1))
        pre_window = text_low[max(0, m.start() - 35) : m.end()]
        full_window = text_low[max(0, m.start() - 35) : min(len(text_low), m.end() + 35)]
        if yr == 2011 and ("census" in full_window or "base year" in full_window or "population" in full_window):
            continue
        if yr < 2000 or yr > ey + 1:
            continue
        is_origin = bool(STATIC_ORIGIN_CONTEXT_RE.search(pre_window)) and (ey - yr > 2)
        if is_origin:
            continue
        candidate_events.append((yr, None, m.group(0), False))

    all_raw_years = [int(m.group(1)) for m in YEAR_RE.finditer(text_low)]
    all_old_years = bool(all_raw_years) and all(yr <= ey - 4 for yr in all_raw_years)

    # Filter strictly to candidate event years <= exam_year (plus +1 forward fiscal/budget targets)
    valid_events = [(yr, mon, raw) for yr, mon, raw, is_orig in candidate_events if not is_orig]
    if not valid_events:
        return {
            "signal_recent_year": False,
            "all_old_years": all_old_years,
            "event_year_referenced": None,
            "ca_lag_months": None,
            "matched_dates": [],
        }

    # Select max(y <= exam_year); fall back to earliest +1 forward year if no y <= exam_year exists
    le_exam = [ev for ev in valid_events if ev[0] <= ey]
    if le_exam:
        # Maximize (year, month or 6) -> shortest realistic recency lag among mentioned years <= exam_year
        best_yr, best_mon, best_raw = max(le_exam, key=lambda ev: (ev[0], ev[1] if ev[1] is not None else 6))
    else:
        best_yr, best_mon, best_raw = min(valid_events, key=lambda ev: (ev[0], ev[1] if ev[1] is not None else 6))

    ref_m = best_mon if best_mon is not None else (3 if best_yr == ey and em <= 6 else min(em, 6) if best_yr == ey else 6)
    lag_months = (ey - best_yr) * 12 + (em - ref_m)
    is_recent = (-12 <= lag_months <= 20)

    if is_recent:
        return {
            "signal_recent_year": True,
            "all_old_years": False if best_yr >= ey - 2 else all_old_years,
            "event_year_referenced": int(best_yr),
            "ca_lag_months": max(0, int(lag_months)),
            "matched_dates": [r[2] for r in valid_events],
        }

    return {
        "signal_recent_year": False,
        "all_old_years": all_old_years,
        "event_year_referenced": int(best_yr),
        "ca_lag_months": None,
        "matched_dates": [r[2] for r in valid_events],
    }


class CurrentAffairsDetector:
    """Implements the 6-signal zero-LLM exam-date-anchored CA detection engine."""

    def __init__(self, ca_lexicons: Dict[str, Any]):
        self.lex = ca_lexicons or {}
        self.news_cues = [str(x).lower() for x in self.lex.get("relative_news_cues", [])]
        self.yearless_ca_cues = [str(x).lower() for x in self.lex.get("yearless_ca_cues", [])]
        self.budget_cues = [str(x).lower() for x in self.lex.get("budget_survey_cues", [])]
        self.contemp_anchors = [str(x).lower() for x in self.lex.get("contemporary_static_anchors", [])]
        veto = self.lex.get("static_veto_guards", {})
        self.sci_veto = [str(x).lower() for x in veto.get("science_textbook_cues", [])]
        self.eco_veto = [str(x).lower() for x in veto.get("economy_static_theory_cues", [])]
        self.hist_veto = [str(x).lower() for x in veto.get("historical_entity_cues", [])]
        self.anniv_cues = [str(x).lower() for x in veto.get("static_modern_override_anniversary_cues", [])]
        self.beat_gazetteers: Dict[str, List[str]] = {
            k: [str(v).lower() for v in vals]
            for k, vals in (self.lex.get("ca_beat_gazetteers", {}) or {}).items()
        }

    @staticmethod
    def _match_cues(text_low: str, cues: List[str]) -> List[str]:
        hits = []
        for cue in cues:
            if re.search(rf"(?<!\w){re.escape(cue)}(?!\w)", text_low):
                hits.append(cue)
        return hits

    def _select_ca_beat(self, text_low: str) -> Tuple[str, bool]:
        extra_beats = {
            "CA_SCI_SPACE_DEFENCE": ["chatgpt", "gpt", "humanoid robot", "tesla", "ai summit", "action summit", "rafale", "akashteer", "lunar trailblazer", "missile"],
            "CA_AWARDS_SPORTS": ["french open", "grand prix", "winter olympics", "olympics", "paralympics", "eurovision", "empowerment award", "world cup"],
            "CA_SUMMITS_INTL": ["cop28", "climate conference", "baku", "quadrilateral", "summit"],
            "CA_INDICES_REPORTS": ["foreign exchange reserves", "export", "import", "market capitalization", "manufacturing of mobile", "top trading partner"],
            "CA_ENV_CONSERVATION": ["net metering", "solar"],
            "CA_APPOINTMENTS_PERSONS": ["chief minister", "proclaimed", "mayor", "chairperson", "shooter", "elected"],
        }
        scores: Dict[str, int] = {}
        for beat_id, kw_list in self.beat_gazetteers.items():
            combined_kws = kw_list + extra_beats.get(beat_id, [])
            hits = self._match_cues(text_low, combined_kws)
            if hits:
                scores[beat_id] = len(hits)
        if not scores:
            return "CA_BOOKS_DAYS_MISC", False
        # Tie-breaker favors specific domain beats cleanly over generic schemes/misc
        priority = [
            "CA_BUDGET_SURVEY",
            "CA_BIHAR_STATE",
            "CA_SCI_SPACE_DEFENCE",
            "CA_ENV_CONSERVATION",
            "CA_AWARDS_SPORTS",
            "CA_SUMMITS_INTL",
            "CA_INDICES_REPORTS",
            "CA_APPOINTMENTS_PERSONS",
            "CA_NATIONAL_SCHEMES",
            "CA_BOOKS_DAYS_MISC",
        ]
        best_beat = max(scores.keys(), key=lambda b: (scores[b], -priority.index(b) if b in priority else -99))
        return best_beat, True

    def detect(
        self,
        question_text: str,
        option_a: str,
        option_b: str,
        option_c: str,
        option_d: str,
        exam_date: str,
    ) -> Dict[str, Any]:
        stem_low = normalize_text(question_text).lower()
        full_low = normalize_text(f"{question_text} {option_a} {option_b} {option_c} {option_d}").lower()
        # Normalize OCR-spaced space mission tokens before cue matching
        stem_low = re.sub(r"\baditya\s*l\s*[-–]?\s*1\b", "aditya-l1", stem_low)
        full_low = re.sub(r"\baditya\s*l\s*[-–]?\s*1\b", "aditya-l1", full_low)

        # Signal 1: Explicit temporal proximity anchored to exam_date
        sig1 = extract_temporal_lag(full_low, exam_date)

        # Signal 2: Relative news cues & curated yearless contemporary cues (WP21 widened dateless CA)
        news_hits = self._match_cues(stem_low, self.news_cues)
        # Guard against Physics/Geography "current" false positives (AC current, electric current, current density, ocean/El Nino current)
        if "current" in news_hits and re.search(
            r"\b(?:ac\s+current|dc\s+current|electric\s+current|current\s+density|short\s+circuit|alternating\s+current|direct\s+current|"
            r"el\s*ni[nñ]o\s+current|ocean\s+current|warm\s+current|cold\s+current|labrador\s+current|gulf\s+stream)\b",
            full_low,
        ):
            news_hits = [h for h in news_hits if h != "current"]
        yearless_hits = self._match_cues(full_low, self.yearless_ca_cues)
        wp21_dateless_re = re.compile(
            r"\b(?:who\s+(?:is|was)\s+(?:the\s+)?(?:present|current|new)\s+(?:head|chairman|chairperson|director|chief|president|pm|prime\s+minister|governor|ceo)|"
            r"recently\s+(?:conserved|launched|won|inaugurated|hosted|appointed|awarded|released|discovered|commissioned|inducted)|"
            r"has\s+been\s+awarded|selected\s+for|india'?s\s+rank\s+in|topped\s+the|host\s+country\s+of|brand\s+ambassador\s+of|"
            r"flagship\s+scheme|operation\s+(?:maga|my\s+saheli|prahar|sindoor|ganga|kaveri|ajay|dost)|"
            r"quadrilateral\s+security\s+dialogue|fit\s+india\s+movement|eurovision\s+song|lunar\s+trailblazer|akashteer|"
            r"rafale\s+fighter|anti-radiation\s+missile|first\s+nuclear\s+power\s+plant|classical\s+language|"
            r"nobel\s+prize|booker\s+prize|padma\s+(?:vibhushan|bhushan|shri)|bharat\s+ratna|gi\s+tag|ramsar\s+site|"
            r"vande\s+bharat|chandrayaan|aditya-l1|gaganyaan|mission\s+daksh)\b",
            re.I,
        )
        wp21_dateless_hit = bool(wp21_dateless_re.search(full_low))
        sig2 = bool(news_hits or yearless_hits or wp21_dateless_hit)

        # Signal 3: Budget / Economic Survey / Macro-Report detector (WP21 dateless fiscal/survey)
        budget_hits = self._match_cues(full_low, self.budget_cues)
        sig3_budget = bool(budget_hits) and not sig1["all_old_years"] and (
            sig1["signal_recent_year"]
            or any(w in full_low for w in ["percent", "%", "crore", "lakh", "rank", "deficit", "target", "allocation", "gva", "gsdp", "gdp", "top trading partner", "exports", "imports"])
            or any(b in full_low for b in [
                "union budget", "bihar budget", "economic survey", "saat nischay",
                "swachh survekshan", "isfr", "global hunger", "human development",
                "plfs", "periodic labour force", "nfhs", "national family health",
                "niti aayog", "sdg", "bare necessities index", "green budget",
                "net state domestic product", "startup policy", "fiscal deficit",
            ])
        )

        # Signal 4: Static Veto Guards
        is_quant = bool(QUANT_RE.search(stem_low))
        sci_hits = self._match_cues(full_low, self.sci_veto)
        if re.search(r"\b(?:ac\s+current|electric\s+current|current\s+density|short\s+circuit|focal\s+distance|plane\s+mirror)\b", full_low):
            sci_hits = sci_hits + ["physics_textbook"]
        eco_hits = self._match_cues(full_low, self.eco_veto)
        hist_hits = self._match_cues(full_low, self.hist_veto)
        anniv_hits = self._match_cues(full_low, self.anniv_cues)
        contemp_anchor_hits = self._match_cues(full_low, self.contemp_anchors)

        # WP24.2: Timeless Definition Veto (static definitional framing without recent year or budget/recency anchor)
        timeless_def_re = re.compile(
            r"\b(?:implies\s+that|is\s+defined\s+as|refers\s+to|means\b|is\s+known\s+as|seen\s+in\s+the\s+news\s+in\s+the\s+context\s+of)\b",
            re.I,
        )
        explicit_temporal_re = re.compile(
            r"\b(?:recently|union\s+budget\s+202\d|bihar\s+budget\s+202\d|economic\s+survey\s+202\d)\b",
            re.I,
        )
        is_timeless_def = bool(timeless_def_re.search(stem_low)) and not sig1["signal_recent_year"] and not explicit_temporal_re.search(full_low)

        veto_reasons: List[str] = []
        if is_quant:
            veto_reasons.append("QUANT_REASONING")
        if sci_hits and not sig1["signal_recent_year"] and not any(k in full_low for k in ["isro", "nasa", "mission", "nobel", "launched", "rafale", "akashteer", "trailblazer"]):
            veto_reasons.append("SCIENCE_TEXTBOOK")
        if (eco_hits or is_timeless_def) and not sig1["signal_recent_year"] and not sig3_budget and not yearless_hits and not wp21_dateless_hit:
            veto_reasons.append("ECONOMY_STATIC_THEORY")
        if is_timeless_def and "ECONOMY_STATIC_THEORY" not in veto_reasons:
            veto_reasons.append("TIMELESS_DEFINITION")
        if hist_hits and not (sig1["signal_recent_year"] and anniv_hits) and not wp21_dateless_hit:
            veto_reasons.append("HISTORICAL_ENTITY")
        if sig1["all_old_years"] and not sig2 and not sig3_budget:
            veto_reasons.append("ALL_OLD_YEARS")

        veto_static = bool(veto_reasons)

        # Signal 5: CA beat gazetteer
        ca_beat, ca_beat_matched = self._select_ca_beat(full_low)

        # Signal 6: Deterministic decision score & temporality_class
        ca_score = 0.0
        if sig1["signal_recent_year"]:
            ca_score += 0.55
        if news_hits:
            ca_score += 0.40
        if yearless_hits or wp21_dateless_hit:
            ca_score += 0.48
        if sig3_budget:
            ca_score += 0.65
        if ca_beat_matched and ca_beat != "CA_BOOKS_DAYS_MISC" and (sig1["signal_recent_year"] or sig2):
            ca_score += 0.20
        if veto_static:
            ca_score -= 0.70

        # Real ambiguity conflict only when temporal/news CA signals directly collide with Science/Historical vetoes
        hard_veto_conflict = bool({"SCIENCE_TEXTBOOK", "HISTORICAL_ENTITY"} & set(veto_reasons))
        conflict_flag = bool((sig1["signal_recent_year"] or bool(news_hits)) and hard_veto_conflict)

        if sig3_budget and not is_quant and "HISTORICAL_ENTITY" not in veto_reasons and "ECONOMY_STATIC_THEORY" not in veto_reasons and "TIMELESS_DEFINITION" not in veto_reasons:
            is_ca = True
            temporality_class = "BUDGET_SURVEY_DATA"
        elif veto_static:
            is_ca = False
            temporality_class = (
                "CONTEMPORARY_STATIC_LINK"
                if (sig1["signal_recent_year"] or bool(contemp_anchor_hits))
                else "PURE_STATIC"
            )
        elif ca_score >= 0.45:
            is_ca = True
            temporality_class = "PURE_CURRENT_AFFAIRS"
        elif sig2 or sig1["signal_recent_year"]:
            is_ca = True
            temporality_class = "PURE_CURRENT_AFFAIRS"
        else:
            is_ca = False
            temporality_class = "CONTEMPORARY_STATIC_LINK" if contemp_anchor_hits else "PURE_STATIC"

        return {
            "is_current_affairs": bool(is_ca),
            "temporality_class": temporality_class,
            "ca_beat_unit_id": ca_beat if is_ca else None,
            "ca_beat_matched": bool(ca_beat_matched) if is_ca else False,
            "ca_decision_score": round(ca_score, 4),
            "event_year_referenced": sig1["event_year_referenced"],
            "ca_lag_months": sig1["ca_lag_months"],
            "signal_recent_year": sig1["signal_recent_year"],
            "signal_news_cues": news_hits + yearless_hits,
            "signal_budget_cues": budget_hits,
            "veto_reasons": veto_reasons,
            "ca_rule_conflict": conflict_flag,
        }


def write_ca_audit_report(df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    active = df[~df["is_deleted"].astype(bool)].copy()
    total = len(active)
    ca_df = active[active["is_current_affairs"].astype(bool)]
    t_counts = active["temporality_class"].value_counts().to_dict()
    conflicts = int(active["ca_rule_conflict"].astype(bool).sum()) if "ca_rule_conflict" in active.columns else 0

    lines = [
        "# ExamForge Zero-LLM Current Affairs Audit Report",
        "",
        f"- **Active Questions Audited:** {total}",
        f"- **Current Affairs Flagged (`is_current_affairs=True`):** {len(ca_df)} ({(len(ca_df)/max(1,total))*100:.2f}%)",
        f"- **Rule Conflict Flags (`ca_rule_conflict=True`):** {conflicts}",
        "",
        "## Temporality Class Breakdown",
        "| Temporality Class | Count | Share (%) |",
        "|---|---:|---:|",
    ]
    for cls_name, cnt in sorted(t_counts.items()):
        lines.append(f"| `{cls_name}` | {cnt} | {(cnt/max(1,total))*100:.2f}% |")

    lines.extend([
        "",
        "## Per-Paper Current Affairs Share",
        "| Exam Cycle | Exam Date | Active Qs | CA Count | CA Share (%) |",
        "|---|---|---:|---:|---:|",
    ])
    for (cycle, edate), grp in active.groupby(["exam_cycle", "exam_date"], sort=False):
        c_cnt = int(grp["is_current_affairs"].astype(bool).sum())
        lines.append(f"| `{cycle}` | {edate} | {len(grp)} | {c_cnt} | {(c_cnt/max(1,len(grp)))*100:.1f}% |")

    # Top-15 Longest CA Lag Items for auditability
    lag_df = ca_df.dropna(subset=["ca_lag_months"]).copy()
    if not lag_df.empty:
        lag_df["ca_lag_months"] = pd.to_numeric(lag_df["ca_lag_months"], errors="coerce")
        top_lags = lag_df.sort_values("ca_lag_months", ascending=False).head(15)
        lines.extend([
            "",
            "## Top-15 Longest-Lag Current Affairs Items",
            "| Exam Cycle | Q# | Exam Date | Ref Year | Lag (Months) | Question Stem |",
            "|---|---:|---|---:|---:|---|",
        ])
        for _, r in top_lags.iterrows():
            stem_clip = str(r.get("question_text", "")).replace("|", " ").replace("\n", " ")[:90]
            ref_yr = int(r["event_year_referenced"]) if pd.notna(r.get("event_year_referenced")) else "-"
            lines.append(
                f"| `{r['exam_cycle']}` | {int(r['q_num'])} | {r['exam_date']} | {ref_yr} | {int(r['ca_lag_months'])} | {stem_clip} |"
            )

    out_path.write_text("\n".join(lines), encoding="utf-8")
