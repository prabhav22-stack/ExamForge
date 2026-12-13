"""
ui/styles.py
WP38.1: Theme-Adaptive CBT Design System CSS injected via st.html().
Uses Streamlit CSS custom properties (var(--st-*)) + scoped .st-key-* selectors
so both Light ("Exam Paper") and Dark ("Night Study") modes render cleanly.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

WORKSPACE_CSS = Path(__file__).with_name('workspace.css').read_text('utf-8-sig')

COCKPIT_CSS = """
<style>
/* Base typography & reading rhythm */
html, body, [data-testid="stAppViewContainer"] {
    font-family: var(--st-font, "Plus Jakarta Sans", -apple-system, BlinkMacSystemFont, sans-serif);
}
code, pre, .ef-mono {
    font-family: var(--st-code-font, "JetBrains Mono", ui-monospace, monospace) !important;
}

/* Compact KPI & Hero Containers */
div[data-testid="stMetric"] {
    background: var(--st-secondary-background-color, rgba(19, 26, 42, 0.72));
    border: 1px solid var(--st-border-color, rgba(148, 163, 184, 0.24));
    border-radius: var(--st-base-radius, 0.625rem);
    padding: 0.75rem 1rem;
}

/* Pacing Strip & Exam Header Bar */
.ef-pacing-strip,
.ef-exam-topbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.65rem;
    padding: 0.65rem 0.95rem;
    border-radius: var(--st-base-radius, 0.625rem);
    background: var(--st-secondary-background-color, rgba(19, 26, 42, 0.8));
    border: 1px solid var(--st-border-color, rgba(148, 163, 184, 0.25));
    margin-bottom: 0.65rem;
}
.ef-pacing-meta {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.5rem;
    font-size: 0.88rem;
    color: var(--st-text-color, inherit);
}
.ef-timer-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.28rem 0.7rem;
    border-radius: 999px;
    font-family: var(--st-code-font, monospace);
    font-size: 0.88rem;
    font-weight: 600;
    border: 1px solid var(--st-border-color, rgba(148, 163, 184, 0.3));
    background: rgba(99, 102, 241, 0.10);
    color: var(--st-text-color, inherit);
}
.ef-timer-pace { font-size: .75rem; margin-top: .25rem; line-height: 1.25; }
.ef-timer-warn {
    background: rgba(245, 158, 11, 0.16);
    border-color: rgba(245, 158, 11, 0.55);
    color: #D97706;
}
.ef-timer-crit {
    background: rgba(239, 68, 68, 0.16);
    border-color: rgba(239, 68, 68, 0.65);
    color: #EF4444;
}

/* Rounded Pill Badges (zero vertical clipping, theme-adaptive) */
.ef-badge-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.4rem;
    padding: 0.15rem 0;
}
.ef-badge {
    display: inline-flex;
    align-items: center;
    line-height: 1.3;
    padding: 0.24rem 0.65rem;
    border-radius: 999px;
    font-size: 0.77rem;
    font-weight: 600;
    background: rgba(148, 163, 184, 0.13);
    border: 1px solid var(--st-border-color, rgba(148, 163, 184, 0.28));
    color: var(--st-text-color, inherit);
    white-space: nowrap;
}
.ef-badge-accent {
    background: rgba(99, 102, 241, 0.14);
    border-color: var(--st-primary-color, #6366F1);
    color: var(--st-text-color, inherit);
}
.ef-badge-success {
    background: rgba(16, 185, 129, 0.16);
    border-color: #059669;
    color: var(--st-text-color, inherit);
}
.ef-badge-warn {
    background: rgba(245, 158, 11, 0.16);
    border-color: #B45309;
    color: var(--st-text-color, inherit);
}
.ef-badge-danger {
    background: rgba(239, 68, 68, 0.15);
    border-color: #DC2626;
    color: var(--st-text-color, inherit);
}
.ef-badge-violet {
    background: rgba(139, 92, 246, 0.16);
    border-color: #7C3AED;
    color: var(--st-text-color, inherit);
}

/* Question Stem Card */
.ef-stem {
    font-size: 1.12rem;
    line-height: 1.72;
    font-weight: 500;
    max-width: 78ch;
    color: var(--st-text-color, inherit);
    padding: 0.2rem 0.1rem 0.65rem 0.1rem;
}
.ef-stem p {
    margin: 0 0 0.5rem 0;
}
.ef-stem-sub {
    margin: 0.22rem 0 0.22rem 0.6rem;
    font-size: 1.04rem;
    line-height: 1.62;
}
.ef-stem-hi {
    font-size: 0.94rem;
    line-height: 1.58;
    opacity: 0.82;
    max-width: 78ch;
    padding-bottom: 0.45rem;
}

/* Tactile Option Cards */
[class*="st-key-opt_row_"] [data-testid="stButton"] button {
    min-height: 52px !important;
    padding: 12px 16px !important;
    justify-content: flex-start !important;
    text-align: left !important;
    white-space: normal !important;
    line-height: 1.45 !important;
    font-weight: 500 !important;
    border-radius: var(--st-button-radius, 0.5rem) !important;
    border: 1px solid var(--st-border-color, rgba(148, 163, 184, 0.30)) !important;
    background: var(--st-secondary-background-color, transparent) !important;
    color: var(--st-text-color, inherit) !important;
    transition: border-color 0.12s ease, background-color 0.12s ease, transform 0.08s ease;
}
[class*="st-key-opt_row_"] [data-testid="stButton"] button p {
    text-align: left !important;
    width: 100% !important;
}
[class*="st-key-opt_row_"] [data-testid="stButton"] button:hover:not(:disabled) {
    border-color: var(--st-primary-color, #6366F1) !important;
    background: rgba(99, 102, 241, 0.07) !important;
}

/* Selected Option Card (keys are opt_row_opt_sel_<sess>_..., so match the
   token anywhere in the class attribute, not only right after st-key-) */
[class*="_opt_sel_"] [data-testid="stButton"] button {
    border: 2px solid var(--st-primary-color, #6366F1) !important;
    background: rgba(99, 102, 241, 0.13) !important;
    font-weight: 600 !important;
}

/* Review Mode: Correct & Wrong Option Cards */
[class*="_opt_cor_"] [data-testid="stButton"] button {
    border: 2px solid #10B981 !important;
    background: rgba(16, 185, 129, 0.14) !important;
    font-weight: 600 !important;
}
[class*="_opt_wrg_"] [data-testid="stButton"] button {
    border: 2px solid #EF4444 !important;
    background: rgba(239, 68, 68, 0.14) !important;
}

/* Struck-Out Option Card */
[class*="_opt_strk_"] [data-testid="stButton"] button {
    opacity: 0.56 !important;
    text-decoration: line-through !important;
}

/* Option + Strike rows must never wrap the Strike button onto its own line */
[class*="st-key-opt_row_"] [data-testid="stHorizontalBlock"] {
    flex-wrap: nowrap !important;
}
[class*="st-key-opt_row_"] [data-testid="stHorizontalBlock"] > div {
    min-width: 0 !important;
}

/* Strike Toggle Button (compact column) */
[class*="st-key-opt_strike_btn_"] [data-testid="stButton"] button {
    min-height: 52px !important;
    padding: 0.35rem !important;
    justify-content: center !important;
    text-align: center !important;
    font-weight: 600 !important;
}

/* Question Palette Grid — modern soft tiles: number-only labels, state by
   tint/gradient + border style (legend counts sit above the grid), indigo
   ring for the current question. No symbol suffixes (they clipped unevenly). */
.st-key-pal_grid [data-testid="stButton"] button {
    width: 100% !important;
    min-width: 0 !important;
    height: 42px !important;
    min-height: 42px !important;
    padding: 0 !important;
    font-family: var(--st-code-font, monospace) !important;
    font-size: 0.85rem !important;
    font-weight: 600 !important;
    border-radius: 0.65rem !important;
    position: relative !important;
    transition: transform .12s ease, filter .12s ease !important;
}
.st-key-pal_grid [data-testid="stButton"] button:hover {
    transform: translateY(-1px);
    filter: brightness(1.12);
}
.st-key-pal_grid [data-testid="stButton"] button p {
    font-family: var(--st-code-font, monospace) !important;
    font-size: 0.85rem !important;
    font-weight: 600 !important;
    line-height: 1 !important;
    margin: 0 !important;
}

/* NOT_VISITED: quiet slate glass */
[class*="st-key-pal_nv_"] button {
    background: rgba(148, 163, 184, 0.08) !important;
    border: 1px solid rgba(148, 163, 184, 0.20) !important;
    color: var(--st-text-color, inherit) !important;
}
/* UNANSWERED (visited, blank): soft rose tint */
[class*="st-key-pal_unans_"] button {
    background: rgba(244, 63, 94, 0.13) !important;
    border: 1px solid rgba(244, 63, 94, 0.55) !important;
    color: color-mix(in srgb, #f43f5e 55%, var(--st-text-color)) !important;
}
/* ANSWERED: emerald gradient, white numeral */
[class*="st-key-pal_ans_"] button {
    background: linear-gradient(135deg, #10b981, #059669) !important;
    border: 1px solid rgba(16, 185, 129, 0.35) !important;
    color: #fff !important;
    box-shadow: 0 2px 8px rgba(16, 185, 129, 0.25) !important;
}
/* MARKED: violet gradient, white numeral */
[class*="st-key-pal_mrk_"] button {
    background: linear-gradient(135deg, #8b5cf6, #7c3aed) !important;
    border: 1px solid rgba(139, 92, 246, 0.35) !important;
    color: #fff !important;
    box-shadow: 0 2px 8px rgba(139, 92, 246, 0.25) !important;
}
/* ANSWERED_MARKED: violet gradient + emerald corner notch */
[class*="st-key-pal_ansmrk_"] button {
    background: linear-gradient(135deg, #8b5cf6, #7c3aed) !important;
    border: 1px solid rgba(139, 92, 246, 0.35) !important;
    color: #fff !important;
    box-shadow: inset -5px -5px 0 -1px #10b981, 0 2px 8px rgba(139, 92, 246, 0.25) !important;
}
/* SKIPPED: translucent amber tint + dashed border (theme-adaptive text) */
[class*="st-key-pal_skip_"] button {
    background: rgba(245, 158, 11, 0.14) !important;
    border: 1px dashed rgba(245, 158, 11, 0.75) !important;
    color: color-mix(in srgb, #f59e0b 60%, var(--st-text-color)) !important;
}
/* Current Active Tile Ring */
[class*="st-key-pal_"][class*="_cur_"] button {
    outline: 2px solid var(--st-primary-color, #6366F1) !important;
    outline-offset: 2px !important;
    z-index: 1;
}

.ef-palette-legend { display:flex; flex-wrap:wrap; gap:.25rem .8rem; font-size:.8rem; }
.ef-palette-legend span { display:inline-flex; align-items:center; gap:.35rem; }
.ef-palette-legend span::before { content:""; width:.55rem; height:.55rem; border-radius:3px; background:var(--swatch); }
.st-key-exam_workspace button:enabled:active { filter:brightness(.85); }
.st-key-pal_grid button:focus-visible { outline:3px solid var(--st-text-color) !important; outline-offset:2px; }

/* Visible keyboard focus (WCAG 2.4.7) */
button:focus-visible, a:focus-visible, input:focus-visible, select:focus-visible, textarea:focus-visible {
    outline: 3px solid var(--st-primary-color, #6366F1) !important;
    outline-offset: 2px !important;
}

/* Palette Mini Legend */
.ef-pal-legend {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.35rem 0.5rem;
    font-size: 0.8rem;
    margin: 0.35rem 0 0.65rem 0;
    color: var(--st-text-color, inherit);
}
.ef-dot-ansmrk { background: rgba(139, 92, 246, 0.35); border: 1px solid #8B5CF6; box-shadow: inset -3px 3px 0 0 #10B981; }
.ef-pal-leg-item {
    display: flex;
    align-items: center;
    gap: 0.35rem;
}
.ef-dot {
    width: 10px;
    height: 10px;
    border-radius: 3px;
    display: inline-block;
    flex-shrink: 0;
}
.ef-dot-ans { background: #10B981; }
.ef-dot-unans { background: rgba(239, 68, 68, 0.25); border: 1px solid #EF4444; }
.ef-dot-mrk { background: #8B5CF6; }
.ef-dot-nv { background: rgba(148, 163, 184, 0.22); border: 1px solid rgba(148, 163, 184, 0.55); }

/* Desktop navigation and reading widths */
.stMainBlockContainer { max-width: 1440px; padding: 4rem 3vw 5rem; }
.st-key-study_nav { background: var(--st-background-color); z-index: 90; }
.st-key-study_nav a { min-height: 44px; border-radius: 10px; }
.st-key-study_nav a[aria-current="page"] { background: rgba(56,130,246,.16); font-weight: 700; }
.st-key-next_session {
    background: linear-gradient(110deg, rgba(99,102,241,.14), rgba(99,102,241,.025));
    border-inline-start: 4px solid #818cf8 !important;
    padding: clamp(1rem,2vw,2rem);
}
.st-key-next_session h3 { font-size: clamp(1.25rem,2.3vw,1.8rem); }
.ef-badge { white-space: normal; overflow-wrap: anywhere; }
.ef-stem, .ef-stem-hi { font-size: 1.22rem; line-height: 1.65; overflow-wrap:anywhere; }
.ef-stem-hi { font-family: "Nirmala UI","Noto Sans Devanagari",Mangal,sans-serif; opacity: 1; }
.ef-stem-sub { font-size: inherit; }
[class*="st-key-opt_row_"] button p { font-size: 1.08rem; }
[class*="st-key-opt_row_"] button:disabled { opacity: 1; }
.st-key-exam_header, .st-key-exam_actions {
    position: sticky; background: var(--st-background-color); z-index: 55; padding: .5rem 0;
}
.st-key-exam_header { top: 0; border-bottom: 1px solid var(--st-border-color); }
.st-key-exam_actions { bottom: 0; border-top: 1px solid var(--st-border-color); }
.st-key-exam_actions button, .st-key-exam_header button { min-height: 44px; padding: .4rem; }
.ef-timer-chip { font-size: clamp(1rem,1.6vw,1.35rem); font-variant-numeric: tabular-nums; }
.ef-timer-warn { color: #78350f; background: #fef3c7; }
.ef-timer-crit { color: #991b1b; background: #fee2e2; }
/* (Palette state styles now live in the palette block above; tile labels
   are number-only — state is carried by tint + border style + ring.) */
@media (min-width: 1280px) {
    .stMainBlockContainer:has(.st-key-study_nav) { padding-left: 15rem; }
    .st-key-study_nav { position: fixed; left: 1.2rem; top: 5rem; width: 12rem !important; }
    .st-key-study_nav [data-testid="stHorizontalBlock"] { flex-direction: column; gap: .5rem; }
    .st-key-study_nav [data-testid="stColumn"] { width: 100% !important; flex: none !important; }

}
@media (max-width: 1279px) {
    .st-key-study_nav { position: sticky; top: 3.75rem; padding: .5rem 0; }
    .st-key-study_nav a { justify-content: center; }
}
@media (max-width: 1024px) {
    .st-key-exam_workspace > div > [data-testid="stHorizontalBlock"],
    .st-key-exam_workspace > [data-testid="stHorizontalBlock"] { flex-direction: column; }
    .st-key-exam_workspace > div > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"],
    .st-key-exam_workspace > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        width: 100% !important; flex: none !important;
    }
    .st-key-daily_stats [data-testid="stColumn"] { flex: 1 1 42% !important; min-width: 0 !important; }
    .st-key-exam_actions, .st-key-exam_header, .st-key-study_nav { --ef-gap: .26rem; }
    :is(.st-key-exam_header,.st-key-study_nav,.st-key-exam_actions) [data-testid="stHorizontalBlock"] { gap: var(--ef-gap); }
    :is(.st-key-exam_header,.st-key-study_nav,.st-key-exam_actions) [data-testid="stColumn"] { min-width: 0 !important; }
}
@media (max-width: 767px) {
    .stMainBlockContainer { padding: 3.8rem .85rem calc(10rem + env(safe-area-inset-bottom)); }
    .st-key-study_nav {
        position: fixed; inset: auto 0 0; border-top: 1px solid var(--st-border-color);
        padding: .25rem .2rem calc(.35rem + env(safe-area-inset-bottom));
    }
    .st-key-study_nav a { flex-direction: column; padding: .3rem .05rem; gap: .15rem; }
    .st-key-study_nav a p { font-size: .69rem; overflow-wrap: anywhere; }
    .st-key-exam_header { position: fixed; inset: 0 0 auto; padding: .35rem; }
    .st-key-exam_actions { position: fixed; inset: auto 0 0; padding: .4rem .4rem calc(.4rem + env(safe-area-inset-bottom)); }
    .st-key-question_drawer {
        position: fixed; bottom: calc(4.6rem + env(safe-area-inset-bottom)); left: 0; right: 0;
        max-height: 55dvh; overflow-y: auto; z-index: 54; background: var(--st-background-color);
        padding: .25rem .5rem; box-shadow: 0 -5px 18px #0001;
    }
    .st-key-question_drawer [data-testid="stProgress"] { display: none; }
    .st-key-exam_header p, .st-key-exam_actions p {font-size: .82rem;}
    .ef-timer-chip { font-size: .85rem; padding: .25rem; }
    .st-key-exam_header [data-testid="stColumn"]:first-child { max-height: 3rem; overflow: auto; }
    .ef-stem { line-height: 1.55; }
}
@media (prefers-reduced-motion: reduce) {
    [class*="st-key-opt_row_"] button { transition: none !important; }
}
/* Study workspace */
.stMainBlockContainer { padding-top: 3.75rem !important; }
.stMainBlockContainer h1 { font-size: 2.05rem; letter-spacing: -.04em; padding: .15rem 0; }
.stMainBlockContainer h3 { font-size: 1.35rem; letter-spacing: -.025em; }
.stMainBlockContainer p { line-height: 1.55; }
.ef-preview { position: fixed; top: .8rem; left: 1rem; z-index: 999995;
    font-size: .76rem; padding: .2rem .65rem; border-radius: 2rem; background: #818cf822; }
.st-key-next_session { background: radial-gradient(ellipse at top right,#6366f135,transparent 65%),
    linear-gradient(125deg,#818cf815,#38bdf809); border-radius: 18px; }
.ef-kicker,.st-key-shortcuts [data-testid="stCaptionContainer"]:first-child p {
    font-size: .74rem; text-transform: uppercase; letter-spacing: .12em; font-weight: 700; }
.ef-kicker { color: color-mix(in srgb,#818cf8 65%,var(--st-text-color)); }
.st-key-next_session h3 { font-size: clamp(1.45rem,2.3vw,2rem); padding: .3rem 0; }
.ef-goal { display: flex; align-items: center; gap: 1rem; line-height: 1.8; flex-wrap: wrap; font-size: .9rem; }
.ef-goal strong { font-size: 1.1rem; }
.ef-ring { width: 5rem; height: 5rem; display: grid; place-items: center; border-radius: 50%;
    background: conic-gradient(#818cf8 var(--fill),#94a3b830 0); }
.ef-ring b { display:grid; place-items:center; width:4.15rem; height:4.15rem;
    border-radius:50%; background: var(--st-secondary-background-color,#121a2b); }
.ef-calendar { display:grid; grid-template-rows:repeat(7, 13px); grid-auto-flow:column; gap:4px; }
.ef-calendar span { background:color-mix(in srgb,#818cf8 var(--level),#94a3b826); border-radius:4px; }
.ef-calendar span:hover { outline:1px solid #818cf8; }
.st-key-study_nav { border-color:var(--st-border-color,#29354a); }
.st-key-study_nav a[aria-current="page"] { background:#818cf823; box-shadow:inset 3px 0 #818cf8; }
.st-key-brand p { font-size:1.28rem; letter-spacing:-.05em; }
.st-key-shortcuts { border-top:1px solid #94a3b830; padding-top:1rem; gap:.35rem; }
.st-key-shortcuts button p { font-size:.9rem; }
/* Nav columns are primary links + a single "More" popover column (see app.py);
   no column is CSS-hidden — visibility no longer depends on DOM child position. */
@media (min-width:1280px) {
    .st-key-study_nav { top:3.5rem; left:0; height:calc(100dvh - 3.5rem);
        padding:1rem; width:14rem !important; border-right:1px solid #94a3b824;
        background:color-mix(in srgb,var(--st-secondary-background-color) 48%,var(--st-background-color));
        overflow-y:auto; }
    .st-key-study_nav .st-key-brand { flex-direction:row; margin-bottom:1rem; }
    .st-key-study_nav:has(.ef-compact) { width:5rem !important; padding-inline:.6rem; }
    .stMainBlockContainer:has(.ef-compact) { padding-left:7rem; }
    .st-key-study_nav:has(.ef-compact) :is(.st-key-brand p,a p,.st-key-shortcuts button p,[data-testid="stCaptionContainer"]) {
        position:absolute; width:1px; height:1px; overflow:hidden; clip-path:inset(50%); }
}
@media (max-width:1279px) {
    .st-key-brand,.st-key-shortcuts { display:none !important; }
}
@media (max-width:767px) {
    .st-key-study_nav [data-testid="stColumn"] { flex:1 1 0 !important; }
    .st-key-study_nav button { flex-direction:column; gap:.15rem; border:0; padding:0; }
    .st-key-study_nav button p { font-size:.7rem; }
    .st-key-study_nav a[aria-current="page"] { box-shadow:inset 0 3px #818cf8; }
    .stMainBlockContainer:has(.st-key-exam_header) { padding-top:5rem !important; }
    .stApp:has(.st-key-exam_header) :is(header,.ef-preview) { display:none; }
    .st-key-question_drawer { bottom:calc(4.75rem + env(safe-area-inset-bottom)); }
}
.stMainBlockContainer:has(.st-key-exam_header) [data-testid="stElementContainer"]:has(.ef-cbt-stage-marker,.ef-keys-on,.ef-preview) { display:none; }
.st-key-question_card { background:color-mix(in srgb,var(--st-secondary-background-color) 35%,transparent); }
.st-key-question_card .ef-stem, .st-key-question_card .ef-stem p { font-size:1.24rem; font-weight:600; line-height:1.6; }
.st-key-question_card [data-testid="stColumn"]:has([class*="st-key-opt_strike_btn_"]) { flex:0 0 44px !important; min-width:44px !important; }
.st-key-question_card [data-testid="stColumn"]:has([class*="st-key-opt_row_"]) { flex:1 1 0 !important; min-width:0 !important; }
[class*="st-key-opt_row_"] button { justify-content:flex-start !important; text-align:left !important; }
[class*="st-key-opt_row_"] button p strong:first-child { display:inline-block; background:#818cf825;
    padding:.12rem .48rem; border-radius:7px; margin-right:.45rem; }
[class*="st-key-opt_row_"] button:disabled p { color:var(--st-text-color); }
@media (prefers-reduced-motion:no-preference) {
    .stMainBlockContainer :is(button,a) { transition:background-color .16s ease,border-color .16s ease,box-shadow .16s ease; }
    .stMainBlockContainer button[kind="primary"]:hover { box-shadow:0 4px 18px #6366f144; }
    .st-key-plan [data-testid="stAlert"] { animation:ef-enter .24s ease-out; }
    @keyframes ef-enter { from {opacity:0;transform:translateY(4px)} to {opacity:1;transform:none} }
}
[class*="st-key-opt_row_"] button > div { justify-content:flex-start !important; }
.st-key-exam_header { background:var(--st-background-color); }
.st-key-question_drawer { background:var(--st-background-color); }
@media (min-width:1025px) {
    .st-key-question_drawer { position:sticky; top:8rem; }
}
@media (max-width:767px) {
    .st-key-study_nav a { width:100%; justify-content:center; }
    .st-key-study_nav [data-testid="stColumn"] { align-items:center; }
    .stMainBlockContainer:has(.st-key-exam_header) { padding-top:3.5rem !important; padding-bottom:12rem; }
    .st-key-question_drawer { bottom:calc(4rem + env(safe-area-inset-bottom)); }
    .st-key-exam_actions button { min-height:48px; }
    .st-key-question_card .ef-stem { padding-bottom:0; }
}
.st-key-study_nav { color:var(--st-text-color); }
.st-key-study_nav a { width:100%; }
.st-key-study_nav [data-testid="stPageLink"] > div { width:100%; }
.st-key-study_nav [data-testid="stPageLink-NavLink"][aria-current="page"] { border-radius:10px; }
.st-key-study_nav [data-testid="stPageLink-NavLink"] p { font-weight:550; }
.stMainBlockContainer [data-testid="stElementContainer"]:has(.ef-preview) { position:absolute; }
.stMainBlockContainer:has(.st-key-exam_header) [data-testid="stElementContainer"]:has(script):not(:has(button, [data-ef-clock])) { display:none; }
.stApp:has(.ef-cbt-stage-marker) :is([data-testid="stTopNav"], [data-testid="stNavigation"], header[data-testid="stHeader"]) { display:none; }
.st-key-exam_header { top:3.6rem; }
.st-key-resume { background:radial-gradient(ellipse at 88% 0%, #818cf835, transparent 68%),
    linear-gradient(125deg,#6366f11f,#38bdf808); padding:1.25rem; }
.st-key-resume h3 { padding:0; }
.st-key-resume [data-testid="stProgress"] { max-width:32rem; }
@media (max-width:767px) {
    .st-key-exam_header { top:0; }
    .st-key-study_nav { box-shadow:0 -6px 24px #0002; }
    .st-key-study_nav button { min-height:48px; }
    .st-key-study_nav a p { font-size:.67rem; }
    .st-key-question_card { padding:.8rem; }
    .st-key-question_card [data-testid="stColumn"]:has([class*="st-key-opt_strike_btn_"]) { max-width:44px; }
}
/* Question palette drawer: ONE themed card (0.95rem radius = baseRadius).
   Inner expander/grid borders removed — no nested boxes. Grid height is
   content-driven, capped + thin-scrolled only on long mocks. */
.st-key-question_drawer {
    border:1px solid var(--st-border-color,#29354A);
    border-radius:.95rem;
    padding:.85rem .9rem;
    background:color-mix(in srgb,var(--st-secondary-background-color,#121A2B) 55%,var(--st-background-color,#090D16));
}
.st-key-question_drawer details[data-testid="stExpander"],
.st-key-question_drawer [data-testid="stExpander"] {
    border:0 !important; box-shadow:none !important; background:transparent !important;
}
.st-key-question_drawer [data-testid="stProgress"] { margin-bottom:.3rem; }
.st-key-question_drawer [data-testid="stCaptionContainer"] p {
    font-size:.74rem; line-height:1.45; opacity:.85;
}
.st-key-question_drawer [data-testid="stSelectbox"] label p { font-size:.8rem; font-weight:600; }
.st-key-pal_grid {
    display:grid !important;
    grid-template-columns:repeat(auto-fill,minmax(min(100%, 2.65rem),1fr));
    gap:.38rem !important;
    padding:.28rem;
    background:transparent; border:0;
    max-height:min(54vh,560px);
    overflow-y:auto;
    scrollbar-width:thin;
    scrollbar-color:rgba(148,163,184,.35) transparent;
}
.st-key-pal_grid::-webkit-scrollbar { width:5px; }
.st-key-pal_grid::-webkit-scrollbar-track { background:transparent; }
.st-key-pal_grid::-webkit-scrollbar-thumb { background:rgba(148,163,184,.35); border-radius:99px; }
.st-key-pal_grid::-webkit-scrollbar-thumb:hover { background:rgba(148,163,184,.55); }
@media (max-width:767px) {
    .st-key-question_drawer { position:static; max-height:none; box-shadow:none; }
    .st-key-question_drawer [data-testid="stProgress"] { display:block; }
    .st-key-pal_grid { max-height:38vh; }
}
.ef-fact-list {margin:0; padding-inline-start:2.65rem; max-width:82ch;}
.ef-fact-list li {padding:.65rem .4rem; border-bottom:1px solid var(--st-border-color); line-height:1.55; overflow-wrap:anywhere;}
.ef-fact-list li::marker {font-variant-numeric:tabular-nums; color:var(--st-primary-color); font-weight:650;}
.ef-fact-list strong {display:block; font-size:.8rem; margin-bottom:.22rem; opacity:.8;}
.st-key-exam_header {border-bottom:1px solid var(--st-border-color);}
.st-key-exam_actions button:focus-visible,.st-key-practice_kind button:focus-visible {outline:3px solid var(--st-primary-color);outline-offset:2px;}
.st-key-qb_builder {border-top:3px solid var(--st-primary-color); background:var(--st-secondary-background-color);}
.st-key-question_card .ef-stem p {max-width:75ch;}
.ef-palette-legend span {padding:.18rem .44rem;border:1px solid var(--st-border-color);border-radius:1rem;}
.st-key-question_drawer summary {font-weight:650;}
.ef-reviewed {display:flex; align-items:baseline; flex-wrap:wrap; gap:.65rem; padding:.65rem .85rem; border-inline-start:3px solid var(--st-border-color); background:var(--st-secondary-background-color); border-radius:.4rem;}
.ef-reviewed span {flex:1 1 12rem; overflow-wrap:anywhere; white-space:pre-line;}
.ef-reviewed b {font-size:.85rem; opacity:.8;}
.ef-reviewed.correct {border-color:#10b981; background:color-mix(in srgb,#10b981 12%,var(--st-background-color));}
.ef-reviewed.incorrect {border-color:#f87171;}
.ef-stem, .ef-stem-hi, .st-key-question_card [data-testid="stMarkdownContainer"] {
    max-inline-size:76ch; overflow-wrap:anywhere; line-height:1.65;
}
.st-key-question_card [class*="st-key-opt_row_"] button p {
    display:flex; gap:.7rem; align-items:baseline; white-space:pre-wrap;
}
.st-key-question_card [class*="st-key-skip_control_"] button {
    border-style:dashed !important; background:transparent !important;
}
.st-key-question_card [class*="st-key-skip_control_selected"] button {
    border-color:#d97706 !important; background:rgba(245,158,11,.15) !important;
}
.stApp button:active:not(:disabled) { filter:brightness(1.2); transform:scale(.985); }
.st-key-pal_grid button { position:relative; font-variant-numeric:tabular-nums; }
.st-key-pal_grid :is([class*="st-key-pal_ans_"],[class*="st-key-pal_ansmrk_"]) button {
    background:color-mix(in srgb,#0ea5e9 15%,var(--st-secondary-background-color)) !important;
    color:var(--st-text-color) !important; border-color:#0284c7 !important;
}
.st-key-pal_grid :is([class*="st-key-pal_ans_"],[class*="st-key-pal_ansmrk_"]) button::before {
    content:"✓"; position:absolute; left:2px; bottom:0; font-size:.72rem;
}
.st-key-pal_grid :is([class*="st-key-pal_mrk_"],[class*="st-key-pal_ansmrk_"],[class*="_flag_"]) button::after {
    content:"⚑"; position:absolute; right:2px; top:0; font-size:.78rem; color:var(--st-text-color);
}
.st-key-pal_grid [class*="_cur_"] button { outline:2px solid var(--st-primary-color); outline-offset:1px; }
.st-key-pal_grid button:focus-visible { box-shadow:inset 0 0 0 2px var(--st-text-color) !important; }
@media(max-width:767px) {
    .st-key-exam_workspace [data-testid="stColumn"]:has(.st-key-question_drawer) { order:-1; }
    .ef-reviewed span { flex-basis:70%; }
}
.ef-reviewed small {font-weight:650;}
</style>
"""


def inject_cockpit_css(font_scale: float = 1.0, focus_mode: bool = False, appearance: str = "System",
                       density: str = "Comfortable") -> None:
    """Inject the design-system CSS, optionally scaled for reader comfort.

    ``font_scale`` (0.9 / 1.0 / 1.15) enlarges question stems and option text
    for long tablet study sessions. ``focus_mode`` hides the decorative badge
    rows during an exam so the question is the only thing competing for eye.
    """
    # Native Streamlit widgets do not always publish the theme CSS variables.
    light = st.context.theme.get("type") == "light"
    colors = (("#F8FAFC", "#FFFFFF", "#0F172A", "#CBD5E1", "#4F46E5") if light else
              ("#090D16", "#101725", "#F1F5F9", "#29354A", "#818CF8"))
    if appearance == "Warm reading":
        colors = ("#F5EFE3", "#FFF9EE", "#2E241A", "#9B846B", "#6240A0")
    elif appearance == "High contrast":
        colors = ("#000000", "#101010", "#FFFFFF", "#B8B8B8", "#C6CFFF")
    tokens = ("background-color", "secondary-background-color", "text-color", "border-color", "primary-color")
    overrides = "".join(f"--st-{key}:{value};" for key, value in zip(tokens, colors))
    css = COCKPIT_CSS.replace("<style>", "<style>.stApp {" + overrides + "}")
    extra = WORKSPACE_CSS + """
    @media (prefers-reduced-motion: reduce) {
        .stApp *, .stApp *::before, .stApp *::after {
            animation-duration: 0.01ms !important;
            transition-duration: 0.01ms !important;
            scroll-behavior: auto !important;
        }
        .stApp button:active { transform: none !important; }
    }
    .st-key-question_card :is(.ef-stem,.ef-stem-hi,.st-key-stem_table) {
        scroll-margin-block-start: 6rem;
    }
    """
    try:
        scale = float(font_scale)
    except (TypeError, ValueError):
        scale = 1.0
    if abs(scale - 1.0) > 0.01:
        extra += (
            f".ef-stem, .ef-stem-hi {{ font-size: {1.22 * scale:.3f}rem !important; }}"
            f"[class*='st-key-opt_row_'] [data-testid='stButton'] button p {{ font-size: {1.08 * scale:.2f}rem !important; }}\n"
            f".ef-browser-controls .ef-choice, .ef-reviewed {{ font-size: {1.08 * scale:.2f}rem; }}\n"
        )
    if focus_mode:
        extra += ".ef-badge-row { display: none !important; }\n"
    if density == "Compact":
        extra += ".ef-browser-controls { gap: .35rem; } .ef-browser-controls .ef-choice { padding-block: .43rem; }"
    if extra:
        css = css.replace("</style>", f"{extra}</style>")
    # st.markdown (not st.html): on newer Streamlit, st.html renders into an
    # isolated iframe and global CSS never reaches the main document — which
    # silently killed option/palette colours. A <style> block via markdown
    # applies document-wide on every version.
    st.markdown(css, unsafe_allow_html=True)
