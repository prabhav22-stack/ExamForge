"""
ui/styles.py
WP38.1: Theme-Adaptive CBT Design System CSS injected via st.html().
Uses Streamlit CSS custom properties (var(--st-*)) + scoped .st-key-* selectors
so both Light ("Exam Paper") and Dark ("Night Study") modes render cleanly.
"""

from __future__ import annotations

import streamlit as st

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

/* Launchpad Hero Cards */
[class*="st-key-launcher_"] {
    background: var(--st-secondary-background-color, rgba(19, 26, 42, 0.92));
    border: 1px solid var(--st-border-color, rgba(148, 163, 184, 0.24));
    border-radius: 0.75rem;
    transition: transform 0.14s ease, border-color 0.14s ease, box-shadow 0.14s ease;
}
[class*="st-key-launcher_"]:hover {
    transform: translateY(-2px);
    border-color: var(--st-primary-color, #2563EB);
    box-shadow: 0 8px 24px rgba(15, 23, 42, 0.16);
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
    background: rgba(37, 99, 235, 0.10);
    color: var(--st-text-color, inherit);
}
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
    background: rgba(37, 99, 235, 0.14);
    border-color: var(--st-primary-color, #2563EB);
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
    border-color: var(--st-primary-color, #2563EB) !important;
    background: rgba(37, 99, 235, 0.07) !important;
}

/* Selected Option Card (keys are opt_row_opt_sel_<sess>_..., so match the
   token anywhere in the class attribute, not only right after st-key-) */
[class*="_opt_sel_"] [data-testid="stButton"] button {
    border: 2px solid var(--st-primary-color, #2563EB) !important;
    background: rgba(37, 99, 235, 0.13) !important;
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

/* 5-State Question Palette Grid */
.st-key-pal_grid [data-testid="stButton"] button {
    width: 44px !important;
    min-width: 44px !important;
    max-width: 100% !important;
    height: 44px !important;
    min-height: 44px !important;
    padding: 0 !important;
    font-family: var(--st-code-font, monospace) !important;
    font-size: 0.82rem !important;
    font-weight: 600 !important;
    border-radius: 0.45rem !important;
    position: relative !important;
}
.st-key-pal_grid [data-testid="stButton"] button p {
    font-family: var(--st-code-font, monospace) !important;
    font-size: 0.82rem !important;
    line-height: 1 !important;
    margin: 0 !important;
}

/* Palette State 1: NOT_VISITED */
[class*="st-key-pal_nv_"] button {
    background: rgba(148, 163, 184, 0.10) !important;
    border: 1px solid var(--st-border-color, rgba(148, 163, 184, 0.32)) !important;
    color: var(--st-text-color, inherit) !important;
}
/* Palette State 2: UNANSWERED (visited, blank) */
[class*="st-key-pal_unans_"] button {
    background: rgba(239, 68, 68, 0.12) !important;
    border: 1px solid #EF4444 !important;
    color: #EF4444 !important;
}
/* Palette State 3: ANSWERED */
[class*="st-key-pal_ans_"] button {
    background: rgba(16, 185, 129, 0.22) !important;
    border: 1px solid #10B981 !important;
    color: #10B981 !important;
}
/* Palette State 4: MARKED */
[class*="st-key-pal_mrk_"] button {
    background: rgba(139, 92, 246, 0.22) !important;
    border: 1px solid #8B5CF6 !important;
    color: #8B5CF6 !important;
}
/* Palette State 5: ANSWERED_MARKED (violet + emerald dot) */
[class*="st-key-pal_ansmrk_"] button {
    background: rgba(139, 92, 246, 0.24) !important;
    border: 1px solid #8B5CF6 !important;
    color: #8B5CF6 !important;
    box-shadow: inset -4px 4px 0 0 #10B981 !important;
}
/* Current Active Tile Ring */
[class*="st-key-pal_"][class*="_cur_"] button {
    outline: 2px solid var(--st-primary-color, #2563EB) !important;
    outline-offset: 2px !important;
}

/* Visible keyboard focus (WCAG 2.4.7) */
button:focus-visible, a:focus-visible, input:focus-visible, select:focus-visible, textarea:focus-visible {
    outline: 3px solid var(--st-primary-color, #2563EB) !important;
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

/* Exam workspace on tablet portrait: Streamlit columns wrap by default
   (wrap=True), so the 72/28 stage|palette row stacks with the question
   first and the palette below it — no squeezed ribbons. */

/* Laptop + tablet breathing room */
@media (max-width: 1280px) {
    .main .block-container { padding-left: 1.25rem !important; padding-right: 1.25rem !important; }
    [class*="st-key-launcher_"] [data-testid="stHorizontalBlock"] { flex-wrap: wrap !important; }
}

/* Sticky exam action bar on touch screens (Prev / Mark / Next stay reachable) */
@media (max-width: 1024px) {
    .st-key-exam_actions {
        position: sticky;
        bottom: 0;
        z-index: 50;
        background: var(--st-background-color, #0B0F19);
        padding: 0.35rem 0;
    }
}

/* Small-screen / phone ergonomics (tablet keeps >=44px touch targets) */
@media (max-width: 767px) {
    html, body, [data-testid="stAppViewContainer"], .main .block-container {
        overflow-x: hidden !important;
        max-width: 100vw !important;
    }
    .ef-stem { font-size: 1.04rem; line-height: 1.62; }
    [class*="st-key-opt_row_"] [data-testid="stButton"] button,
    [class*="st-key-opt_strike_btn_"] [data-testid="stButton"] button {
        min-height: 48px !important;
        padding: 10px 12px !important;
    }
    .st-key-pal_grid [data-testid="stButton"] button {
        width: 44px !important;
        min-width: 44px !important;
        height: 44px !important;
        min-height: 44px !important;
    }
}

@media (prefers-reduced-motion: reduce) {
    [class*="st-key-launcher_"] { transition: none !important; }
    [class*="st-key-launcher_"]:hover { transform: none !important; }
    [class*="st-key-opt_row_"] [data-testid="stButton"] button { transition: none !important; }
}
</style>
"""


def inject_cockpit_css(font_scale: float = 1.0, focus_mode: bool = False) -> None:
    """Inject the design-system CSS, optionally scaled for reader comfort.

    ``font_scale`` (0.9 / 1.0 / 1.15) enlarges question stems and option text
    for long tablet study sessions. ``focus_mode`` hides the decorative badge
    rows during an exam so the question is the only thing competing for eye.
    """
    css = COCKPIT_CSS
    extra = ""
    try:
        scale = float(font_scale)
    except (TypeError, ValueError):
        scale = 1.0
    if abs(scale - 1.0) > 0.01:
        extra += (
            f".ef-stem {{ font-size: {1.12 * scale:.3f}rem !important; }}"
            f"[class*='st-key-opt_row_'] [data-testid='stButton'] button p {{ font-size: {scale:.2f}rem !important; }}\n"
        )
    if focus_mode:
        extra += ".ef-badge-row { display: none !important; }\n"
    if extra:
        css = css.replace("</style>", f"{extra}</style>")
    # st.markdown (not st.html): on newer Streamlit, st.html renders into an
    # isolated iframe and global CSS never reaches the main document — which
    # silently killed option/palette colours. A <style> block via markdown
    # applies document-wide on every version.
    st.markdown(css, unsafe_allow_html=True)
