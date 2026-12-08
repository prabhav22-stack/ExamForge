"""
ui/styles.py
WP32.2: Scoped Dark-Slate Cockpit CSS injected via st.html().
"""

from __future__ import annotations

import streamlit as st

COCKPIT_CSS = """
<style>
/* Compact KPI metric cards */
div[data-testid="stMetric"] {
    background: rgba(19, 25, 38, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 12px;
    padding: 0.75rem 1rem;
}

/* Hero 1-click launcher cards */
.st-key-launcher_capsule,
.st-key-launcher_sprint,
.st-key-launcher_sniper {
    background: linear-gradient(160deg, rgba(19, 25, 38, 0.96), rgba(15, 23, 42, 0.92));
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 14px;
    transition: transform 0.15s ease, border-color 0.15s ease, box-shadow 0.15s ease;
}
.st-key-launcher_capsule:hover,
.st-key-launcher_sprint:hover,
.st-key-launcher_sniper:hover {
    transform: translateY(-2px);
    border-color: rgba(225, 29, 72, 0.55);
    box-shadow: 0 8px 24px rgba(2, 6, 23, 0.45);
}

/* Question stem typography */
.ef-stem {
    font-size: 1.08rem;
    line-height: 1.6;
    font-weight: 500;
    color: #F1F5F9;
    margin: 0.35rem 0 0.5rem 0;
}

/* Visual question-dot navigator pills */
.ef-dot {
    display: inline-block;
    padding: 0.15rem 0.5rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    border: 1px solid rgba(148, 163, 184, 0.25);
}
.ef-dot-current { background: #E11D48; color: #FFFFFF; border-color: #E11D48; }
.ef-dot-answered { background: rgba(16, 185, 129, 0.22); color: #34D399; border-color: rgba(52, 211, 153, 0.45); }
.ef-dot-flagged { background: rgba(245, 158, 11, 0.22); color: #FBBF24; border-color: rgba(251, 191, 36, 0.45); }
.ef-dot-correct { background: rgba(16, 185, 129, 0.3); color: #6EE7B7; }
.ef-dot-wrong { background: rgba(239, 68, 68, 0.3); color: #FCA5A5; }
</style>
"""


def inject_cockpit_css() -> None:
    st.html(COCKPIT_CSS)
