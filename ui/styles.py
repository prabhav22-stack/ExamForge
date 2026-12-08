"""
ui/styles.py
WP34.2: Scoped Dark-Slate Cockpit CSS injected via st.html().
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
.st-key-launcher_ca_lab,
.st-key-launcher_sniper {
    background: linear-gradient(160deg, rgba(19, 25, 38, 0.96), rgba(15, 23, 42, 0.92));
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 14px;
    transition: transform 0.15s ease, border-color 0.15s ease, box-shadow 0.15s ease;
}
.st-key-launcher_capsule:hover,
.st-key-launcher_sprint:hover,
.st-key-launcher_ca_lab:hover,
.st-key-launcher_sniper:hover {
    transform: translateY(-2px);
    border-color: rgba(225, 29, 72, 0.55);
    box-shadow: 0 8px 24px rgba(2, 6, 23, 0.45);
}

/* Rounded header pill badges without vertical clipping */
.ef-badge-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.4rem;
    padding: 0.15rem 0;
}
.ef-badge {
    display: inline-block;
    line-height: 1.35;
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    background: rgba(30, 41, 59, 0.88);
    border: 1px solid rgba(148, 163, 184, 0.25);
    color: #E2E8F0;
}
.ef-badge-accent {
    background: rgba(225, 29, 72, 0.18);
    border-color: rgba(225, 29, 72, 0.45);
    color: #FDA4AF;
}

/* High-contrast Question Stem typography */
.ef-stem {
    font-size: 1.12rem;
    line-height: 1.65;
    font-weight: 500;
    color: #F1F5F9;
    padding: 0.25rem 0.1rem 0.55rem 0.1rem;
}

/* Compact readable Question Palette buttons inside narrow Session Rail */
.st-key-pal_grid button {
    padding: 0.25rem 0.15rem !important;
    min-height: 2.1rem !important;
    font-size: 0.82rem !important;
    font-weight: 600 !important;
    white-space: nowrap !important;
}
.st-key-pal_grid button p {
    font-size: 0.82rem !important;
    white-space: nowrap !important;
}
</style>
"""


def inject_cockpit_css() -> None:
    st.html(COCKPIT_CSS)
