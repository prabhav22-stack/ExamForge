"""Browser controls for the Streamlit exam runner."""
from pathlib import Path

import streamlit as st


_ASSETS = Path(__file__).parent
_controls = st.components.v2.component(
    "examforge_controls",
    html='<div class="ef-browser-controls"></div>',
    css=(_ASSETS / "interactive_exam.css").read_text(encoding="utf-8"),
    js=(_ASSETS / "interactive_exam.js").read_text(encoding="utf-8"),
    isolate_styles=False,
)


def exam_controls(key, data, handle_action):
    def dispatch():
        state = st.session_state.get(key)
        action = state.get("action") if state else None
        if isinstance(action, dict) and action.get("context") == data["context"]:
            handle_action(action)

    _controls(key=key, data=data, on_action_change=dispatch)
