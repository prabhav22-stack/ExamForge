"""
tests/test_zero_llm_enforcement.py
AST-scans every .py file in core/, scripts/, and app.py to verify strictly zero LLM imports
and zero external LLM API endpoints anywhere in the cleanroom codebase.
"""

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

BANNED_MODULES = {
    "groq",
    "openai",
    "anthropic",
    "google.genai",
    "google.generativeai",
    "ollama",
    "langchain",
    "langchain_core",
    "langchain_community",
    "litellm",
}

BANNED_ENDPOINTS = (
    "api.groq.com",
    "api.openai.com",
    "api.anthropic.com",
    "generativelanguage.googleapis.com",
)

BANNED_LEGACY_TOKENS = (
    "ignou",
    "6u-tpo",
    "mpa-01",
    "negative_marking_ev",
    "ev_penalty",
)


def _iter_source_files():
    for folder in ["core", "scripts"]:
        p = REPO_ROOT / folder
        if p.exists():
            yield from p.rglob("*.py")
    app_p = REPO_ROOT / "app.py"
    if app_p.exists():
        yield app_p


def test_zero_llm_imports_and_endpoints():
    files = list(_iter_source_files())
    assert len(files) >= 10, "Expected cleanroom Python modules to inspect"

    for py_file in files:
        src = py_file.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_file))

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0].lower()
                    assert alias.name.lower() not in BANNED_MODULES and top not in BANNED_MODULES, (
                        f"Banned LLM import '{alias.name}' found in {py_file}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").lower()
                top = mod.split(".")[0]
                assert mod not in BANNED_MODULES and top not in BANNED_MODULES, (
                    f"Banned LLM import from '{node.module}' found in {py_file}"
                )

        low = src.lower()
        for ep in BANNED_ENDPOINTS:
            assert ep not in low, f"Banned LLM endpoint '{ep}' found in {py_file}"
        for tok in BANNED_LEGACY_TOKENS:
            assert tok not in low, f"Legacy IGNOU/invalid token '{tok}' found in {py_file}"
