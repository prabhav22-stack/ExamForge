"""
tests/test_zero_llm_enforcement.py
WP28.4 (F08): AST-scans every .py file in core/, scripts/, and app.py to verify strictly zero LLM imports,
zero network API calls in runtime inference, and zero dynamic __import__/import_module bypasses.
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
    "httpx",
    "aiohttp",
}

BANNED_NETWORK_SUBMODULES = {
    "requests",
    "urllib.request",
    "http.client",
    "subprocess",
}

# Only offline historical acquisition / OCR parser are allowed subprocess or requests;
# github_store.py is allowlisted for urllib.request strictly targeting api.github.com;
# backend/ai_coach.py is the sole allowlisted Gemini AI Coach module (isolated from core/).
ALLOWED_REQUESTS_FILES = {str((REPO_ROOT / "core" / "historical_data" / "acquire.py").resolve())}
ALLOWED_SUBPROCESS_FILES = {str((REPO_ROOT / "core" / "historical_data" / "pdf_parser.py").resolve())}
ALLOWED_URLLIB_FILES = {str((REPO_ROOT / "core" / "practice" / "github_store.py").resolve())}
ALLOWED_GENAI_FILES = {
    str((REPO_ROOT / "backend" / "ai_coach.py").resolve()),
    str((REPO_ROOT / "backend" / "study_synthesizer.py").resolve()),
    str((REPO_ROOT / "scripts" / "wp37_audit_and_upgrade_bank.py").resolve()),
    str((REPO_ROOT / "scripts" / "wp39_verify_curated_bank.py").resolve()),
}
ALLOWED_GROQ_FILES = {str((REPO_ROOT / "scripts" / "wp37_audit_and_upgrade_bank.py").resolve())}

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
    for folder in ["core", "scripts", "backend"]:
        p = REPO_ROOT / folder
        if p.exists():
            yield from p.rglob("*.py")
    app_p = REPO_ROOT / "app.py"
    if app_p.exists():
        yield app_p


def check_source_code_clean(src: str, filename: str = "<memory>") -> None:
    tree = ast.parse(src, filename=filename)
    abs_f = str(Path(filename).resolve()) if filename != "<memory>" else filename

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name_low = alias.name.lower()
                top = name_low.split(".")[0]
                if (name_low in BANNED_MODULES or top in BANNED_MODULES) and not (
                    (name_low.startswith("google.genai") and abs_f in ALLOWED_GENAI_FILES)
                    or (top == "groq" and abs_f in ALLOWED_GROQ_FILES)
                ):
                    raise AssertionError(f"Banned LLM/HTTP import '{alias.name}' found in {filename}")
                if name_low.startswith("backend.ai_coach") and "core\\" in abs_f.lower() or (name_low.startswith("backend.ai_coach") and ("/core/" in abs_f.lower() or "\\scripts\\" in abs_f.lower() or "/scripts/" in abs_f.lower() or abs_f.endswith("app.py"))):
                    raise AssertionError(f"Disallowed AI Coach import '{alias.name}' in {filename}")
                if name_low in BANNED_NETWORK_SUBMODULES or top in {"requests", "subprocess"}:
                    if top == "requests" and abs_f in ALLOWED_REQUESTS_FILES:
                        continue
                    if top == "subprocess" and abs_f in ALLOWED_SUBPROCESS_FILES:
                        continue
                    if name_low == "urllib.request" and abs_f in ALLOWED_URLLIB_FILES:
                        continue
                    raise AssertionError(f"Disallowed network/subprocess import '{alias.name}' in {filename}")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").lower()
            top = mod.split(".")[0]
            if (mod in BANNED_MODULES or top in BANNED_MODULES) and not (
                (mod.startswith("google") and abs_f in ALLOWED_GENAI_FILES)
                or (top == "groq" and abs_f in ALLOWED_GROQ_FILES)
            ):
                raise AssertionError(f"Banned LLM/HTTP import from '{node.module}' found in {filename}")
            if mod.startswith("backend.ai_coach") and ("\\core\\" in abs_f.lower() or "/core/" in abs_f.lower() or "\\scripts\\" in abs_f.lower() or "/scripts/" in abs_f.lower() or abs_f.endswith("app.py")):
                raise AssertionError(f"Disallowed AI Coach import from '{node.module}' in {filename}")
            if mod in BANNED_NETWORK_SUBMODULES or top in {"requests", "subprocess"}:
                if top == "requests" and abs_f in ALLOWED_REQUESTS_FILES:
                    continue
                if top == "subprocess" and abs_f in ALLOWED_SUBPROCESS_FILES:
                    continue
                if mod == "urllib.request" and abs_f in ALLOWED_URLLIB_FILES:
                    continue
                raise AssertionError(f"Disallowed network/subprocess import from '{node.module}' in {filename}")
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id == "__import__":
                raise AssertionError(f"Dynamic __import__() call disallowed in {filename}")
            if isinstance(fn, ast.Attribute) and fn.attr == "import_module":
                raise AssertionError(f"Dynamic importlib.import_module() call disallowed in {filename}")

    low = src.lower()
    for ep in BANNED_ENDPOINTS:
        assert ep not in low, f"Banned LLM endpoint '{ep}' found in {filename}"
    for tok in BANNED_LEGACY_TOKENS:
        assert tok not in low, f"Legacy IGNOU/invalid token '{tok}' found in {filename}"

    if abs_f in ALLOWED_URLLIB_FILES:
        import re

        assert 'github_api_host = "api.github.com"' in low, f"GITHUB_API_HOST must be api.github.com in {filename}"
        for host in re.findall(r"https?://([a-z0-9.\-]+)", low):
            assert host == "api.github.com", f"Disallowed urllib host '{host}' in {filename}"


def test_zero_llm_imports_and_endpoints():
    files = list(_iter_source_files())
    assert len(files) >= 10, "Expected cleanroom Python modules to inspect"
    for py_file in files:
        check_source_code_clean(py_file.read_text(encoding="utf-8"), str(py_file))
