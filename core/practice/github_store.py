"""
core/practice/github_store.py
WP31.2: Zero-dependency GitHub Contents API client for persisting PYQ ledger JSON
on a dedicated `ledger-data` branch (never `main`, so Streamlit Cloud does not redeploy).
Strictly locked to `api.github.com` via stdlib `urllib.request`.
"""

from __future__ import annotations

import base64
import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, Optional, Tuple

GITHUB_API_HOST = "api.github.com"
DEFAULT_LEDGER_BRANCH = "ledger-data"
DEFAULT_LEDGER_PATH = "ledger/pyq_ledger.json"


def empty_ledger_doc() -> Dict[str, Any]:
    return {
        "sessions": [],
        "attempts": [],
        "mistake_vault": [],
        "scheduled_retests": [],
        "saved_flashcards": [],
        "user_settings": {},
        "ai_coach_cache": {},
        "user_classification_overrides": {},
        "study_artifacts_cache": {},
    }


def normalize_ledger_doc(doc: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    base = empty_ledger_doc()
    if not isinstance(doc, dict):
        return base
    for k in ("sessions", "attempts", "mistake_vault", "scheduled_retests", "saved_flashcards"):
        if isinstance(doc.get(k), list):
            base[k] = [dict(x) for x in doc[k] if isinstance(x, dict)] if k in ("scheduled_retests", "saved_flashcards") else doc[k]
    if isinstance(doc.get("user_settings"), dict):
        base["user_settings"] = {str(k): str(v) for k, v in doc["user_settings"].items()}
    if isinstance(doc.get("ai_coach_cache"), dict):
        base["ai_coach_cache"] = dict(doc["ai_coach_cache"])
    if isinstance(doc.get("study_artifacts_cache"), dict):
        base["study_artifacts_cache"] = dict(doc["study_artifacts_cache"])
    if isinstance(doc.get("user_classification_overrides"), dict):
        base["user_classification_overrides"] = {
            str(k): dict(v)
            for k, v in doc["user_classification_overrides"].items()
            if isinstance(v, dict)
        }
    return base


def merge_ledger_docs(remote_doc: Optional[Dict[str, Any]], local_doc: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Union-merges remote and local ledgers on 409/422 conflict so neither device loses progress."""
    rem = normalize_ledger_doc(remote_doc)
    loc = normalize_ledger_doc(local_doc)

    sess_map: Dict[str, Dict[str, Any]] = {}
    for s in rem["sessions"] + loc["sessions"]:
        if isinstance(s, dict) and s.get("session_id"):
            sess_map[str(s["session_id"])] = s

    att_map: Dict[str, Dict[str, Any]] = {}
    for a in rem["attempts"] + loc["attempts"]:
        if isinstance(a, dict) and a.get("attempt_id"):
            att_map[str(a["attempt_id"])] = a

    vault_map: Dict[str, Dict[str, Any]] = {}
    for v in rem["mistake_vault"] + loc["mistake_vault"]:
        if not isinstance(v, dict) or not v.get("question_id"):
            continue
        qid = str(v["question_id"])
        prev = vault_map.get(qid)
        if prev is None:
            vault_map[qid] = v
        else:
            t_prev = str(prev.get("updated_at") or prev.get("created_at") or "")
            t_cur = str(v.get("updated_at") or v.get("created_at") or "")
            if t_cur >= t_prev:
                vault_map[qid] = v

    overrides_map: Dict[str, Dict[str, Any]] = {}
    for src in (rem["user_classification_overrides"], loc["user_classification_overrides"]):
        for qid_raw, ov in src.items():
            if not isinstance(ov, dict):
                continue
            qid = str(ov.get("question_id") or qid_raw).strip()
            if not qid:
                continue
            prev = overrides_map.get(qid)
            if prev is None:
                overrides_map[qid] = dict(ov)
            else:
                t_prev = str(prev.get("updated_at") or prev.get("created_at") or "")
                t_cur = str(ov.get("updated_at") or ov.get("created_at") or "")
                if t_cur >= t_prev:
                    overrides_map[qid] = dict(ov)

    retest_map: Dict[str, Dict[str, Any]] = {}
    for item in rem.get("scheduled_retests", []) + loc.get("scheduled_retests", []):
        if not isinstance(item, dict) or not item.get("retest_id"):
            continue
        rid = str(item["retest_id"])
        prev = retest_map.get(rid)
        if prev is None:
            retest_map[rid] = dict(item)
        else:
            t_prev = str(prev.get("updated_at") or prev.get("created_at") or "")
            t_cur = str(item.get("updated_at") or item.get("created_at") or "")
            if t_cur >= t_prev:
                retest_map[rid] = dict(item)

    flashcard_map: Dict[str, Dict[str, Any]] = {}
    for item in rem.get("saved_flashcards", []) + loc.get("saved_flashcards", []):
        if not isinstance(item, dict) or not item.get("card_id"):
            continue
        cid = str(item["card_id"])
        prev = flashcard_map.get(cid)
        if prev is None:
            flashcard_map[cid] = dict(item)
        else:
            t_prev = str(prev.get("updated_at") or prev.get("created_at") or "")
            t_cur = str(item.get("updated_at") or item.get("created_at") or "")
            if t_cur >= t_prev:
                flashcard_map[cid] = dict(item)

    # Distinct unfinished tests can be saved concurrently on different devices.
    settings = {**rem["user_settings"], **loc["user_settings"]}
    for key in list(settings):
        if not key.startswith("_test_draft:"):
            continue
        if key.split(":", 1)[1] in sess_map:
            settings.pop(key)
            continue
        versions = [s[key] for s in (rem["user_settings"], loc["user_settings"]) if key in s]
        if "" in versions:
            settings[key] = ""
        elif len(versions) > 1:
            try:
                settings[key] = max(versions, key=lambda raw: float(json.loads(raw).get("draft_saved_ts") or 0))
            except (ValueError, TypeError, AttributeError):
                pass

    return {
        "sessions": list(sess_map.values()),
        "attempts": list(att_map.values()),
        "mistake_vault": list(vault_map.values()),
        "scheduled_retests": list(retest_map.values()),
        "saved_flashcards": list(flashcard_map.values()),
        "user_settings": settings,
        "ai_coach_cache": {**rem["ai_coach_cache"], **loc["ai_coach_cache"]},
        "user_classification_overrides": overrides_map,
        # Immutable cache entries keyed by content hash: union, local wins.
        "study_artifacts_cache": {**rem.get("study_artifacts_cache", {}), **loc.get("study_artifacts_cache", {})},
    }


class GitHubLedgerClient:
    """Reads/writes a single JSON ledger on a dedicated GitHub branch using stdlib urllib.request."""

    def __init__(
        self,
        repo: str,
        token: str,
        branch: str = DEFAULT_LEDGER_BRANCH,
        file_path: str = DEFAULT_LEDGER_PATH,
    ):
        self.repo = repo.strip().strip("/")
        self.token = token.strip()
        self.branch = (branch or DEFAULT_LEDGER_BRANCH).strip()
        if self.branch == "main":
            raise ValueError("Refusing to write ledger to 'main' branch; use 'ledger-data'.")
        self.file_path = file_path.strip("/")
        self.last_sha: Optional[str] = None
        self._branch_verified = False  # skip the GET-ref round trip on repeat saves

    def _request(self, method: str, endpoint: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        url = f"https://{GITHUB_API_HOST}{endpoint}"
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme != "https" or parsed.netloc != GITHUB_API_HOST:
            raise ValueError(f"Disallowed GitHub API host: {url}")

        headers = {
            "Authorization": f"Bearer {self.token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "ExamForge-Ledger",
        }
        body: Optional[bytes] = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            body = json.dumps(payload).encode("utf-8")

        req = urllib.request.Request(url, data=body, headers=headers, method=method.upper())
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else {}

    def ensure_branch(self) -> None:
        if self._branch_verified:
            return
        ref_ep = f"/repos/{self.repo}/git/ref/heads/{urllib.parse.quote(self.branch, safe='')}"
        try:
            self._request("GET", ref_ep)
            self._branch_verified = True
            return
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise

        # Resolve base SHA from repository's default branch (fallback to 'main')
        repo_info = self._request("GET", f"/repos/{self.repo}")
        default_branch = str(repo_info.get("default_branch") or "main")
        base_ref = self._request(
            "GET",
            f"/repos/{self.repo}/git/ref/heads/{urllib.parse.quote(default_branch, safe='')}",
        )
        base_sha = base_ref["object"]["sha"]
        try:
            self._request(
                "POST",
                f"/repos/{self.repo}/git/refs",
                {"ref": f"refs/heads/{self.branch}", "sha": base_sha},
            )
        except urllib.error.HTTPError as exc:
            if exc.code != 422:  # 422 if another writer created it concurrently
                raise
        self._branch_verified = True

    def load_ledger(self) -> Tuple[Dict[str, Any], Optional[str]]:
        ep = f"/repos/{self.repo}/contents/{self.file_path}?ref={urllib.parse.quote(self.branch, safe='')}"
        try:
            data = self._request("GET", ep)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                self.last_sha = None
                return empty_ledger_doc(), None
            raise

        self.last_sha = data.get("sha")
        raw_b64 = str(data.get("content", "")).replace("\n", "")
        if not raw_b64:
            return empty_ledger_doc(), self.last_sha
        decoded = base64.b64decode(raw_b64).decode("utf-8")
        return normalize_ledger_doc(json.loads(decoded)), self.last_sha

    def save_ledger(
        self,
        ledger: Dict[str, Any],
        sha: Optional[str] = None,
        message: str = "Update ExamForge PYQ ledger",
    ) -> str:
        self.ensure_branch()
        use_sha = sha if sha is not None else self.last_sha
        raw_json = json.dumps(normalize_ledger_doc(ledger), indent=2, ensure_ascii=False)
        b64_content = base64.b64encode(raw_json.encode("utf-8")).decode("ascii")

        ep = f"/repos/{self.repo}/contents/{self.file_path}"
        payload: Dict[str, Any] = {
            "message": message,
            "content": b64_content,
            "branch": self.branch,
        }
        if use_sha:
            payload["sha"] = use_sha

        try:
            res = self._request("PUT", ep, payload)
        except urllib.error.HTTPError as exc:
            if exc.code in (409, 422):
                remote_doc, fresh_sha = self.load_ledger()
                merged = merge_ledger_docs(remote_doc, ledger)
                merged_json = json.dumps(merged, indent=2, ensure_ascii=False)
                payload["content"] = base64.b64encode(merged_json.encode("utf-8")).decode("ascii")
                if fresh_sha:
                    payload["sha"] = fresh_sha
                res = self._request("PUT", ep, payload)
            else:
                raise

        new_sha = str(res.get("content", {}).get("sha") or "")
        if new_sha:
            self.last_sha = new_sha
        return new_sha
