"""Persist Streamlit workflow state across page tabs and reruns."""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Any


APP_DIR = Path(__file__).resolve().parent
STATE_PATH = APP_DIR / ".streamlit" / "candidate_state.json"
STATE_KEYS = {
    "jd_text": "",
    "jd_profile": None,
    "results": [],
    "resumes_raw": [],
}


def _safe_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _safe_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_safe_json(v) for v in value]
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def load_saved_state() -> dict:
    if not STATE_PATH.exists():
        return {}
    try:
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def bootstrap_state(st) -> None:
    saved = load_saved_state()
    for key, default in STATE_KEYS.items():
        if key not in st.session_state:
            st.session_state[key] = saved.get(key, default)
        elif not st.session_state[key] and saved.get(key):
            st.session_state[key] = saved[key]


def persist_state(st) -> None:
    payload = {key: _safe_json(st.session_state.get(key, default)) for key, default in STATE_KEYS.items()}
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def clear_state(st) -> None:
    for key, default in STATE_KEYS.items():
        st.session_state[key] = default
    try:
        STATE_PATH.unlink()
    except FileNotFoundError:
        pass


def render_sidebar_controls(st, *, title: str = "Workflow") -> None:
    """Show a small shared sidebar summary and reset control on every page."""
    st.sidebar.title("Navigation")
    st.sidebar.markdown("Move through the workflow from role setup to export.")
    st.sidebar.markdown("---")

    if st.session_state.get("jd_profile"):
        st.sidebar.success("Role profile ready")
    else:
        st.sidebar.info("Role profile pending")

    st.sidebar.metric("Candidates", len(st.session_state.get("results", [])))
    if st.sidebar.button("Reset workflow", use_container_width=True):
        clear_state(st)
        st.rerun()

    st.sidebar.markdown("---")
    st.sidebar.caption(title)
