"""Streamlit HPE Drive Health console.

Run the FastAPI replay/API first, then:
  HPE_API_URL=http://127.0.0.1:8600 uv run streamlit run streamlit_app.py
"""
from __future__ import annotations

import os
from datetime import date
from typing import Any
from urllib.parse import quote

import pandas as pd
import requests
import streamlit as st

API = os.getenv("HPE_API_URL", "http://127.0.0.1:8600").rstrip("/")
TIMEOUT = (5, 90)

st.set_page_config(page_title="HPE | Drive Health", page_icon="🟩", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;750&display=swap');
:root { color-scheme: light !important; }
html, body, [class*="css"], [data-testid="stAppViewContainer"] { font-family:Inter,Arial,sans-serif !important; color:#202522 !important; }
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] { background:#f3f6f4 !important; color:#202522 !important; }
[data-testid="stHeader"] { background:#f3f6f4 !important; }
.block-container { padding-top:1.25rem !important; padding-bottom:2rem !important; max-width:1580px !important; }
[data-testid="stSidebar"] { background:#ffffff !important; border-right:1px solid #dce4df !important; }
[data-testid="stSidebar"] * { color:#26332e !important; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#26332e !important; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color:#78847e !important; }
[data-testid="stSidebar"] [role="radiogroup"] label { color:#26332e !important; font-weight:550 !important; }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) { background:#e5f5ef !important; border-radius:7px !important; }
.brand { display:flex; align-items:center; gap:12px; font-size:20px; font-weight:750; padding:5px 0 20px; color:#202522 !important; }
.brand-mark { font-size:25px; letter-spacing:-2px; font-weight:800; color:#202522 !important; }
.brand-box { width:25px; height:15px; border:4px solid #00a982; display:inline-block; }
.topline { display:flex; justify-content:space-between; align-items:center; gap:14px; padding:3px 0 15px; border-bottom:1px solid #dfe6e2; margin-bottom:20px; color:#66736d !important; font-size:13px; }
.topline * { color:inherit; }
h1 { font-size:28px !important; font-weight:700 !important; letter-spacing:-.7px; margin:0 0 16px !important; color:#202522 !important; }
h2 { font-size:19px !important; font-weight:700 !important; color:#202522 !important; }
h3 { font-size:16px !important; font-weight:650 !important; color:#202522 !important; }
p, label, span, li, [data-testid="stMetricLabel"], [data-testid="stMetricValue"] { color:inherit; }
.kpi { background:#ffffff; border:1px solid #dce4df; border-radius:10px; padding:14px 16px 12px; min-height:104px; box-shadow:0 1px 2px rgba(20,40,30,.035); }
.kpi-label { color:#65726c !important; font-size:13px; font-weight:600; }
.kpi-value { font-size:30px; line-height:1.35; font-weight:750; color:#202522 !important; letter-spacing:-.7px; }
.kpi-sub { color:#78847e !important; font-size:12px; }
.panel-title { font-size:17px; font-weight:700; margin-bottom:12px; color:#202522 !important; }
.approval { background:#fffaf0; color:#2b2a24 !important; border:1px solid #ead9a7; border-radius:8px; padding:14px; margin:8px 0; }
.approval * { color:#2b2a24 !important; }
.pill { background:#edf5f1; color:#315f50 !important; padding:5px 10px; border-radius:16px; font-size:12px; font-weight:650; display:inline-block; margin-right:5px; }
.green { color:#008b6b !important; font-weight:650; }
.muted { color:#68756f !important; font-size:13px; }
div.stButton > button { border-radius:7px !important; font-weight:650 !important; border:1px solid #d4ded8 !important; color:#26332e !important; background:#ffffff !important; }
div.stButton > button[kind="primary"] { background:#009f7b !important; border-color:#009f7b !important; color:#ffffff !important; }
[data-testid="stDataFrame"], [data-testid="stDataEditor"] { border:1px solid #e0e6e2 !important; border-radius:8px !important; overflow:hidden !important; }
[data-testid="stDataFrame"] * { color:#202522 !important; }
[data-testid="stVerticalBlockBorderWrapper"] { border:1px solid #dce4df !important; border-radius:10px !important; background:#ffffff !important; }
[data-testid="stVerticalBlockBorderWrapper"] > div { background:#ffffff !important; }
[data-testid="stProgress"] > div > div { background:#00a982 !important; }
[data-baseweb="select"] > div, [data-baseweb="input"] > div { background:#ffffff !important; border-color:#d5dfd9 !important; }
[data-baseweb="select"] *, input, textarea { color:#202522 !important; }
hr { border-color:#e3e9e5 !important; }
</style>
""", unsafe_allow_html=True)


def api(path: str, method: str = "GET", **kwargs: Any) -> Any:
    try:
        response = requests.request(method, f"{API}{path}", timeout=TIMEOUT, **kwargs)
        response.raise_for_status()
        if response.content:
            return response.json()
        return {}
    except requests.RequestException as exc:
        detail = ""
        if getattr(exc, "response", None) is not None:
            detail = f" — {exc.response.text[:500]}"
        st.error(f"Could not reach the HPE API at {API}: {exc}{detail}")
        return None


def fmt(value: Any) -> str:
    if value is None:
        return "–"
    if isinstance(value, (int, float)):
        return f"{value:,.0f}" if float(value).is_integer() else f"{value:,.4f}"
    return str(value)


def table(rows: list[dict[str, Any]], columns: list[str] | None = None, height: int = 340) -> None:
    if not rows:
        st.info("No records for this selection.")
        return
    frame = pd.DataFrame(rows)
    if columns:
        keep = [c for c in columns if c in frame.columns]
        frame = frame[keep]
    st.dataframe(frame, use_container_width=True, hide_index=True, height=height)


def panel_title(title: str, right: str = "") -> None:
    st.markdown(f'<div class="panel-title">{title}<span style="float:right;color:#008b6b;font-size:13px">{right}</span></div>', unsafe_allow_html=True)


def kpi(label: str, value: Any, sub: str, accent: bool = False) -> None:
    color = "#9b6900" if accent else "#202522"
    st.markdown(f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value" style="color:{color}">{fmt(value)}</div><div class="kpi-sub">{sub}</div></div>', unsafe_allow_html=True)


def get_meta() -> dict[str, Any] | None:
    return api("/api/operator/meta")


# Sidebar / navigation
with st.sidebar:
    st.markdown('<div class="brand"><span class="brand-mark">HPE</span><span class="brand-box"></span><span>Drive Health</span></div>', unsafe_allow_html=True)
    st.caption("DRIVE HEALTH")
    page = st.radio("Navigation", ["Operations", "Drive logs", "Actions", "Approvals", "Sites", "History", "Drive log intake"], label_visibility="collapsed")
    st.divider()
    st.caption("SETUP")
    st.markdown("Daily CSV intake")
    st.caption("Simulation only · No hardware control")

meta = get_meta()
if meta is None:
    st.stop()

dates = meta.get("dates", [])
default_date = meta.get("default_date") or (dates[-1] if dates else date.today().isoformat())
if "selected_day" not in st.session_state or st.session_state.selected_day not in dates:
    st.session_state.selected_day = default_date

# Header/date selector
head_left, head_right = st.columns([5, 2])
with head_left:
    st.markdown('<div class="topline"><span><b style="color:#202522">HPE</b>　<span style="color:#00a982">▰</span>　Drive Health</span></div>', unsafe_allow_html=True)
with head_right:
    selected = st.selectbox("Replay date", dates, index=dates.index(st.session_state.selected_day) if st.session_state.selected_day in dates else 0, label_visibility="collapsed", format_func=lambda x: date.fromisoformat(x).strftime("%-d %b %Y"))
    st.session_state.selected_day = selected

source_label = (meta.get("date_sources") or {}).get(selected, "q3_replay")
source_text = "Daily CSV upload" if source_label == "daily_upload" else "Recorded replay · Q3 2026"
st.markdown(f'<div style="text-align:right;color:#69736f;font-size:12px;margin-top:-8px">{source_text}</div>', unsafe_allow_html=True)

day = api(f"/api/operator/day/{quote(selected)}")
if day is None:
    st.stop()
k = day.get("kpis", {})
queue = day.get("queue", [])
approvals = day.get("approvals", [])
sites = day.get("sites", [])

if page == "Operations":
    st.markdown(f'<div style="display:flex;justify-content:space-between;align-items:center"><h1>Operations</h1><span class="muted">{date.fromisoformat(selected).strftime("%A, %-d %B %Y")}</span></div>', unsafe_allow_html=True)
    if day.get("source") == "daily_upload":
        if day.get("scoring_status") == "done":
            st.success("Daily upload scored with the frozen model. Agent actions are simulated; no hardware is controlled.")
        elif day.get("scoring_status") in ("not_scored", "failed"):
            st.warning("This upload is saved and visible, but has not produced model scores yet: " + str(day.get("scoring_reason") or "Open Drive log intake to review scoring readiness and run scoring."))
        else:
            st.info("This is a daily CSV upload, not a live drive connection.")
    cols = st.columns(5)
    cards = [
        ("Drive logs", k.get("drive_logs"), "Received today", False),
        ("Healthy", k.get("healthy"), "No action", False),
        ("At risk", k.get("at_risk"), "Flagged today", False),
        ("Actions", k.get("actions"), f'{fmt(k.get("watch"))} watch · {fmt(k.get("protective"))} protective', False),
        ("Pending approval", k.get("pending_approval"), f'{fmt(k.get("queued_tomorrow"))} queued', True),
    ]
    for col, item in zip(cols, cards):
        with col: kpi(*item)

    left, right = st.columns([1, 2.45], gap="small")
    with left:
        with st.container(border=True):
            panel_title("Pending approval")
            if approvals:
                a = approvals[0]
                st.markdown(f"""<div class="approval"><b>{a.get('drive_id','—')}</b><br><span class="muted">{a.get('site') or '—'} · {a.get('model') or '—'}</span><hr><div style="display:flex;justify-content:space-between"><span class="muted">Failure risk</span><b>{fmt(a.get('risk'))}</b></div><div style="display:flex;justify-content:space-between"><span class="muted">Action</span><b>{a.get('action','—')}</b></div><div style="display:flex;justify-content:space-between"><span class="muted">Hold reason</span><b>{a.get('hold_reason') or '—'}</b></div></div>""", unsafe_allow_html=True)
                st.caption(f"{max(0, len(approvals)-1)} more approval(s) in queue")
                if st.button("Review approvals", type="primary", use_container_width=True):
                    st.session_state.page_jump = "Approvals"
                    st.rerun()
            else:
                st.success("No pending approvals")
        with st.container(border=True):
            panel_title("At risk by site")
            if sites:
                maxrisk = max([int(x.get("at_risk") or 0) for x in sites] + [1])
                for s in sites[:8]:
                    count = int(s.get("at_risk") or 0)
                    st.markdown(f"**{s.get('site','—')}**　<span style='float:right'><b>{count:,}</b></span>", unsafe_allow_html=True)
                    st.progress(min(1.0, count / maxrisk))
            else: st.info("No site scores available.")
    with right:
        with st.container(border=True):
            panel_title("Action queue", f"All {fmt(len(queue))} ›")
            counts = {}
            for row in queue:
                label = row.get("action", "Other")
                counts[label] = counts.get(label, 0) + 1
            pills = "　".join([f'<span class="pill">{name} {fmt(n)}</span>' for name, n in counts.items()])
            st.markdown(pills or '<span class="muted">No actions recorded</span>', unsafe_allow_html=True)
            st.markdown("")
            table(queue[:100], ["drive_id", "site", "model", "risk", "action", "status"], 470)
    c1, c2 = st.columns([1.5, 1])
    with c1:
        with st.container(border=True):
            panel_title("Drive logs", f'{fmt(k.get("drive_logs"))} ›')
            table(day.get("drive_logs_sample", []), ["drive_id", "site", "model", "risk", "reallocated_sectors", "pending_sectors"], 250)
    with c2:
        with st.container(border=True):
            panel_title("Outcomes")
            out = day.get("outcomes", {})
            for label, key in [("Prevented", "prevented"), ("Warned failures", "warned_failures"), ("Late failures", "late_failures"), ("No warning", "no_warning"), ("False alarms", "false_alarms")]:
                st.markdown(f"<div style='display:flex;justify-content:space-between;padding:7px 0;border-bottom:1px solid #edf0ee'><span>{label}</span><b>{fmt(out.get(key))}</b></div>", unsafe_allow_html=True)

elif page == "Drive logs":
    st.title("Drive logs")
    qcol, scol, rcol = st.columns([2, 1, 1])
    with qcol: query = st.text_input("Search drive ID")
    with scol: site = st.selectbox("Site", ["All sites"] + meta.get("sites", []))
    with rcol: risk_filter = st.selectbox("Health", ["All drives", "At risk", "Healthy"])
    data = api(f"/api/operator/logs/{quote(selected)}", params={"q": query, "site": "" if site == "All sites" else site, "risk": {"At risk":"at_risk","Healthy":"healthy"}.get(risk_filter,""), "page": 1, "size": 200})
    if data:
        st.caption(f'{fmt(data.get("total"))} drive logs · {selected}')
        table(data.get("rows", []), height=610)

elif page == "Actions":
    st.title("Actions")
    st.caption("Recorded actions for the selected replay date.")
    table(queue, ["drive_id", "site", "model", "risk", "action", "status", "hold_reason"], 650)
    if day.get("source") == "daily_upload" and day.get("scoring_status") != "done":
        st.warning("No model-generated action queue is available until scoring completes.")

elif page == "Approvals":
    st.title("Approvals")
    if not approvals:
        st.success("There are no pending approvals for this date.")
    for a in approvals:
        with st.container(border=True):
            st.subheader(a.get("drive_id", "Drive"))
            st.caption(f'{a.get("site") or "—"} · {a.get("model") or "—"}')
            x, y, z = st.columns(3)
            x.metric("Failure risk", fmt(a.get("risk")))
            y.metric("Proposed action", a.get("action", "—"))
            z.metric("Hold reason", a.get("hold_reason") or "—")
            st.info("Recorded replay is read-only. Daily-upload approvals are available under Drive log intake after scoring.")
    st.divider()
    st.subheader("Daily upload approvals")
    imports = api("/api/intake") or []
    completed = [x for x in imports if x.get("accepted")]
    if not completed:
        st.caption("No daily uploads yet.")
    for imp in completed:
        iid = imp.get("id")
        act = api(f"/api/intake/{quote(str(iid))}/actions") or {}
        for a in act.get("actions", []):
            if a.get("status") not in ("pending", "Pending", "review_requested"):
                continue
            with st.container(border=True):
                st.markdown(f"**{a.get('drive_id')}**　<span class='pill'>Pending</span>", unsafe_allow_html=True)
                st.caption(f'{imp.get("date")} · {a.get("site") or "—"} · {a.get("action")}')
                yes, no = st.columns(2)
                if yes.button("Approve", key=f"approve-{iid}-{a.get('action_id')}", type="primary"):
                    result = api(f"/api/intake/{quote(str(iid))}/actions/{quote(str(a.get('action_id')) )}/decision", "POST", json={"approve": True, "operator_id":"operator-console", "reason_code":"operator_approved", "comment":"Approved in Streamlit console"})
                    if result is not None: st.success("Approval submitted."); st.rerun()
                if no.button("Decline", key=f"decline-{iid}-{a.get('action_id')}"):
                    result = api(f"/api/intake/{quote(str(iid))}/actions/{quote(str(a.get('action_id')) )}/decision", "POST", json={"approve": False, "operator_id":"operator-console", "reason_code":"operator_declined", "comment":"Declined in Streamlit console"})
                    if result is not None: st.success("Decision submitted."); st.rerun()

elif page == "Sites":
    st.title("Sites")
    table(sites, ["site", "at_risk", "drive_logs", "share"], 600)
    if day.get("source") == "daily_upload" and day.get("scoring_status") != "done":
        st.info("Site drive counts are available from intake; risk counts require successful scoring.")
    if sites:
        frame = pd.DataFrame(sites).sort_values("at_risk", ascending=False)
        st.bar_chart(frame.set_index("site")[["at_risk"]], height=260)

elif page == "History":
    st.title("History")
    history = api("/api/operator/history")
    if history:
        table(history.get("days", []), ["date", "drive_logs", "at_risk", "actions", "pending_approval", "queued_tomorrow", "failures", "prevented"], 620)
        days = history.get("days", [])
        if days:
            st.subheader("Fleet trend")
            st.line_chart(pd.DataFrame(days).set_index("date")[["drive_logs", "at_risk", "actions"]], height=280)

elif page == "Drive log intake":
    st.title("Drive log intake")
    st.caption("Upload one daily Backblaze-format CSV. The original Q3 replay remains unchanged; actions are simulated only.")
    uploaded = st.file_uploader("Daily drive-log CSV", type=["csv"], accept_multiple_files=False)
    if uploaded is not None and st.button("Validate and save daily CSV", type="primary"):
        with st.spinner("Validating and recording upload…"):
            try:
                response = requests.post(f"{API}/api/intake/upload", params={"filename": uploaded.name}, data=uploaded.getvalue(), timeout=TIMEOUT)
                response.raise_for_status()
                result = response.json()
                st.session_state.last_upload_id = result.get("id")
                if result.get("accepted") and result.get("id"):
                    score_response = requests.post(
                        f"{API}/api/intake/{quote(str(result['id']))}/score",
                        timeout=TIMEOUT,
                    )
                    score_response.raise_for_status()
                    result = score_response.json()
            except requests.RequestException as exc:
                st.error(f"Upload failed: {exc}")
                result = None
        if result:
            if result.get("accepted"):
                st.success(f"Accepted · {result.get('date')} · {fmt(result.get('drive_logs'))} drive logs")
            else:
                st.error("Upload rejected")
            if result.get("errors"):
                for e in result["errors"]: st.error(e)
            if result.get("warnings"):
                for w in result["warnings"]: st.warning(w)
            st.json({key: result.get(key) for key in ["date", "rows_in_file", "drives", "models", "history", "scoring", "site_breakdown"] if key in result})
    st.divider()
    imports = api("/api/intake") or []
    st.subheader("Upload history")
    if imports:
        table(imports, ["id", "date", "filename", "accepted", "drive_logs", "scoring_status"], 280)
        options = {f'{x.get("date","—")} · {x.get("filename","upload")} · {x.get("id")}': x.get("id") for x in imports if x.get("id")}
        if options:
            choice = st.selectbox("Select an upload", list(options.keys()))
            iid = str(options[choice])
            detail = api(f"/api/intake/{quote(iid)}")
            if detail:
                st.markdown("**Selected upload details**")
                st.json({key: detail.get(key) for key in ["date", "accepted", "drive_logs", "history", "scoring", "warnings", "errors"] if key in detail})
                score_status = (detail.get("scoring") or {}).get("status")
                if detail.get("accepted") and score_status not in ("done", "running"):
                    if st.button("Run scoring and agent", type="primary"):
                        result = api(f"/api/intake/{quote(iid)}/score", "POST")
                        if result is not None: st.success("Scoring requested. Refresh this page to see progress."); st.rerun()
                if score_status == "running":
                    st.info("Scoring is running. Refresh the page to update its status.")
                if score_status == "done":
                    st.success("Scoring completed.")
                    actions = api(f"/api/intake/{quote(iid)}/actions") or {}
                    table(actions.get("actions", []), ["drive_id", "site", "risk", "action", "status", "rationale"], 360)
                    logs = api(f"/api/intake/{quote(iid)}/logs", params={"page":1,"size":100})
                    if logs: 
                        st.subheader("Scored drive logs")
                        table(logs.get("rows", []), height=350)
    else:
        st.info("No daily CSV uploads have been recorded yet.")

st.markdown('<div style="padding-top:14px;color:#87908c;font-size:11px;border-top:1px solid #e2e7e4">HPE Drive Health · Q3 2026 recorded replay + daily CSV intake · Simulation only · No hardware commands are sent.</div>', unsafe_allow_html=True)
