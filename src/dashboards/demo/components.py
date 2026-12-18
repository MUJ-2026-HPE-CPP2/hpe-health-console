"""Building blocks of the Q3 replay demo app (src/dashboards/demo/app.py).

Pure functions (fleet raster, costs, feed text) are kept apart from the Streamlit
calls so they can be unit-tested (tests/unit/test_demo_components.py).

Colour: a dark surface; the fleet map uses the status palette for outcomes (good =
prevented, serious = failed after a warning, critical = unplanned failure), blue for
drives the agent protected, yellow for drives on watch, violet for decisions waiting
on a person. Every colour on screen also has a label (legend chips, feed text).
"""

from __future__ import annotations

import datetime as dt
import html
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import altair as alt
import numpy as np
import polars as pl
from PIL import Image, ImageDraw, ImageFont

from src.simulator.replay import STATE_CODES, cost_timeline

# --- palette ---------------------------------------------------------------------------

SURFACE = "#0e1117"
PANEL = "#161b22"
TEXT = "#e6edf3"
TEXT_2 = "#9aa4af"
GRID = "#30363d"
HEALTHY = "#2a3441"
WATCH = "#d28e05"
REVIEW = "#9887ef"
PROTECTED = "#338ced"
GOOD = "#0aac23"
SERIOUS = "#f18a59"
CRITICAL = "#dc3c3d"
MUTED = "#5b6573"
LATE = "#c9a0dc"  # acted on, a false alarm at 30 days, failed later: an uncredited early warning
FEATURE_BAR = "#7d8fb3"  # the model panel's feature bars (one series)
REACTIVE = "#e76624"  # categorical slot 2 (orange), the "without the agent" series

STATE_COLORS = {
    "healthy": HEALTHY,
    "warned": WATCH,
    "review": REVIEW,
    "cordon": PROTECTED,
    "migrate": PROTECTED,
    "drain": PROTECTED,
    "prevented": GOOD,
    "warned_failure": SERIOUS,
    "surprise": CRITICAL,
    "false_alarm": MUTED,
    "declined": MUTED,
    "late_failure": LATE,
}

# Short labels: the legend sits on one line under the (compact) fleet map.
LEGEND = (
    ("Healthy", HEALTHY),
    ("On watch", WATCH),
    ("Needs approval", REVIEW),
    ("Protected", PROTECTED),
    ("Prevented", GOOD),
    ("Failed after warning", SERIOUS),
    ("Unplanned", CRITICAL),
    ("Failed after false alarm", LATE),
    ("False alarm", MUTED),
)

#: kind -> (icon, headline, colour), for the feed and the toasts
EVENT_STYLE: dict[str, tuple[str, str, str]] = {
    "prevented": ("🛡️", "Failure prevented", GOOD),
    "surprise": ("⚠️", "Unplanned failure", CRITICAL),
    "warned_failure": ("🟠", "Failed after a warning", SERIOUS),
    "late_failure": ("🟣", "Failed after a false alarm", LATE),
    "false_alarm": ("◻️", "False alarm", MUTED),
    "drain": ("⏏️", "Drained", PROTECTED),
    "migrate": ("🔀", "Data migrated off", PROTECTED),
    "cordon": ("🚧", "Cordoned", PROTECTED),
    "review_requested": ("✋", "Needs a human decision", REVIEW),
    "review_approved": ("✅", "Approved by operator", REVIEW),
    "review_rejected": ("🚫", "Declined by operator", REVIEW),
    "review_expired": ("⌛", "Failed while awaiting approval", CRITICAL),
    "warn": ("👁️", "Put on watch", WATCH),
    "outcome_pending": ("⏳", "Outcome not known yet", MUTED),
}
#: feed order within a day: outcomes first, then people, then actions
FEED_PRIORITY = {k: i for i, k in enumerate(EVENT_STYLE)}


def _rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


STATE_LUT = np.zeros((max(STATE_CODES.values()) + 1, 3), dtype=np.uint8)
for _name, _code in STATE_CODES.items():
    STATE_LUT[_code] = _rgb(STATE_COLORS[_name])


# --- the bundle --------------------------------------------------------------------------


@dataclass
class Bundle:
    """A recorded replay (pipelines/replay_quarter.py output)."""

    path: Path
    meta: dict[str, Any]
    days: pl.DataFrame
    events: pl.DataFrame
    drives: pl.DataFrame
    states: np.ndarray
    risk: pl.DataFrame
    spotlight: pl.DataFrame
    model: dict[str, Any] | None = None  # model.json, if the recording has one

    @property
    def dates(self) -> list[dt.date]:
        return [dt.date.fromisoformat(d) for d in self.meta["dates"]]


def load_bundle(path: Path) -> Bundle:
    return Bundle(
        path=path,
        meta=json.loads((path / "meta.json").read_text()),
        days=pl.read_parquet(path / "days.parquet"),
        events=pl.read_parquet(path / "events.parquet"),
        drives=pl.read_parquet(path / "drives.parquet"),
        states=np.load(path / "states.npy"),
        risk=pl.read_parquet(path / "risk.parquet"),
        spotlight=pl.read_parquet(path / "spotlight.parquet"),
        model=json.loads((path / "model.json").read_text())
        if (path / "model.json").exists()
        else None,
    )


# --- fleet map ---------------------------------------------------------------------------

GUTTER = 112
HEADER = 26  # rows above the map for the column heading
LABEL_ROWS = 40  # a band shorter than this gets its name and count on one line
SCALE = 2


@dataclass
class FleetLayout:
    rows: np.ndarray
    cols: np.ndarray
    height: int
    width: int
    labels: list[dict]


def fleet_layout(drives: pl.DataFrame, height: int, width: int, labels: list[dict]) -> FleetLayout:
    ordered = drives.sort("drive_idx")
    return FleetLayout(
        rows=ordered["row"].to_numpy().astype(np.int32),
        cols=ordered["col"].to_numpy().astype(np.int32),
        height=height,
        width=width,
        labels=labels,
    )


def _font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def drive_count(n: int) -> str:
    """'116k drives', exact below a thousand ('432 drives')."""
    return f"{n / 1000:.0f}k drives" if n >= 1000 else f"{n:,} drive{'s' if n != 1 else ''}"


def render_fleet(
    layout: FleetLayout,
    states: np.ndarray,
    *,
    risk_idx: np.ndarray | None = None,
    risk_bucket: np.ndarray | None = None,
    highlights: list[tuple[int, str]] | None = None,
) -> Image.Image:
    """The fleet as one pixel per drive (scaled by SCALE): datacenter blocks top to
    bottom, vault tiles of 20 pods x 60 slots. `states` is the per-drive display code;
    drives at or above the warn tier that the agent has not touched glow faintly by
    tier; `highlights` (drive_idx, colour) are today's events, drawn as rings."""
    canvas = np.empty((layout.height + HEADER, layout.width + GUTTER, 3), dtype=np.uint8)
    canvas[:] = _rgb(SURFACE)
    colors = STATE_LUT[states]
    if risk_idx is not None and risk_bucket is not None and risk_idx.size:
        untouched = states[risk_idx] == STATE_CODES["healthy"]
        idx = risk_idx[untouched]
        alpha = (0.25 + 0.15 * risk_bucket[untouched].astype(np.float32))[:, None]
        base = colors[idx].astype(np.float32)
        colors[idx] = (base * (1 - alpha) + np.array(_rgb(WATCH)) * alpha).astype(np.uint8)
    canvas[layout.rows + HEADER, layout.cols + GUTTER] = colors
    big = np.repeat(np.repeat(canvas, SCALE, axis=0), SCALE, axis=1)
    image = Image.fromarray(big)
    draw = ImageDraw.Draw(image)
    font = _font(40)
    small = _font(30)
    draw.text((8, 2), "DATA CENTER", fill=TEXT_2, font=_font(36))
    draw.line((8, HEADER * SCALE - 8, GUTTER * SCALE - 16, HEADER * SCALE - 8), fill=GRID, width=2)
    starts = [label["row"] for label in layout.labels] + [layout.height]
    for k, label in enumerate(layout.labels):
        y = (label["row"] + HEADER) * SCALE
        draw.text((8, y), label["name"], fill=TEXT, font=font)
        count = drive_count(label["drives"])
        if starts[k + 1] - label["row"] >= LABEL_ROWS:
            draw.text((8, y + 44), count, fill=TEXT_2, font=small)
        else:  # a short band: the count beside the name, so it never runs into the next one
            x = 8 + draw.textlength(label["name"], font=font) + 10
            draw.text((x, y + 8), count, fill=TEXT_2, font=small)
    for drive_idx, color in highlights or []:
        if drive_idx < 0:
            continue
        x = (int(layout.cols[drive_idx]) + GUTTER) * SCALE
        y = (int(layout.rows[drive_idx]) + HEADER) * SCALE
        r = 11
        draw.ellipse((x - r, y - r, x + r, y + r), outline=color, width=3)
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)
    return image


#: Failures that cost a full unplanned incident: everything but a prevented one.
UNPLANNED_KINDS = ("warned_failure", "surprise", "late_failure")


def unplanned_failures(counts: dict[str, Any]) -> int:
    """Unplanned failures from a KPI row or an event-kind count (older replays have no
    `late_failure`)."""
    return sum(int(counts.get(k) or 0) for k in UNPLANNED_KINDS)


STATE_LABELS = {
    "healthy": "Healthy",
    "warned": "On watch",
    "review": "Awaiting approval",
    "cordon": "Cordoned by the agent",
    "migrate": "Data migrated by the agent",
    "drain": "Drained by the agent",
    "prevented": "Failed: prevented (data was safe)",
    "warned_failure": "Failed after a warning",
    "surprise": "Unplanned failure",
    "false_alarm": "False alarm",
    "late_failure": "Failed after a false alarm (acted on, failed after 30 days)",
    "declined": "Action declined by an operator",
}
MAP_HEIGHT = 305  # px: the fleet map's fixed on-screen height, image and hover chart alike


def hover_points(
    drives: pl.DataFrame,
    risk_today: pl.DataFrame,
    events_today: pl.DataFrame,
    states: np.ndarray,
) -> pl.DataFrame:
    """One row per drive worth hovering today: every drive at or above the watch line
    (with its risk score) and every drive with an event today. Positions are the
    rendered map's pixel centres (render_fleet)."""
    codes = {v: k for k, v in STATE_CODES.items()}
    event_ids = (
        events_today.filter(pl.col("drive_id").is_not_null())
        .group_by("drive_id", maintain_order=True)
        .agg(pl.col("kind").unique(maintain_order=True))
    )
    event_idx = drives.join(event_ids, on="drive_id", how="inner").select("drive_idx", "kind")
    risk = risk_today.select(
        "drive_idx", "bucket", *(["p_fail"] if "p_fail" in risk_today.columns else [])
    )
    idx = pl.concat(
        [risk.select("drive_idx"), event_idx.select("drive_idx")], how="vertical"
    ).unique()
    if idx.is_empty():
        return pl.DataFrame()
    pts = (
        idx.join(drives, on="drive_idx", how="left")
        .join(risk, on="drive_idx", how="left")
        .join(event_idx, on="drive_idx", how="left")
    )
    rows = []
    for r in pts.iter_rows(named=True):
        state = codes.get(int(states[r["drive_idx"]]), "healthy")
        score = r.get("p_fail")
        today = ", ".join(EVENT_STYLE.get(k, ("", k, ""))[1] for k in (r.get("kind") or []))
        rows.append(
            {
                "x": (int(r["col"]) + GUTTER) * SCALE + SCALE / 2,
                "y": (int(r["row"]) + HEADER) * SCALE + SCALE / 2,
                "drive": r["drive_id"],
                "model": _model(r),
                "where": _where(r) or "position unknown",
                "score": f"{score:.3f}" if score is not None else "not scored today",
                "level": RISK_LEVELS.get(r.get("bucket") or 0, "below the watch line"),
                "status": STATE_LABELS.get(state, state),
                "today": today or "—",
                "event": bool(today),
            }
        )
    return pl.DataFrame(rows)


def fleet_hover_chart(image: Image.Image, points: pl.DataFrame, height: int = MAP_HEIGHT):
    """The rendered fleet map as a chart background, with a hover target on each drive
    in `points` (hover_points) showing its score and status. Image and targets share the
    image's pixel coordinates, so they stay aligned at any width."""
    import base64
    import io

    buf = io.BytesIO()
    image.save(buf, format="PNG", optimize=False)
    uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    w, h = image.size
    x = alt.Scale(domain=[0, w], nice=False, zero=False)
    y = alt.Scale(domain=[h, 0], nice=False, zero=False)
    background = (
        alt.Chart(alt.Data(values=[{"x": 0, "x2": w, "y": 0, "y2": h, "url": uri}]))
        .mark_image(aspect=False, tooltip=None)  # Streamlit turns tooltips on for every mark
        .encode(
            x=alt.X("x:Q", scale=x, axis=None),
            x2="x2:Q",
            y=alt.Y("y:Q", scale=y, axis=None),
            y2="y2:Q",
            url="url:N",
        )
    )
    layers = [background]
    if points.height:
        layers.append(
            alt.Chart(alt.Data(values=points.to_dicts()))
            .mark_circle(size=70, opacity=0.01, color=TEXT)
            .encode(
                x=alt.X("x:Q", scale=x, axis=None),
                y=alt.Y("y:Q", scale=y, axis=None),
                tooltip=[
                    alt.Tooltip("drive:N", title="drive"),
                    alt.Tooltip("model:N", title="model"),
                    alt.Tooltip("where:N", title="where"),
                    alt.Tooltip("score:N", title="risk score"),
                    alt.Tooltip("level:N", title="risk level"),
                    alt.Tooltip("status:N", title="status"),
                    alt.Tooltip("today:N", title="today"),
                ],
            )
        )
    return (
        alt.layer(*layers)
        .properties(height=height, padding=0)
        .configure_view(strokeWidth=0)
        .configure(background="transparent")
    )


def highlight_events(events: pl.DataFrame, limit: int = 160) -> list[tuple[int, str]]:
    """Rings for the day's events worth seeing on the map (no watch notices)."""
    if events.is_empty():
        return []
    shown = (
        events.filter(pl.col("kind") != "warn")
        .with_columns(pl.col("kind").replace_strict(FEED_PRIORITY, default=99).alias("_p"))
        .sort("_p", descending=True)
    )  # most important drawn last, on top
    shown = shown.tail(limit)
    return [
        (int(i), EVENT_STYLE.get(k, ("", "", TEXT))[2])
        for i, k in shown.select("drive_idx", "kind").iter_rows()
    ]


def legend_html() -> str:
    chips = "".join(
        f'<span class="chip"><span class="dot" style="background:{c}"></span>'
        f"{html.escape(n)}</span>"
        for n, c in LEGEND
    )
    return f'<div class="legend">{chips}</div>'


# --- costs and KPIs ------------------------------------------------------------------------


def costs_of(events: pl.DataFrame, dates: list[dt.date], costs: dict[str, Any]) -> pl.DataFrame:
    return cost_timeline(
        events,
        dates,
        failure_cost=float(costs["failure_cost"]),
        p_save=float(costs["p_save"]),
        action_cost={k: float(v) for k, v in costs["action_cost"].items()},
    )


def money(value: float) -> str:
    sign = "-" if value < 0 else ""
    value = abs(value)
    if value >= 1e6:
        return f"{sign}${value / 1e6:.2f}M"
    if value >= 1e4:
        return f"{sign}${value / 1e3:.0f}k"
    return f"{sign}${value:,.0f}"


def savings_help(kpis: dict[str, Any], costs: dict[str, Any] | None) -> str:
    """Tooltip of the net-savings card: the rule, the unit values in use (the sidebar's), and
    today's figure worked through with them. Kept short: a tall tooltip is clipped."""
    if not costs:
        return (
            "Prevented failures × the share of a failure's cost they avoid, minus the cost of "
            "every action the agent took. Uses the assumptions in the sidebar."
        )

    def usd(x: float) -> str:  # exact, and escaped: Streamlit reads a pair of $ as maths
        return ("−" if x < 0 else "") + f"\\${abs(x):,.0f}"

    f, s = float(costs["failure_cost"]), float(costs["p_save"])
    unit = costs["action_cost"]
    names = {"warn": "watch", "cordon": "cordon", "migrate": "migrate", "drain": "drain"}
    counts = {t: int(kpis.get(f"actions_{t}", 0)) for t in names}
    spent = sum(counts[t] * float(unit[t]) for t in names)
    prevented = int(kpis["prevented"])
    earned = prevented * s * f
    per_action = " · ".join(f"{names[t]} {usd(float(unit[t]))}" for t in names)
    actions = " + ".join(f"{counts[t]:,} × {usd(float(unit[t]))}" for t in names)
    return (
        f"**Net savings = prevented failures × {usd(s * f)} − the cost of every action**\n\n"
        f"{usd(s * f)} is the {s:.0%} of a {usd(f)} unplanned failure avoided when the data was "
        "moved off first. False alarms and actions still awaiting their outcome are paid for; "
        "a missed failure costs the same either way, so it drops out.\n\n"
        f"**Per action:** {per_action}\n\n"
        f"**So far:** {prevented:,} × {usd(s * f)} = {usd(earned)}, minus actions "
        f"({actions}) {usd(spent)} = **{usd(earned - spent)}**\n\n"
        "Unit costs are illustrative: change them in the sidebar."
    )


def kpi_values(
    kpis: dict[str, Any],
    prev: dict[str, Any] | None,
    savings: float,
    prev_savings: float,
    costs: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """The hero row, as (label, value, delta, help) dicts."""

    def d(key: str) -> int:
        return int(kpis[key] - (prev[key] if prev else 0))

    unplanned = unplanned_failures(kpis)
    prev_unplanned = unplanned_failures(prev) if prev else 0
    caught = kpis["prevented"] / kpis["failures"] if kpis["failures"] else None
    lead = kpis.get("avg_lead_days")
    return [
        {
            "label": "Failures prevented",
            "value": f"{kpis['prevented']:,}",
            "delta": f"+{d('prevented')} today" if d("prevented") else None,
            "help": "Drives that failed after the agent had already cordoned, migrated or drained "
            "them: the data was safe and the swap was planned.",
        },
        {
            "label": "Unplanned failures",
            "value": f"{unplanned:,}",
            "delta": f"+{unplanned - prev_unplanned} today" if unplanned - prev_unplanned else None,
            "delta_color": "inverse",
            "help": "Failures the agent did not get ahead of: no warning at all, or a warning that "
            "never reached an action.",
        },
        {
            "label": "Net savings vs. reactive",
            "value": money(savings),
            "delta": money(savings - prev_savings) + " today" if prev is not None else None,
            "help": savings_help(kpis, costs),
        },
        {
            "label": "Failures caught early",
            "value": "—" if caught is None else f"{caught:.0%}",
            "delta": None,
            "help": "Share of all failures so far that the agent prevented.",
        },
        {
            "label": "Average warning",
            "value": "—" if lead is None else f"{lead:.1f} days",
            "delta": None,
            "help": "Days between the agent's action and the failure, over prevented failures.",
        },
        {
            "label": "Human approvals",
            "value": f"{kpis['reviews_approved']:,}",
            "delta": f"{kpis['reviews_pending']} waiting" if kpis["reviews_pending"] else None,
            "delta_color": "off",
            "help": "Actions a guardrail stopped and sent to an operator (here: the one-drain-at-a-"
            "time limit, quorum, low confidence).",
        },
    ]


# --- feed --------------------------------------------------------------------------------


def _where(row: dict[str, Any]) -> str:
    parts = []
    if row.get("datacenter") and row["datacenter"] != "unplaced":
        parts.append(f"{row['datacenter']}")
        if row.get("vault"):
            parts.append(f"vault {row['vault']}")
        if row.get("pod") is not None:
            parts.append(f"pod {int(row['pod']):02d}")
    return " · ".join(parts)


def _model(row: dict[str, Any]) -> str:
    model = row.get("drive_model") or "drive"
    cap = row.get("capacity_gb")
    return f"{model} {cap / 1000:.0f} TB" if cap else model


def feed_items(events: pl.DataFrame, limit: int = 40) -> tuple[list[dict[str, str]], int]:
    """Cards for the decision feed, most important first, and the number of watch
    notices folded into one line."""
    if events.is_empty():
        return [], 0
    warns = int((events["kind"] == "warn").sum())
    rows = (
        events.filter(pl.col("kind") != "warn")
        .with_columns(pl.col("kind").replace_strict(FEED_PRIORITY, default=99).alias("_p"))
        .sort(["_p", "p_fail"], descending=[False, True], nulls_last=True)
        .head(limit)
        .iter_rows(named=True)
    )
    items = []
    for row in rows:
        icon, headline, color = EVENT_STYLE.get(row["kind"], ("•", row["kind"], TEXT))
        bits = [_model(row), _where(row)]
        if row.get("p_fail") is not None:
            bits.append(f"risk {row['p_fail']:.3f}")
        if row.get("lead_days") is not None and row["kind"] == "prevented":
            bits.append(f"{row['lead_days']} days of warning")
        items.append(
            {
                "icon": icon,
                "headline": headline,
                "color": color,
                "drive": row["drive_id"],
                "date": f"{row['date']:%b %d}",
                "meta": " · ".join(b for b in bits if b),
                "detail": row.get("detail") or "",
            }
        )
    return items, warns


def feed_html(items: list[dict[str, str]], warns: int) -> str:
    cards = []
    if warns:
        cards.append(
            f'<div class="card" style="border-left-color:{WATCH}"><div class="hd">'
            f"<span>👁️ <b>{warns:,} drives put on watch</b></span></div>"
            '<div class="meta">Risk is up but below the action line: watched, not touched.'
            "</div></div>"
        )
    for it in items:
        cards.append(
            f'<div class="card" style="border-left-color:{it["color"]}">'
            f'<div class="hd"><span>{it["icon"]} <b>{html.escape(it["headline"])}</b> '
            f"<code>{html.escape(it['drive'])}</code></span>"
            f'<span class="when">{it["date"]}</span></div>'
            f'<div class="meta">{html.escape(it["meta"])}</div>'
            f'<div class="detail">{html.escape(it["detail"])}</div></div>'
        )
    if not cards:
        cards.append('<div class="meta">Nothing happened today.</div>')
    return '<div class="feed">' + "".join(cards) + "</div>"


def toast_lines(events: pl.DataFrame) -> list[tuple[str, str]]:
    """(icon, message) headline toasts for a day."""
    if events.is_empty():
        return []
    counts = dict(events.group_by("kind").len().iter_rows())
    out = []
    if counts.get("prevented"):
        n = counts["prevented"]
        out.append(("🛡️", f"{n} failure{'s' if n > 1 else ''} prevented: data was already safe"))
    unplanned = unplanned_failures(counts)
    if unplanned:
        out.append(("⚠️", f"{unplanned} unplanned failure{'s' if unplanned > 1 else ''}"))
    if counts.get("review_requested"):
        out.append(("✋", f"{counts['review_requested']} action(s) sent for human approval"))
    return out


# --- charts --------------------------------------------------------------------------------


def _x(dates: list[dt.date]) -> alt.X:
    return alt.X(
        "date:T",
        title=None,
        scale=alt.Scale(domain=[dates[0].isoformat(), dates[-1].isoformat()]),
        axis=alt.Axis(
            format="%b %d", grid=False, labelColor=TEXT_2, tickColor=GRID, domainColor=GRID
        ),
    )


def cost_chart(
    timeline: pl.DataFrame,
    dates: list[dt.date],
    upto: dt.date,
    height: int = 260,
    legend: bool = True,
) -> alt.LayerChart:
    """Cumulative cost with and without the agent; the gap between them is the savings."""
    t = (
        timeline.filter(pl.col("date") <= upto)
        .with_columns(pl.col("date").cast(pl.String))
        .to_pandas()
    )
    long = (
        timeline.filter(pl.col("date") <= upto)
        .select(
            "date",
            pl.col("reactive").alias("Replace on failure"),
            pl.col("agent").alias("With the agent"),
        )
        .unpivot(index="date", variable_name="series", value_name="cost")
        .with_columns(pl.col("date").cast(pl.String))
        .to_pandas()
    )
    color = alt.Color(
        "series:N",
        scale=alt.Scale(
            domain=["Replace on failure", "With the agent"], range=[REACTIVE, PROTECTED]
        ),
        legend=alt.Legend(orient="top", title=None, labelColor=TEXT, symbolType="stroke")
        if legend
        else None,
    )
    y = alt.Y(
        "cost:Q",
        title=None,
        axis=alt.Axis(
            format="$,.2s",
            labelColor=TEXT_2,
            gridColor=GRID,
            gridOpacity=0.5,
            domain=False,
            ticks=False,
            tickCount=5,
        ),
    )
    band = (
        alt.Chart(t)
        .mark_area(opacity=0.18, color=GOOD)
        .encode(
            x=_x(dates),
            y=alt.Y("agent:Q"),
            y2=alt.Y2("reactive:Q"),
            tooltip=[
                alt.Tooltip("date:T", format="%b %d"),
                alt.Tooltip("savings:Q", title="Savings so far", format="$,.0f"),
            ],
        )
    )
    lines = (
        alt.Chart(long)
        .mark_line(strokeWidth=2.5)
        .encode(
            x=_x(dates),
            y=y,
            color=color,
            tooltip=[
                alt.Tooltip("date:T", format="%b %d"),
                "series:N",
                alt.Tooltip("cost:Q", format="$,.0f"),
            ],
        )
    )
    end = (
        alt.Chart(long)
        .transform_filter(alt.datum.date == upto.isoformat())
        .mark_point(size=80, filled=True, stroke=SURFACE, strokeWidth=2)
        .encode(x=_x(dates), y="cost:Q", color=color)
    )
    return (
        (band + lines + end)
        .properties(height=height)
        .configure_view(strokeWidth=0)
        .configure(background="transparent")
    )


OUTCOME_ORDER = ["Prevented", "Failed after a warning", "Failed after a false alarm", "Unplanned"]


def outcomes_chart(
    events: pl.DataFrame,
    dates: list[dt.date],
    upto: dt.date,
    height: int = 260,
    legend: bool = True,
) -> alt.Chart:
    """Failures per day, stacked by what the agent had done before each one."""
    names = {
        "prevented": "Prevented",
        "warned_failure": "Failed after a warning",
        "late_failure": "Failed after a false alarm",
        "surprise": "Unplanned",
    }
    daily = (
        events.filter(
            pl.col("kind").is_in(list(names)) & (pl.col("date") <= upto) & ~pl.col("after_window")
        )
        .with_columns(pl.col("kind").replace_strict(names).alias("outcome"))
        .group_by("date", "outcome")
        .len()
        .with_columns(
            pl.col("date").cast(pl.String),
            pl.col("outcome")
            .replace_strict({n: i for i, n in enumerate(OUTCOME_ORDER)}, return_dtype=pl.Int8)
            .alias("order"),
        )
        .to_pandas()
    )
    return (
        alt.Chart(daily)
        .mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2, stroke=SURFACE, strokeWidth=1)
        .encode(
            x=_x(dates),
            y=alt.Y(
                "len:Q",
                stack="zero",
                title=None,
                axis=alt.Axis(
                    labelColor=TEXT_2,
                    gridColor=GRID,
                    gridOpacity=0.5,
                    domain=False,
                    ticks=False,
                    tickCount=4,
                ),
            ),
            color=alt.Color(
                "outcome:N",
                scale=alt.Scale(domain=OUTCOME_ORDER, range=[GOOD, SERIOUS, LATE, CRITICAL]),
                legend=alt.Legend(orient="top", title=None, labelColor=TEXT) if legend else None,
            ),
            order=alt.Order("order:Q"),
            tooltip=[
                alt.Tooltip("date:T", format="%b %d"),
                "outcome:N",
                alt.Tooltip("len:Q", title="drives"),
            ],
        )
        .properties(height=height)
        .configure_view(strokeWidth=0)
        .configure(background="transparent")
    )


#: The failure mix, outer ring, clockwise from 12 o'clock: (kind, label, colour). The inner
#: ring splits the same failures into "no warning" (the surprises) and "flagged" (the rest).
FAILURE_MIX = (
    ("surprise", "No warning", CRITICAL),
    ("prevented", "Prevented", GOOD),
    ("late_failure", "After a false alarm", LATE),
    ("warned_failure", "Watched only", SERIOUS),
)


def failure_mix(events: pl.DataFrame, upto: dt.date) -> dict[str, int]:
    """Real failures in the window up to `upto`, by what the agent had done before each."""
    landed = events.filter(
        pl.col("kind").is_in([k for k, _, _ in FAILURE_MIX])
        & (pl.col("date") <= upto)
        & ~pl.col("after_window")
    )
    counts = dict(landed.group_by("kind").len().iter_rows()) if landed.height else {}
    return {k: int(counts.get(k, 0)) for k, _, _ in FAILURE_MIX}


def failure_mix_chart(mix: dict[str, int], height: int = 150) -> alt.LayerChart:
    """A nested donut: inner ring no warning / flagged, outer ring what happened to the
    flagged ones; the total in the middle."""
    total = sum(mix.values())
    outer = [
        {"label": label, "n": mix[k], "order": i, "color": color}
        for i, (k, label, color) in enumerate(FAILURE_MIX)
    ]
    inner = [
        {"label": "No warning", "n": mix["surprise"], "order": 0, "color": CRITICAL},
        {
            "label": "Flagged before failing",
            "n": total - mix["surprise"],
            "order": 1,
            "color": PROTECTED,
        },
    ]
    r = height / 2

    def ring(rows: list[dict[str, Any]], r0: float, r1: float) -> alt.Chart:
        return (
            alt.Chart(pl.DataFrame(rows).to_pandas())
            .mark_arc(innerRadius=r0, outerRadius=r1, stroke=SURFACE, strokeWidth=1.5)
            .encode(
                theta=alt.Theta("n:Q", stack=True),
                order=alt.Order("order:Q"),
                color=alt.Color("color:N", scale=None),
                tooltip=[
                    alt.Tooltip("label:N", title="failures"),
                    alt.Tooltip("n:Q", title="drives"),
                ],
            )
        )

    centre = (
        alt.Chart(pl.DataFrame({"t": [f"{total:,}"]}).to_pandas())
        .mark_text(fontSize=15, fontWeight="bold", color=TEXT)
        .encode(text="t:N")
    )
    return (
        alt.layer(ring(inner, r * 0.42, r * 0.66), ring(outer, r * 0.69, r * 0.98), centre)
        .properties(height=height, width=height)
        .configure_view(strokeWidth=0)
        .configure(background="transparent")
    )


def failure_mix_html(mix: dict[str, int]) -> str:
    """The donut's legend with the counts: no warning, then the flagged ones and their split."""
    total = sum(mix.values()) or 1
    flagged = total - mix["surprise"] if sum(mix.values()) else 0

    def line(color: str, label: str, n: int, indent: bool = False) -> str:
        pad = "padding-left:0.9rem;" if indent else ""
        return (
            f'<div class="mixrow" style="{pad}"><span class="dot" style="background:{color}">'
            f"</span>{html.escape(label)} <b>{n:,}</b> "
            f'<span class="sub">{100 * n / total:.0f}%</span></div>'
        )

    return (
        '<div class="mix">'
        + line(CRITICAL, "No warning", mix["surprise"])
        + line(PROTECTED, "Flagged", flagged)
        + line(GOOD, "Prevented", mix["prevented"], True)
        + line(LATE, "After a false alarm", mix["late_failure"], True)
        + line(SERIOUS, "Watched only", mix["warned_failure"], True)
        + "</div>"
    )


def spotlight_chart(
    series: pl.DataFrame,
    thresholds: dict[str, float],
    marks: list[dict[str, Any]],
    dates: list[dt.date],
) -> alt.LayerChart:
    """One drive's daily risk score with the tier lines and its events marked."""
    s = series.with_columns(pl.col("date").cast(pl.String)).to_pandas()
    lowest = series["p_fail"].min() if series.height else None
    lo = min(0.8, float(lowest)) if isinstance(lowest, int | float) else 0.8
    y = alt.Y(
        "p_fail:Q",
        title="risk score",
        scale=alt.Scale(domain=[lo, 1.0]),
        axis=alt.Axis(labelColor=TEXT_2, gridColor=GRID, gridOpacity=0.4, titleColor=TEXT_2),
    )
    line = (
        alt.Chart(s)
        .mark_line(
            strokeWidth=2.5, color=PROTECTED, point=alt.OverlayMarkDef(size=30, color=PROTECTED)
        )
        .encode(
            x=_x(dates),
            y=y,
            tooltip=[alt.Tooltip("date:T", format="%b %d"), alt.Tooltip("p_fail:Q", format=".4f")],
        )
    )
    tiers = (
        pl.DataFrame({"tier": list(thresholds), "p": list(thresholds.values())})
        .filter(pl.col("p") >= lo)
        .to_pandas()
    )
    rules = alt.Chart(tiers).mark_rule(strokeDash=[4, 4], color=TEXT_2, opacity=0.6).encode(y="p:Q")
    rule_text = (
        alt.Chart(tiers)
        .mark_text(align="left", dx=4, dy=-6, color=TEXT_2, fontSize=11)
        .encode(x=alt.value(0), y="p:Q", text="tier:N")
    )
    layers = [rules, rule_text, line]
    if marks:
        m = pl.DataFrame(marks).with_columns(pl.col("date").cast(pl.String)).to_pandas()
        layers.append(
            alt.Chart(m)
            .mark_rule(strokeWidth=2)
            .encode(
                x=_x(dates),
                color=alt.Color(
                    "label:N",
                    scale=alt.Scale(
                        domain=[x["label"] for x in marks], range=[x["color"] for x in marks]
                    ),
                    legend=alt.Legend(orient="top", title=None, labelColor=TEXT),
                ),
                tooltip=[alt.Tooltip("date:T", format="%b %d"), "label:N"],
            )
        )
    return (
        alt.layer(*layers)
        .properties(height=280)
        .configure_view(strokeWidth=0)
        .configure(background="transparent")
    )


# --- page chrome ---------------------------------------------------------------------------

CSS = f"""
<style>
  #MainMenu, footer, [data-testid="stToolbar"] {{ visibility: hidden; }}
  /* compact: the whole replay fits one screen (top padding clears the page navigation) */
  .block-container {{ padding-top: 3.1rem; padding-bottom: 1rem; max-width: 1880px; }}
  [data-testid="stVerticalBlock"] {{ gap: .45rem; }}
  [data-testid="stHorizontalBlock"] {{ gap: .8rem; }}
  .hero-title {{ font-size: 1.3rem; font-weight: 700; color: {TEXT}; margin: 0;
                 line-height: 1.15; white-space: nowrap; overflow: hidden;
                 text-overflow: ellipsis; }}
  .hero-sub {{ color: {TEXT_2}; margin: .1rem 0 0 0; font-size: .8rem; line-height: 1.25; }}
  .clock {{ text-align: right; }}
  .clock .d {{ font-size: 1.75rem; font-weight: 700; color: {TEXT};
              font-variant-numeric: tabular-nums;
              line-height: 1; letter-spacing: -0.5px; white-space: nowrap; }}
  .clock .s {{ color: {TEXT_2}; font-size: .78rem; margin-top: .2rem; }}
  [data-testid="stMetric"] {{ background: {PANEL}; border: 1px solid {GRID};
                              border-radius: 10px; padding: 8px 12px 6px 12px;
                              min-height: 80px; box-sizing: border-box; }}
  [data-testid="stMetricValue"] {{ font-size: 1.45rem; font-variant-numeric: tabular-nums; }}
  [data-testid="stMetricLabel"] p {{ color: {TEXT_2}; font-size: .8rem; }}
  [data-testid="stMetricDelta"] {{ font-size: .78rem; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 3px 10px; margin: 2px 0 0 0; }}
  .chip {{ display: inline-flex; align-items: center; gap: 4px; color: {TEXT_2};
           font-size: .74rem; white-space: nowrap; }}
  .dot {{ width: 10px; height: 10px; border-radius: 3px; display: inline-block; }}
  .mix {{ font-size: .78rem; color: {TEXT}; line-height: 1.55; }}
  .mix .dot {{ margin-right: 5px; vertical-align: -1px; }}
  .mix .sub {{ color: {TEXT_2}; font-size: .72rem; }}
  .feed {{ display: flex; flex-direction: column; gap: 6px; }}
  .card {{ background: {PANEL}; border: 1px solid {GRID}; border-left: 4px solid {GRID};
           border-radius: 9px; padding: 6px 10px; }}
  .card .hd {{ display: flex; justify-content: space-between; gap: 8px; color: {TEXT};
               font-size: .84rem; }}
  .card .when {{ color: {TEXT_2}; font-size: .74rem; white-space: nowrap; }}
  .card code {{ font-size: .74rem; color: {TEXT_2}; background: transparent; }}
  .card .meta {{ color: {TEXT_2}; font-size: .76rem; margin-top: 1px; }}
  .card .detail {{ color: {TEXT}; font-size: .76rem; margin-top: 1px; opacity: .85; }}
  .tour {{ background: linear-gradient(90deg, rgba(51,140,237,.18), rgba(51,140,237,.04));
           border: 1px solid rgba(51,140,237,.45); border-radius: 10px; padding: 7px 14px; }}
  .tour .t {{ font-weight: 700; color: {TEXT}; font-size: .95rem; }}
  .tour .x {{ color: {TEXT}; opacity: .9; margin-top: 2px; font-size: .86rem;
              line-height: 1.3; }}
  .story-slot {{ height: 62px; overflow: hidden; }}
  .story-slot .tour {{ height: 100%; box-sizing: border-box; }}
  .story-slot .tour.next {{ background: transparent; border-style: dashed;
                            border-color: {GRID}; }}
  .story-slot .tour.next .t {{ color: {TEXT_2}; font-weight: 600; font-size: .9rem; }}
  .story-slot .tour.next .x {{ color: {TEXT_2}; }}
  /* the model card */
  .mcard {{ background: {PANEL}; border: 1px solid {GRID}; border-radius: 10px;
            padding: 8px 12px; }}
  .mcard .mt {{ color: {TEXT}; font-weight: 700; font-size: .92rem; display: flex;
                justify-content: space-between; gap: 8px; }}
  .mcard .mid {{ color: {TEXT_2}; font-weight: 400; font-size: .72rem; font-family: monospace; }}
  .mcard .mgrid {{ display: grid; grid-template-columns: auto 1fr; gap: 3px 10px;
                   margin-top: 5px; }}
  .mcard .mk {{ color: {TEXT_2}; font-size: .76rem; white-space: nowrap; }}
  .mcard .mv {{ color: {TEXT}; font-size: .78rem; line-height: 1.3; }}
  .mcard .mchips {{ display: flex; flex-wrap: wrap; gap: 4px 10px; margin-top: 6px;
                    padding-top: 5px; border-top: 1px solid {GRID}; }}
  .mchip {{ display: inline-flex; align-items: center; gap: 5px; color: {TEXT_2};
            font-size: .74rem; font-variant-numeric: tabular-nums; }}
  /* the fleet map: one fixed height for the playback image and the hover chart */
  .st-key-fleetmap [data-testid="stImage"] img {{ height: {MAP_HEIGHT}px !important;
                                                  width: 100% !important; object-fit: fill; }}
  .fbars {{ display: flex; flex-direction: column; gap: 3px; }}
  .frow {{ display: grid; grid-template-columns: minmax(0, 55%) 1fr 30px; gap: 6px;
           align-items: center; }}
  .frow .fl {{ color: {TEXT}; font-size: .75rem; white-space: nowrap; overflow: hidden;
               text-overflow: ellipsis; text-align: right; }}
  .frow .fb {{ background: {GRID}; border-radius: 3px; height: 9px; overflow: hidden; }}
  .frow .fb span {{ display: block; height: 100%; background: {FEATURE_BAR};
                    border-radius: 3px; }}
  .frow .fp {{ color: {TEXT_2}; font-size: .72rem; font-variant-numeric: tabular-nums; }}
  .section .chip {{ margin-left: 8px; }}
  /* smooth playback: no grey-out of the page while Streamlit reruns, no running badge */
  .stale-element, [data-stale="true"] {{ opacity: 1 !important; transition: none !important; }}
  [data-testid="stStatusWidget"] {{ visibility: hidden; }}
  .note {{ color: {TEXT_2}; font-size: .72rem; border-top: 1px solid {GRID}; margin-top: .4rem;
           padding-top: .35rem; line-height: 1.35; }}
  .section {{ color: {TEXT}; font-weight: 600; font-size: .9rem; line-height: 1.45;
              margin: 0 0 .3rem 0; padding-top: .1rem; white-space: nowrap; overflow: hidden;
              text-overflow: ellipsis; }}
  .section .sub {{ color: {TEXT_2}; font-weight: 400; font-size: .76rem; }}
</style>
"""


def footer_html(start: dt.date, end: dt.date) -> str:
    return (
        f'<div class="note">Replay of real Backblaze drive telemetry, {start:%b %d} – '
        f"{end:%b %d %Y}, scored day by day by the frozen model (trained on data before the "
        "window). Failures land on their real dates. The agent's actions are simulated; "
        "datacenter, vault and pod are Backblaze's own layout; costs are illustrative assumptions "
        "you can change in the sidebar. Actions whose 30-day outcome falls after the data ends "
        "are shown as pending, not as hits or false alarms. This quarter has been analysed "
        "before, so treat the figures as a demonstration, not new evidence.</div>"
    )


def tour_html(title: str, text: str) -> str:
    return (
        f'<div class="tour"><div class="t">{html.escape(title)}</div>'
        f'<div class="x">{html.escape(text)}</div></div>'
    )


def story_slot_html(
    tour: list[dict[str, Any]],
    day: dt.date,
    linger_days: int = 4,
    selected: dict[str, Any] | None = None,
) -> str:
    """The story caption for `day`: the moment the presenter stepped to (`selected`), else
    the latest moment, which stays up for `linger_days` after its date; between moments the
    slot names the next one, so it always holds the same space."""
    iso = day.isoformat()
    if selected is not None and selected.get("text"):
        return f'<div class="story-slot">{tour_html(selected["title"], selected["text"])}</div>'
    dated = [m for m in tour if m.get("text")]
    current = [
        m
        for m in dated
        if m["date"] <= iso and (day - dt.date.fromisoformat(m["date"])).days < linger_days
    ]
    if current:
        m = current[-1]
        return f'<div class="story-slot">{tour_html(m["title"], m["text"])}</div>'
    upcoming = [m for m in tour if m["date"] > iso]
    if upcoming:
        m = upcoming[0]
        when = dt.date.fromisoformat(m["date"])
        title, text = f"Next: {m['title']}", f"{when:%b %d} · press Next step to play on to it"
    else:
        title, text = "The quarter in review", "Every outcome of the replay is in."
    return (
        f'<div class="story-slot"><div class="tour next"><div class="t">{html.escape(title)}'
        f'</div><div class="x">{html.escape(text)}</div></div></div>'
    )


# --- the model panel ----------------------------------------------------------------------

# Risk levels on the model's score (src/simulator/replay.py risk_bucket): a sequential ramp in
# the watch hue, dim to bright as the level rises, so the panel reads as one magnitude.
RISK_LEVELS = {1: "Watch", 2: "Cordon", 3: "Migrate", 4: "Drain"}
RISK_RAMP = {1: "#6b5320", 2: "#a87a17", 3: "#de9a1f", 4: "#ffc94d"}

_SMART_BASE = {
    "active_defect": "Active defects",
    "current_pending_sector_count": "Pending sectors",
    "reallocated_sector_count": "Reallocated sectors",
    "reported_uncorrectable_errors": "Reported uncorrectable",
    "offline_uncorrectable": "Offline uncorrectable",
    "power_on_hours": "Power-on hours",
    "capacity_bytes": "Capacity",
    "temperature_celsius": "Temperature",
    "feature_confidence": "Data confidence",
    "drive_age_days": "Drive age",
    "seek_error_rate": "Seek error rate",
    "raw_read_error_rate": "Read error rate",
    "spin_retry_count": "Spin retries",
    "command_timeout": "Command timeouts",
    "udma_crc_error_count": "Cable (CRC) errors",
    "load_cycle_count": "Load cycles",
    "power_cycle_count": "Power cycles",
}
_SUFFIXES = (
    ("_days_since_last_increase", "days since it last rose"),
    ("_positive_count", "days above zero"),
    ("_mean", "average"),
    ("_max", "maximum"),
    ("_min", "minimum"),
    ("_std", "variability"),
    ("_slope", "trend"),
    ("_delta", "change"),
    ("_total", ""),
)


def humanize_feature(name: str) -> str:
    """'reallocated_sector_count_30d_max' -> 'Reallocated sectors · 30-day maximum'."""
    import re

    base = next((b for b in sorted(_SMART_BASE, key=len, reverse=True) if name.startswith(b)), None)
    if base is None:
        return name.replace("_", " ").capitalize()
    rest = name[len(base) :]
    parts = []
    accel = re.match(r"_acceleration_(\d+)d_vs_(\d+)d", rest)
    if accel:
        parts.append(f"acceleration, {accel[1]} vs {accel[2]} days")
        rest = rest[accel.end() :]
    velocity = re.match(r"_(velocity|acceleration)_(\d+)d", rest)
    if velocity:
        parts.append(
            f"{'rate of rise' if velocity[1] == 'velocity' else 'acceleration'}, {velocity[2]} days"
        )
        rest = rest[velocity.end() :]
    window = re.match(r"_(\d+)d", rest)
    if window:
        rest = rest[window.end() :]
    for suffix, words in _SUFFIXES:
        if rest == suffix:
            if suffix == "_positive_count" and window:
                parts.append(f"days above zero in {window[1]}")
            elif words:
                parts.append(f"{window[1]}-day {words}" if window else words)
            rest = ""
            break
    if rest:
        parts.append(rest.strip("_").replace("_", " "))
    return " · ".join([_SMART_BASE[base], *parts]) if parts else _SMART_BASE[base]


def model_card_html(model: dict[str, Any]) -> str:
    """The model in a few lines: what it predicts, what it learned from, how it decides."""
    w = model["windows"]
    d = {k: dt.date.fromisoformat(v) for k, v in w.items()}
    members = " + ".join(
        f"{'LightGBM' if m['kind'] == 'lightgbm' else 'Cox survival'} "
        f"({m['trees']} trees, {m['weight']:.0%})"
        for m in model["stage2"]
    )
    tiers = model["tiers"]
    chips = "".join(
        f'<span class="mchip"><span class="dot" style="background:{RISK_RAMP[k]}"></span>'
        f"{RISK_LEVELS[k]} ≥ {tiers[name]:.3f}</span>"
        for k, name in zip(RISK_LEVELS, ("warn", "cordon", "migrate", "drain"), strict=True)
        if name in tiers
    )
    rows = [
        ("Predicts", f"will a drive fail within {model['horizon_days']} days?"),
        (
            "Learned from",
            f"{d['train_start']:%b %d} – {d['train_end']:%b %d %Y}; tuned on "
            f"{d['validation_start']:%b %d} – {d['validation_end']:%b %d}. Frozen before July: "
            "it never saw the quarter it is replaying.",
        ),
        (
            "Stage 1",
            f"{model['stage1']['kind']}, {model['stage1']['trees']} trees: screens every drive "
            f"on {model['features']} SMART-derived features",
        ),
        ("Stage 2", f"re-ranks the risky few: {members}"),
    ]
    body = "".join(
        f'<div class="mk">{html.escape(k)}</div><div class="mv">{html.escape(v)}</div>'
        for k, v in rows
    )
    return (
        f'<div class="mcard"><div class="mt">{html.escape(model["name"])}'
        f'<span class="mid">{html.escape(model["folder"])}</span></div>'
        f'<div class="mgrid">{body}</div><div class="mchips">{chips}</div></div>'
    )


def features_html(model: dict[str, Any], n: int = 6) -> str:
    """Stage 1's most used features, by share of its total gain, as compact bars."""
    top = model["top_features"][:n]
    peak = max((f["share"] for f in top), default=1.0) or 1.0
    rows = "".join(
        f'<div class="frow" title="{html.escape(f["name"])}: {f["share"]:.1%} of Stage 1\'s gain">'
        f'<span class="fl">{html.escape(humanize_feature(f["name"]))}</span>'
        f'<span class="fb"><span style="width:{100 * f["share"] / peak:.1f}%"></span></span>'
        f'<span class="fp">{f["share"]:.0%}</span></div>'
        for f in top
    )
    return f'<div class="fbars">{rows}</div>'


def chips_html(items: list[tuple[str, str]]) -> str:
    """An inline legend: (name, colour) chips, for a section title."""
    return "".join(
        f'<span class="chip"><span class="dot" style="background:{color}"></span>'
        f"{html.escape(name)}</span>"
        for name, color in items
    )


def risk_counts(risk: pl.DataFrame) -> pl.DataFrame:
    """Drives at each risk level, per day: (date, bucket, n)."""
    return risk.group_by("date", "bucket").len("n").sort("date", "bucket")


def risk_trend_chart(
    counts: pl.DataFrame,
    dates: list[dt.date],
    upto: dt.date,
    height: int = 165,
    legend: bool = True,
) -> alt.Chart:
    """How many drives the model puts at each risk level, day by day, up to today."""
    df = (
        counts.filter(pl.col("date") <= upto)
        .with_columns(
            pl.col("date").cast(pl.String),
            pl.col("bucket").replace_strict(RISK_LEVELS, return_dtype=pl.String).alias("level"),
        )
        .to_pandas()
    )
    levels = list(RISK_LEVELS.values())
    color = alt.Color(
        "level:N",
        scale=alt.Scale(domain=levels, range=[RISK_RAMP[k] for k in RISK_LEVELS]),
        sort=levels,
        legend=alt.Legend(orient="top", title=None, labelColor=TEXT, symbolType="square")
        if legend
        else None,
    )
    area = (
        alt.Chart(df)
        .mark_area(opacity=0.9, stroke=SURFACE, strokeWidth=0.5)
        .encode(
            x=_x(dates),
            y=alt.Y(
                "n:Q",
                stack="zero",
                title=None,
                axis=alt.Axis(
                    labelColor=TEXT_2,
                    gridColor=GRID,
                    gridOpacity=0.5,
                    domain=False,
                    ticks=False,
                    tickCount=4,
                    format=",.0f",
                ),
            ),
            color=color,
            order=alt.Order("bucket:Q", sort="ascending"),
            tooltip=[
                alt.Tooltip("date:T", format="%b %d"),
                alt.Tooltip("level:N", title="risk level"),
                alt.Tooltip("n:Q", title="drives", format=","),
            ],
        )
    )
    return (
        area.properties(height=height)
        .configure_view(strokeWidth=0)
        .configure(background="transparent")
    )


# --- model performance, day by day ---------------------------------------------------------

TIER_LABELS = {"warn": "Watch", "cordon": "Cordon", "migrate": "Migrate", "drain": "Drain"}
PRECISION = PROTECTED
RECALL = "#00a888"  # categorical slot 3 (aqua), dark step


def pit_daily(pit: dict[str, Any]) -> pl.DataFrame:
    """One row per (snapshot date, tier) from a point-in-time report (`make demo-q3-scores`
    writes it next to the bundle): how the model's ranking did on that day's drives, judged
    on whether they failed within the label horizon."""
    rows = []
    for d in pit.get("per_date", []):
        for tier in TIER_LABELS:
            m = d.get(tier)
            if not m:
                continue
            rows.append(
                {
                    "date": dt.date.fromisoformat(d["date"]),
                    "tier": tier,
                    "alive": d["alive"],
                    "failing": d["failing"],
                    "flagged": int(m["flagged"]),
                    "caught": int(m["caught"]),
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "lift": m["lift"],
                }
            )
    return (
        pl.DataFrame(rows)
        if rows
        else pl.DataFrame(
            schema={
                "date": pl.Date,
                "tier": pl.String,
                "alive": pl.Int64,
                "failing": pl.Int64,
                "flagged": pl.Int64,
                "caught": pl.Int64,
                "precision": pl.Float64,
                "recall": pl.Float64,
                "lift": pl.Float64,
            }
        )
    )


def model_perf_chart(
    daily: pl.DataFrame, tier: str, dates: list[dt.date], upto: dt.date
) -> alt.LayerChart:
    """The model's precision and recall at one tier, each day so far (both shares, one axis)."""
    names = {"precision": "Precision", "recall": "Recall"}
    long = (
        daily.filter((pl.col("tier") == tier) & (pl.col("date") <= upto))
        .select("date", "precision", "recall", "flagged", "caught", "failing")
        .unpivot(
            index=["date", "flagged", "caught", "failing"],
            on=["precision", "recall"],
            variable_name="metric",
            value_name="value",
        )
        .with_columns(pl.col("metric").replace_strict(names), pl.col("date").cast(pl.String))
        .to_pandas()
    )
    color = alt.Color(
        "metric:N",
        scale=alt.Scale(domain=list(names.values()), range=[PRECISION, RECALL]),
        legend=alt.Legend(orient="top", title=None, labelColor=TEXT, symbolType="stroke"),
    )
    base = alt.Chart(long).encode(
        x=_x(dates),
        y=alt.Y(
            "value:Q",
            title=None,
            scale=alt.Scale(domain=[0, 1]),
            axis=alt.Axis(
                format="%",
                labelColor=TEXT_2,
                gridColor=GRID,
                gridOpacity=0.5,
                domain=False,
                ticks=False,
                tickCount=5,
            ),
        ),
        color=color,
        tooltip=[
            alt.Tooltip("date:T", format="%b %d"),
            "metric:N",
            alt.Tooltip("value:Q", format=".1%"),
            alt.Tooltip("flagged:Q", title="drives flagged"),
            alt.Tooltip("caught:Q", title="of them failed"),
            alt.Tooltip("failing:Q", title="drives failing (30 days)"),
        ],
    )
    lines = base.mark_line(strokeWidth=2.5, point=alt.OverlayMarkDef(size=36, filled=True))
    labels = (
        base.transform_filter(alt.datum.date == upto.isoformat())
        .mark_text(align="left", dx=8, fontSize=12, fontWeight="bold")
        .encode(text=alt.Text("value:Q", format=".0%"))
    )
    return (
        (lines + labels)
        .properties(height=240)
        .configure_view(strokeWidth=0)
        .configure(background="transparent")
    )


def agent_hit_rate(
    events: pl.DataFrame, kpis: dict[str, Any], day: dt.date, horizon_days: int = 30
) -> tuple[float | None, int, float | None, int]:
    """The agent's precision on a fair cohort, its recall, and the actions still open.

    Precision is measured only on actions taken at least `horizon_days` before `day`, whose
    outcome is fully known: the share on drives that failed within the horizon. Counting
    prevented failures as they happen but false alarms only after the horizon would
    overstate it mid-replay. Returns (precision, cohort size, recall, actions awaiting
    their outcome)."""
    acts = events.filter(pl.col("kind").is_in(["cordon", "migrate", "drain"]))
    cohort = acts.filter(pl.col("date") <= day - dt.timedelta(days=horizon_days))
    prevented = events.filter(pl.col("kind") == "prevented").select("drive_id").unique()
    hits = cohort.join(prevented, on="drive_id", how="semi").height
    precision = hits / cohort.height if cohort.height else None
    recall = kpis["prevented"] / kpis["failures"] if kpis["failures"] else None
    # After the last day, the actions still open are resolved as `outcome_pending`.
    open_actions = int(kpis.get("in_service_acted", 0)) + int(kpis.get("outcome_pending", 0))
    return precision, cohort.height, recall, open_actions


# --- how the savings are calculated ---------------------------------------------------------


def savings_breakdown(events: pl.DataFrame, upto: dt.date, costs: dict[str, Any]) -> dict:
    """Every term of the savings on `upto`, from the events so far and the assumptions."""
    ev = events.filter(pl.col("date") <= upto)
    counts = dict(ev.group_by("kind").len().iter_rows()) if ev.height else {}
    f, p = float(costs["failure_cost"]), float(costs["p_save"])
    act = {t: counts.get(t, 0) for t in ("warn", "cordon", "migrate", "drain")}
    action_spend = {t: n * float(costs["action_cost"][t]) for t, n in act.items()}
    prevented = counts.get("prevented", 0)
    unplanned = unplanned_failures(counts)
    failures = prevented + unplanned
    reactive = failures * f
    residual = prevented * (1 - p) * f
    unplanned_cost = unplanned * f
    agent = sum(action_spend.values()) + residual + unplanned_cost
    return {
        "failures": failures,
        "prevented": prevented,
        "unplanned": unplanned,
        "false_alarms": counts.get("false_alarm", 0),
        "actions": act,
        "action_spend": action_spend,
        "reactive": reactive,
        "residual": residual,
        "unplanned_cost": unplanned_cost,
        "agent": agent,
        "savings": reactive - agent,
        "failure_cost": f,
        "p_save": p,
    }
