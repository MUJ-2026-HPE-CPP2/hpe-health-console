import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import "./operator.css";
import { AgentRun } from "./AgentRun";
import { FleetHeatmap } from "./FleetHeatmap";
import { LiveSim } from "./LiveSim";
import { PipelinePage } from "./PipelinePage";
import {
  DayData,
  DailyDate,
  adaptDailyDay,
  dailyOps,
  DriveData,
  HistoryDay,
  ImportResult,
  LogRow,
  Meta,
  QueueRow,
  SiteRow,
  fmt,
  intakeApi,
  longDate,
  ops,
  risk6,
  uploadDaily,
  weekdayDate,
} from "./api";

type Decision = "approved" | "declined";
type Decisions = Record<string, Decision>;

// Chromium left-aligns its calendar to the date input and draws it to the
// right. The anchor is wider than that popup and is kept inside the viewport
// so Friday, Saturday, and the month controls are not clipped.
const CALENDAR_ANCHOR = 260;

function placeDateAnchor(input: HTMLInputElement, host: HTMLElement) {
  const rect = host.getBoundingClientRect();
  const margin = 8;
  const width = Math.min(CALENDAR_ANCHOR, Math.max(160, window.innerWidth - margin * 2));
  let left = rect.right - width;
  if (left < margin) left = margin;
  const maxLeft = window.innerWidth - margin - width;
  if (left > maxLeft) left = Math.max(margin, maxLeft);
  input.style.left = `${left}px`;
  input.style.top = `${rect.bottom + 4}px`;
  input.style.width = `${width}px`;
}

const NAV = [
  { key: "operations", label: "Operations", path: "/operations" },
  { key: "logs", label: "Drive logs", path: "/operations/logs" },
  { key: "actions", label: "Actions", path: "/operations/actions" },
  { key: "approvals", label: "Approvals", path: "/operations/approvals" },
  { key: "sites", label: "Sites", path: "/operations/sites" },
  { key: "history", label: "History", path: "/operations/history" },
];

const SETUP = [
  { key: "intake", label: "Drive log intake", path: "/operations/intake" },
  { key: "live", label: "Live simulation", path: "/operations/live" },
  { key: "pipeline", label: "Pipeline and agent", path: "/operations/pipeline" },
  { key: "agent-run", label: "Agent run", path: "/operations/agent-run" },
];

function parseRoute() {
  const p = window.location.pathname.replace(/\/+$/, "") || "/operations";
  const q = new URLSearchParams(window.location.search);
  const m = p.match(/^\/operations\/drives\/(.+)$/);
  let page = "operations";
  if (m) page = "drive";
  else if (p === "/operations/logs") page = "logs";
  else if (p === "/operations/actions") page = "actions";
  else if (p === "/operations/approvals") page = "approvals";
  else if (p === "/operations/sites") page = "sites";
  else if (p === "/operations/history") page = "history";
  else if (p === "/operations/intake") page = "intake";
  else if (p === "/operations/live") page = "live";
  else if (p === "/operations/pipeline") page = "pipeline";
  else if (p === "/operations/agent-run") page = "agent-run";
  return { page, drive: m ? decodeURIComponent(m[1]) : null, query: q };
}

export default function OperatorApp() {
  const [meta, setMeta] = useState<Meta | null>(null);
  const [route, setRoute] = useState(parseRoute);
  const [date, setDate] = useState<string | null>(route.query.get("date"));
  const [source, setSource] = useState<"q3_replay" | "daily_upload">(route.query.get("source") === "daily_upload" ? "daily_upload" : "q3_replay");
  const [dailyDates, setDailyDates] = useState<DailyDate[]>([]);
  const [day, setDay] = useState<DayData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [simStatus, setSimStatus] = useState("Synthetic logs · one site");
  const [decisions, setDecisions] = useState<Decisions>(() => {
    try {
      return JSON.parse(sessionStorage.getItem("ops-decisions") || "{}") as Decisions;
    } catch {
      return {};
    }
  });

  useEffect(() => {
    const onPop = () => {
      const r = parseRoute();
      setRoute(r);
      const d = r.query.get("date");
      if (d) setDate(d);
      setSource(r.query.get("source") === "daily_upload" ? "daily_upload" : "q3_replay");
    };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  useEffect(() => {
    const titles: Record<string, string> = {
      live: "Drive Health · Live simulation",
      pipeline: "Drive Health · Pipeline and agent",
      "agent-run": "Drive Health · Agent run",
      intake: "Drive Health · Drive log intake",
    };
    document.title = titles[route.page] || "Drive Health · Operations";
  }, [route.page]);

  useEffect(() => {
    Promise.all([ops.meta(), dailyOps.dates().catch(() => [])]).then(([m, daily]) => {
      setMeta(m);
      setDailyDates(daily);
      const requested = route.query.get("date");
      const isDaily = route.query.get("source") === "daily_upload";
      if (isDaily && requested) {
        setDate(requested);
        setSource("daily_upload");
      } else if (requested && m.dates.includes(requested)) {
        setDate(requested);
        setSource("q3_replay");
      } else {
        setDate(m.default_date);
        setSource("q3_replay");
      }
    }).catch(() => setError("The operator console could not be loaded."));
  }, []);

  useEffect(() => {
    if (!date) return;
    let live = true;
    (source === "daily_upload" ? dailyOps.day(date).then(adaptDailyDay) : ops.day(date))
      .then((d) => live && setDay(d))
      .catch(() => live && setError("This day could not be loaded."));
    return () => {
      live = false;
    };
  }, [date, source]);

  useEffect(() => {
    dailyOps.dates().then(setDailyDates).catch(() => undefined);
  }, [route.page]);

  const navigate = useCallback(
    (path: string, d?: string | null, extra?: Record<string, string>) => {
      const q = new URLSearchParams();
      const dd = d === undefined ? date : d;
      const requestedSource = extra?.source;
      const nextSource = requestedSource === "daily_upload" || requestedSource === "q3_replay" ? requestedSource : source;
      if (dd) q.set("date", dd);
      q.set("source", nextSource);
      for (const [k, v] of Object.entries(extra || {})) if (v && k !== "source") q.set(k, v);
      const url = `${path}${q.toString() ? `?${q}` : ""}`;
      window.history.pushState({}, "", url);
      if (dd) setDate(dd);
      setSource(nextSource);
      setRoute(parseRoute());
      window.scrollTo(0, 0);
    },
    [date, source],
  );

  const changeDate = (d: string) => {
    setDate(d);
    const q = new URLSearchParams(window.location.search);
    q.set("date", d);
    q.set("source", source);
    window.history.replaceState({}, "", `${window.location.pathname}?${q}`);
  };

  const decide = (key: string, v: Decision | null) => {
    setDecisions((prev) => {
      const next = { ...prev };
      if (v) next[key] = v;
      else delete next[key];
      sessionStorage.setItem("ops-decisions", JSON.stringify(next));
      return next;
    });
  };

  const openDrive = (id: string) => { if (source !== "daily_upload") navigate(`/operations/drives/${encodeURIComponent(id)}`); };

  const pendingOpen = day
    ? day.approvals.filter((a) => !decisions[`${day.date}|${a.drive_id}`]).length
    : 0;
  const dateRef = useRef<HTMLDivElement>(null);
  const dateInputRef = useRef<HTMLInputElement>(null);

  useLayoutEffect(() => {
    const place = () => {
      const input = dateInputRef.current;
      const host = dateRef.current;
      if (input && host) placeDateAnchor(input, host);
    };
    place();
    window.addEventListener("resize", place);
    window.addEventListener("scroll", place, true);
    return () => {
      window.removeEventListener("resize", place);
      window.removeEventListener("scroll", place, true);
    };
  }, [date, source, meta, dailyDates.length]);

  const openDatePicker = () => {
    const input = dateInputRef.current;
    const host = dateRef.current;
    if (!input || !host) return;
    placeDateAnchor(input, host);
    try {
      input.showPicker();
    } catch {
      input.focus();
    }
  };

  const idx = source === "daily_upload" ? dailyDates.findIndex((d) => d.date === date) : (meta && date ? meta.dates.indexOf(date) : -1);
  const simPage = ["live", "pipeline", "agent-run"].includes(route.page);

  return (
    <div className="ops">
      <header className="ops-top">
        <div className="ops-brand">
          <span className="ops-hpe">HPE</span>
          <span className="ops-hpe-box" />
          <span className="ops-product">Drive Health</span>
          {meta?.sample && <span className="ops-sample">SAMPLE DATA</span>}
        </div>
        <div className="ops-top-right">
          {simPage && (
            <span className="ops-replay ops-sim-status">
              <i className="ops-sim-dot" />
              {simStatus}
            </span>
          )}
          {!simPage && (
            <span className="ops-replay">
              {source === "daily_upload"
                ? day?.simulationOnly
                  ? "Daily upload · simulation scores"
                  : day?.scores_available
                    ? "Daily upload · frozen model"
                    : "Daily upload · not scored"
                : "Recorded replay · Q3 2026"}
            </span>
          )}
          {!simPage && dailyDates.length > 0 && <button className="ops-linkbtn" onClick={() => { const nextSource = source === "daily_upload" ? "q3_replay" : "daily_upload"; const nextDate = nextSource === "daily_upload" ? dailyDates[0].date : (meta?.default_date ?? date ?? dailyDates[0].date); setSource(nextSource); setDate(nextDate); const q = new URLSearchParams(); q.set("date", nextDate); q.set("source", nextSource); window.history.replaceState({}, "", window.location.pathname + "?" + q); }}>{source === "daily_upload" ? "View Q3 replay" : "View daily uploads"}</button>}
          {!simPage && meta && date && (
            <div className="ops-date" ref={dateRef}>
              <button
                aria-label="Previous day"
                disabled={idx <= 0}
                onClick={() => changeDate(source === "daily_upload" ? dailyDates[idx - 1].date : meta.dates[idx - 1])}
              >
                ‹
              </button>
              <button type="button" className="ops-date-label" aria-haspopup="dialog" aria-label={`Choose date, ${longDate(date)}`} onClick={openDatePicker}>
                {longDate(date)}
              </button>
              <button
                aria-label="Next day"
                disabled={idx < 0 || idx >= (source === "daily_upload" ? dailyDates.length : meta.dates.length) - 1}
                onClick={() => changeDate(source === "daily_upload" ? dailyDates[idx + 1].date : meta.dates[idx + 1])}
              >
                ›
              </button>
              <input
                ref={dateInputRef}
                className="ops-date-input"
                type="date"
                tabIndex={-1}
                aria-hidden="true"
                value={date}
                min={source === "daily_upload" ? dailyDates[0]?.date : meta.dates[0]}
                max={source === "daily_upload" ? dailyDates[dailyDates.length - 1]?.date : meta.dates[meta.dates.length - 1]}
                onChange={(e) => {
                  if (source === "daily_upload" ? dailyDates.some((d) => d.date === e.target.value) : meta.dates.includes(e.target.value)) changeDate(e.target.value);
                }}
              />
            </div>
          )}
        </div>
      </header>
      <div className="ops-body">
        <nav className="ops-nav">
          <div className="ops-nav-group">Drive Health</div>
          {NAV.map((n) => {
            const active =
              route.page === n.key ||
              (route.page === "drive" && n.key === "logs");
            return (
              <a
                key={n.key}
                href={n.path}
                className={`ops-nav-item${active ? " active" : ""}`}
                onClick={(e) => {
                  e.preventDefault();
                  navigate(n.path);
                }}
              >
                <span className="ops-dot" />
                <span>{n.label}</span>
                {n.key === "approvals" && pendingOpen > 0 && <span className="ops-badge">{pendingOpen}</span>}
              </a>
            );
          })}
          <div className="ops-nav-group ops-nav-group2">Setup</div>
          {SETUP.map((n) => (
            <a
              key={n.key}
              href={n.path}
              className={`ops-nav-item${route.page === n.key ? " active" : ""}`}
              onClick={(e) => {
                e.preventDefault();
                navigate(n.path);
              }}
            >
              <span className="ops-dot" />
              <span>{n.label}</span>
            </a>
          ))}
          <div className="ops-nav-foot">
            <a href="/">Workflow canvas</a>
          </div>
        </nav>
        <main className="ops-main">
          {error && <div className="ops-card">{error}</div>}
          {!error && !simPage && (!day || !date || !meta) && <div className="ops-loading">Loading…</div>}
          {!error && day && date && meta && route.page === "operations" && (
            <Operations day={day} openDrive={openDrive} navigate={navigate} decisions={decisions} decide={decide} />
          )}
          {!error && day && date && meta && route.page === "logs" && (
            <DriveLogs date={date} meta={meta} openDrive={openDrive} initial={route.query} source={source} siteNames={day.sites.map((s) => s.site)} />
          )}
          {!error && day && date && route.page === "actions" && (
            <Actions day={day} openDrive={openDrive} decisions={decisions} />
          )}
          {!error && day && date && route.page === "approvals" && (
            <Approvals day={day} openDrive={openDrive} decisions={decisions} decide={decide} />
          )}
          {!error && day && date && route.page === "sites" && (
            <Sites day={day} navigate={navigate} openDrive={openDrive} source={source} />
          )}
          {!error && day && date && meta && route.page === "history" && (
            <History selected={date} navigate={navigate} meta={meta} source={source} />
          )}
          {!error && date && route.page === "drive" && route.drive && (
            <DrivePage id={route.drive} date={date} navigate={navigate} decisions={decisions} decide={decide} />
          )}
          {!error && route.page === "intake" && <Intake navigate={navigate} />}
          {!error && route.page === "live" && (
            <LiveSim query={route.query} navigate={navigate} onStatus={setSimStatus} />
          )}
          {!error && route.page === "pipeline" && (
            <PipelinePage query={route.query} navigate={navigate} onStatus={setSimStatus} />
          )}
          {!error && route.page === "agent-run" && (
            <AgentRun query={route.query} onStatus={setSimStatus} />
          )}
        </main>
      </div>
    </div>
  );
}

type Nav = (path: string, d?: string | null, extra?: Record<string, string>) => void;

function isPendingStatus(status: string): boolean {
  return status === "Pending" || status.startsWith("Pending");
}

function StatusTag({ status, action }: { status: string; action: string }) {
  let cls = "done";
  if (isPendingStatus(status)) cls = "pending";
  else if (status === "Watching") cls = "watching";
  else if (action === "Stop writes") cls = "done-stop";
  else if (status === "Declined") cls = "declined";
  return <span className={`ops-tag ${cls}`}>{status}</span>;
}

function effectiveStatus(r: QueueRow, date: string, decisions: Decisions): string {
  if (!isPendingStatus(r.status)) return r.status;
  const d = decisions[`${date}|${r.drive_id}`];
  if (d === "approved") return "Approved";
  if (d === "declined") return "Declined";
  return "Pending";
}

function ApprovalPanel({
  a,
  date,
  decisions,
  decide,
  openDrive,
}: {
  a: QueueRow;
  date: string;
  decisions: Decisions;
  decide: (k: string, v: Decision | null) => void;
  openDrive: (id: string) => void;
}) {
  const key = `${date}|${a.drive_id}`;
  const d = decisions[key];
  return (
    <div className="ops-approval">
      <button className="ops-drive-link" onClick={() => openDrive(a.drive_id)}>
        {a.drive_id}
      </button>
      <div className="ops-sub">
        {a.site} · {a.model}
      </div>
      <dl className="ops-kv">
        <dt>Failure risk</dt>
        <dd className="num strong">{risk6(a.risk)}</dd>
        <dt>Action</dt>
        <dd className="strong">{a.action}</dd>
        <dt>Hold reason</dt>
        <dd className="strong">{a.hold_reason ?? "–"}</dd>
        {a.requested && a.requested !== date && (
          <>
            <dt>Waiting since</dt>
            <dd>{longDate(a.requested)}</dd>
          </>
        )}
      </dl>
      {!d ? (
        <div className="ops-btns">
          <button className="ops-btn primary" onClick={() => decide(key, "approved")}>
            Approve
          </button>
          <button className="ops-btn" onClick={() => decide(key, "declined")}>
            Decline
          </button>
        </div>
      ) : (
        <div className="ops-btns ops-decided">
          <StatusTag status={d === "approved" ? "Approved" : "Declined"} action={a.action} />
          <button className="ops-linkbtn" onClick={() => decide(key, null)}>
            Undo
          </button>
        </div>
      )}
    </div>
  );
}

function SiteBars({ sites, onSite }: { sites: SiteRow[]; onSite?: (s: string) => void }) {
  const shown = sites.filter((s) => s.at_risk > 0 || s.site !== "unplaced");
  const max = Math.max(1, ...shown.map((s) => s.at_risk));
  return (
    <div className="ops-sites">
      {shown.map((s) => (
        <div
          key={s.site}
          className={`ops-site-row${onSite ? " clickable" : ""}`}
          onClick={() => onSite?.(s.site)}
        >
          <span className="ops-site-name">{s.site}</span>
          <span className="ops-site-track">
            <span className="ops-site-bar" style={{ width: `${Math.max((s.at_risk / max) * 100, 0.6)}%` }} />
          </span>
          <span className="ops-site-val num">{fmt(s.at_risk)}</span>
        </div>
      ))}
    </div>
  );
}

const CHIPS: { key: string; label: string; match: (r: QueueRow) => boolean }[] = [
  { key: "all", label: "All", match: () => true },
  { key: "warn", label: "Watch", match: (r) => r.kind === "warn" },
  { key: "cordon", label: "Stop writes", match: (r) => r.kind === "cordon" },
  { key: "migrate", label: "Move data", match: (r) => r.kind === "migrate" },
  { key: "drain", label: "Retire", match: (r) => r.kind === "drain" },
  { key: "pending", label: "Pending", match: (r) => isPendingStatus(r.status) || r.kind === "review_requested" },
];

function QueueTable({
  rows,
  date,
  decisions,
  openDrive,
  limit,
}: {
  rows: QueueRow[];
  date: string;
  decisions: Decisions;
  openDrive: (id: string) => void;
  limit?: number;
}) {
  const shown = limit ? rows.slice(0, limit) : rows;
  return (
    <table className="ops-table">
      <thead>
        <tr>
          <th>Drive</th>
          <th>Site</th>
          <th>Model</th>
          <th className="r">Failure risk</th>
          <th>Action</th>
          <th>Status</th>
        </tr>
      </thead>
      <tbody>
        {shown.map((r, i) => {
          const st = effectiveStatus(r, date, decisions);
          return (
            <tr key={`${r.drive_id}-${r.kind}-${i}`} onClick={() => openDrive(r.drive_id)} className="clickable">
              <td className="mono">{r.drive_id}</td>
              <td>{r.site ?? "–"}</td>
              <td>{r.model ?? "–"}</td>
              <td className="r num">{risk6(r.risk)}</td>
              <td>{r.action}</td>
              <td>
                <StatusTag status={st} action={r.action} />
              </td>
            </tr>
          );
        })}
        {shown.length === 0 && (
          <tr>
            <td colSpan={6} className="ops-empty">
              None
            </td>
          </tr>
        )}
      </tbody>
    </table>
  );
}

function Chips({ queue, value, onChange, withAll }: { queue: QueueRow[]; value: string; onChange: (k: string) => void; withAll?: boolean }) {
  return (
    <div className="ops-chips">
      {CHIPS.filter((c) => withAll || c.key !== "all").map((c) => (
        <button key={c.key} className={`ops-chip${value === c.key ? " active" : ""}`} onClick={() => onChange(c.key)}>
          {c.label} <b className="num">{fmt(queue.filter(c.match).length)}</b>
        </button>
      ))}
    </div>
  );
}

function LogTable({ rows, openDrive, full }: { rows: LogRow[]; openDrive: (id: string) => void; full?: boolean }) {
  return (
    <table className="ops-table">
      <thead>
        <tr>
          <th>Drive</th>
          <th>Site</th>
          {full && <th>Model</th>}
          <th className="r">Reallocated sectors</th>
          <th className="r">Pending sectors</th>
          {full && <th className="r">Offline uncorrectable</th>}
          <th className="r">Power-on hours</th>
          <th className="r">Failure risk</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((r) => (
          <tr key={r.drive_id} className="clickable" onClick={() => openDrive(r.drive_id)}>
            <td className="mono">{r.drive_id}</td>
            <td>{r.site ?? "–"}</td>
            {full && <td>{r.model ?? "–"}</td>}
            <td className="r num">{fmt(r.reallocated_sectors)}</td>
            <td className="r num">{fmt(r.pending_sectors)}</td>
            {full && <td className="r num">{fmt(r.offline_uncorrectable)}</td>}
            <td className="r num">{fmt(r.power_on_hours)}</td>
            <td className="r num">{risk6(r.risk)}</td>
          </tr>
        ))}
        {rows.length === 0 && (
          <tr>
            <td colSpan={8} className="ops-empty">
              None
            </td>
          </tr>
        )}
      </tbody>
    </table>
  );
}

function Operations({
  day,
  openDrive,
  navigate,
  decisions,
  decide,
}: {
  day: DayData;
  openDrive: (id: string) => void;
  navigate: Nav;
  decisions: Decisions;
  decide: (k: string, v: Decision | null) => void;
}) {
  const [chip, setChip] = useState("all");
  const k = day.kpis;
  const match = CHIPS.find((c) => c.key === chip)!.match;
  const filtered = day.queue.filter(match);
  const pendingRow = (r: QueueRow) => isPendingStatus(r.status) || r.kind === "review_requested";
  // Overview: pending first, then other protective actions, then watches.
  const rows =
    chip === "all"
      ? [
          ...filtered.filter(pendingRow),
          ...filtered.filter((r) => !pendingRow(r) && ["drain", "migrate", "cordon"].includes(r.kind)).slice(0, 6),
          ...filtered.filter((r) => r.kind === "warn" && !pendingRow(r)).slice(0, 2),
        ]
      : filtered;
  const openPending = day.approvals.filter((a) => !decisions[`${day.date}|${a.drive_id}`]).length;
  const o = day.outcomes;
  return (
    <>
      <div className="ops-title-row">
        <h1>Operations</h1>
        <span className="ops-day-label">{weekdayDate(day.date)}</span>
      </div>
      {day.scoringNotice && <p className="ops-note">{day.scoringNotice}</p>}
      <div className="ops-kpis">
        <div className="ops-kpi">
          <div className="l">Drive logs</div>
          <div className="v num">{fmt(k.drive_logs)}</div>
          <div className="n">Received today</div>
        </div>
        <div className="ops-kpi">
          <div className="l">Healthy</div>
          <div className="v num">{fmt(k.healthy)}</div>
          <div className="n">No action</div>
        </div>
        <div className="ops-kpi">
          <div className="l">At risk</div>
          <div className="v num">{fmt(k.at_risk)}</div>
          <div className="n">Flagged today</div>
        </div>
        <div className="ops-kpi">
          <div className="l">Actions</div>
          <div className="v num">{fmt(k.actions)}</div>
          <div className="n">
            {fmt(k.watch)} watch · {fmt(k.protective)} protective
          </div>
        </div>
        <div className="ops-kpi">
          <div className="l">Pending approval</div>
          <div className={`v num${openPending ? " amber" : ""}`}>{fmt(openPending)}</div>
          <div className="n">{fmt(k.queued_tomorrow)} queued</div>
        </div>
      </div>
      <div className="ops-mid">
        <div className="ops-left">
          <section className="ops-card">
            <h2>Pending approval</h2>
            {day.approvals.length === 0 && <div className="ops-none">None</div>}
            {day.approvals.map((a) => (
              <ApprovalPanel key={a.drive_id} a={a} date={day.date} decisions={decisions} decide={decide} openDrive={openDrive} />
            ))}
            <div className="ops-queued">
              <span>Queued for tomorrow</span>
              <b className="num">{fmt(k.queued_tomorrow)}</b>
            </div>
          </section>
          <section className="ops-card">
            <h2>At risk by site</h2>
            <SiteBars sites={day.sites} onSite={(s) => navigate("/operations/logs", undefined, { site: s, risk: "at_risk" })} />
          </section>
        </div>
        <section className="ops-card ops-queue">
          <div className="ops-card-head">
            <h2>Action queue</h2>
            <button className="ops-linkbtn" onClick={() => navigate("/operations/actions")}>
              All {fmt(day.queue.length)} ›
            </button>
          </div>
          <Chips queue={day.queue} value={chip} onChange={setChip} />
          <QueueTable rows={rows} date={day.date} decisions={decisions} openDrive={openDrive} limit={12} />
        </section>
      </div>
      <div className="ops-bottom">
        <section className="ops-card">
          <div className="ops-card-head">
            <h2>Drive logs</h2>
            <button className="ops-linkbtn" onClick={() => navigate("/operations/logs")}>
              All {fmt(k.drive_logs)} ›
            </button>
          </div>
          <LogTable rows={day.drive_logs_sample} openDrive={openDrive} />
        </section>
        <section className="ops-card">
          <h2>Outcomes</h2>
          {day.outcomesNote ? (
            <p className="ops-note">{day.outcomesNote}</p>
          ) : (
          <dl className="ops-outcomes">
            <dt>Failures</dt>
            <dd className="num">{fmt(o.failures)}</dd>
            <dt>Prevented</dt>
            <dd className="num green">{fmt(o.prevented)}</dd>
            <dt>No warning</dt>
            <dd className="num">{fmt(o.no_warning)}</dd>
            {o.warned_failures > 0 && (
              <>
                <dt>Failed after watch</dt>
                <dd className="num">{fmt(o.warned_failures)}</dd>
              </>
            )}
            <dt>Late failures</dt>
            <dd className="num">{fmt(o.late_failures)}</dd>
            <dt>False alarms</dt>
            <dd className="num">{fmt(o.false_alarms)}</dd>
          </dl>
          )}
        </section>
      </div>
    </>
  );
}

function Pager({ page, size, total, setPage }: { page: number; size: number; total: number; setPage: (p: number) => void }) {
  const pages = Math.max(1, Math.ceil(total / size));
  const from = total === 0 ? 0 : (page - 1) * size + 1;
  const to = Math.min(total, page * size);
  return (
    <div className="ops-pager">
      <span className="num">
        {fmt(from)}–{fmt(to)} of {fmt(total)}
      </span>
      <button className="ops-btn" disabled={page <= 1} onClick={() => setPage(page - 1)}>
        Previous
      </button>
      <span className="num">
        Page {fmt(page)} of {fmt(pages)}
      </span>
      <button className="ops-btn" disabled={page >= pages} onClick={() => setPage(page + 1)}>
        Next
      </button>
    </div>
  );
}

function DriveLogs({
  date,
  meta,
  openDrive,
  initial,
  source,
  siteNames,
}: {
  date: string;
  meta: Meta;
  openDrive: (id: string) => void;
  initial: URLSearchParams;
  source: "q3_replay" | "daily_upload";
  siteNames: string[];
}) {
  const [q, setQ] = useState(initial.get("q") || "");
  const [site, setSite] = useState(initial.get("site") || "");
  const [risk, setRisk] = useState(initial.get("risk") || "");
  const [sort, setSort] = useState("risk");
  const [page, setPage] = useState(1);
  const [data, setData] = useState<{ total: number; rows: LogRow[] } | null>(null);
  const size = 50;
  useEffect(() => setPage(1), [date, q, site, risk, sort]);
  useEffect(() => {
    let live = true;
    const t = setTimeout(() => {
      (source === "daily_upload" ? dailyOps.logs(date, { q, site, page, size }).then((d) => ({ total: d.total, rows: d.rows.map((r) => ({ drive_id: String(r.drive_id ?? ""), site: (r.datacenter as string | null) ?? null, model: (r.drive_model as string | null) ?? null, risk: (r.p_fail as number | null) ?? null, reallocated_sectors: (r.smart_5_raw as number | null) ?? null, pending_sectors: (r.smart_197_raw as number | null) ?? null, offline_uncorrectable: (r.smart_198_raw as number | null) ?? null, reported_uncorrectable: (r.smart_187_raw as number | null) ?? null, power_on_hours: (r.smart_9_raw as number | null) ?? null })) })) : ops.logs(date, { q, site, risk, sort, page, size })).then((d) => live && setData(d));
    }, 150);
    return () => {
      live = false;
      clearTimeout(t);
    };
  }, [date, q, site, risk, sort, page, source]);
  const availableSites = source === "daily_upload" ? siteNames : meta.sites;
  const sites = availableSites.filter((s) => s !== "unplaced").concat(availableSites.includes("unplaced") ? ["unplaced"] : []);
  return (
    <>
      <div className="ops-title-row">
        <h1>Drive logs</h1>
        <span className="ops-day-label">{weekdayDate(date)}</span>
      </div>
      <section className="ops-card">
        <div className="ops-filters">
          <input
            className="ops-input"
            placeholder="Search drive"
            value={q}
            onChange={(e) => setQ(e.target.value)}
            aria-label="Search drive"
          />
          <select className="ops-input" value={site} onChange={(e) => setSite(e.target.value)} aria-label="Site">
            <option value="">All sites</option>
            {sites.map((s) => (
              <option key={s} value={s}>
                {s === "unplaced" ? "Unplaced" : s}
              </option>
            ))}
          </select>
          <select className="ops-input" value={risk} onChange={(e) => setRisk(e.target.value)} aria-label="Health">
            <option value="">All drives</option>
            <option value="at_risk">At risk</option>
            <option value="healthy">Healthy</option>
          </select>
          <select className="ops-input" value={sort} onChange={(e) => setSort(e.target.value)} aria-label="Sort">
            <option value="risk">Highest risk first</option>
            <option value="reallocated">Most reallocated sectors</option>
            <option value="drive">Drive id</option>
          </select>
          <span className="ops-count num">{data ? `${fmt(data.total)} drive logs` : ""}</span>
        </div>
        <LogTable rows={data?.rows ?? []} openDrive={openDrive} full />
        {data && <Pager page={page} size={size} total={data.total} setPage={setPage} />}
      </section>
    </>
  );
}

function Actions({ day, openDrive, decisions }: { day: DayData; openDrive: (id: string) => void; decisions: Decisions }) {
  const [chip, setChip] = useState("all");
  const [page, setPage] = useState(1);
  const size = 50;
  const match = CHIPS.find((c) => c.key === chip)!.match;
  const rows = useMemo(() => day.queue.filter(match), [day, chip]);
  useEffect(() => setPage(1), [chip, day.date]);
  return (
    <>
      <div className="ops-title-row">
        <h1>Actions</h1>
        <span className="ops-day-label">{weekdayDate(day.date)}</span>
      </div>
      <section className="ops-card">
        <div className="ops-card-head">
          <Chips queue={day.queue} value={chip} onChange={setChip} withAll />
          <span className="ops-count num">
            {fmt(day.kpis.actions)} actions · {fmt(day.kpis.queued_tomorrow)} queued for tomorrow
          </span>
        </div>
        <QueueTable rows={rows.slice((page - 1) * size, page * size)} date={day.date} decisions={decisions} openDrive={openDrive} />
        <Pager page={page} size={size} total={rows.length} setPage={setPage} />
      </section>
    </>
  );
}

function Approvals({
  day,
  openDrive,
  decisions,
  decide,
}: {
  day: DayData;
  openDrive: (id: string) => void;
  decisions: Decisions;
  decide: (k: string, v: Decision | null) => void;
}) {
  return (
    <>
      <div className="ops-title-row">
        <h1>Approvals</h1>
        <span className="ops-day-label">{weekdayDate(day.date)}</span>
      </div>
      <div className="ops-two">
        <section className="ops-card">
          <h2>Waiting for approval</h2>
          {day.approvals.length === 0 && <div className="ops-none">None</div>}
          <div className="ops-approval-grid">
            {day.approvals.map((a) => (
              <ApprovalPanel key={a.drive_id} a={a} date={day.date} decisions={decisions} decide={decide} openDrive={openDrive} />
            ))}
          </div>
        </section>
        <section className="ops-card">
          <h2>Queued for tomorrow</h2>
          <div className="ops-big num">{fmt(day.kpis.queued_tomorrow)}</div>
        </section>
      </div>
    </>
  );
}

function Sites({ day, navigate, openDrive, source }: { day: DayData; navigate: Nav; openDrive: (id: string) => void; source: "q3_replay" | "daily_upload" }) {
  const sites = day.sites.filter((s) => s.at_risk > 0 || s.site !== "unplaced");
  const max = Math.max(1, ...sites.map((s) => s.at_risk));
  const total = sites.reduce((a, s) => a + s.at_risk, 0);
  return (
    <>
      <div className="ops-title-row">
        <h1>Sites</h1>
        <span className="ops-day-label">{weekdayDate(day.date)}</span>
      </div>
      <FleetHeatmap date={day.date} openDrive={openDrive} source={source} />
      <section className="ops-card">
        <div className="ops-card-head">
          <h2>At risk by site</h2>
          <span className="ops-count num">{fmt(total)} at risk</span>
        </div>
        <table className="ops-table">
          <thead>
            <tr>
              <th>Site</th>
              <th className="ops-bar-col"></th>
              <th className="r">At risk</th>
              <th className="r">Share of at risk</th>
              <th className="r">Drive logs</th>
              <th className="r">At risk share of site</th>
            </tr>
          </thead>
          <tbody>
            {sites.map((s) => (
              <tr
                key={s.site}
                className="clickable"
                onClick={() => navigate("/operations/logs", undefined, { site: s.site, risk: "at_risk" })}
              >
                <td className="strong">{s.site === "unplaced" ? "Unplaced" : s.site}</td>
                <td className="ops-bar-col">
                  <span className="ops-site-track">
                    <span className="ops-site-bar" style={{ width: `${Math.max((s.at_risk / max) * 100, 0.6)}%` }} />
                  </span>
                </td>
                <td className="r num">{fmt(s.at_risk)}</td>
                <td className="r num">{total ? `${((s.at_risk / total) * 100).toFixed(1)}%` : "–"}</td>
                <td className="r num">{fmt(s.drive_logs)}</td>
                <td className="r num">{s.drive_logs ? `${((s.at_risk / s.drive_logs) * 100).toFixed(2)}%` : "–"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </>
  );
}

function History({ selected, navigate, meta, source }: { selected: string; navigate: Nav; meta: Meta; source: "q3_replay" | "daily_upload" }) {
  const [days, setDays] = useState<HistoryDay[] | null>(null);
  const [qs, setQs] = useState<Record<string, number> | null>(null);
  useEffect(() => {
    Promise.all([ops.history(), dailyOps.history().catch(() => ({ days: [] as HistoryDay[] }))]).then(([h, daily]) => {
      const recorded = h.days.map((d) => ({ ...d, source: d.source ?? "q3_replay" }));
      setDays([...recorded, ...daily.days].sort((a, b) => b.date.localeCompare(a.date) || String(a.source).localeCompare(String(b.source))));
      setQs(h.quarter_summary);
    });
  }, []);
  return (
    <>
      <div className="ops-title-row">
        <h1>History</h1>
        <span className="ops-day-label">
          Q3 replay and daily uploads
        </span>
      </div>
      {qs && (
        <div className="ops-kpis ops-kpis-4">
          <div className="ops-kpi">
            <div className="l">Quarter · drives</div>
            <div className="v num">{fmt(qs.drives)}</div>
          </div>
          <div className="ops-kpi">
            <div className="l">Quarter · failures</div>
            <div className="v num">{fmt(qs.failures)}</div>
            <div className="n">{fmt(qs.outcome_pending)} outcomes pending</div>
          </div>
          <div className="ops-kpi">
            <div className="l">Quarter · prevented</div>
            <div className="v num">{fmt(qs.prevented)}</div>
          </div>
          <div className="ops-kpi">
            <div className="l">Quarter · false alarms</div>
            <div className="v num">{fmt(qs.false_alarm)}</div>
          </div>
        </div>
      )}
      <section className="ops-card">
        <table className="ops-table">
          <thead>
            <tr>
              <th>Date</th>
              <th>Source</th>
              <th className="r">Drive logs</th>
              <th className="r">At risk</th>
              <th className="r">Actions</th>
              <th className="r">Pending approval</th>
              <th className="r">Queued for tomorrow</th>
              <th className="r">Failures</th>
              <th className="r">Prevented</th>
            </tr>
          </thead>
          <tbody>
            {(days ?? []).map((d) => (
              <tr
                key={d.date + String((d as any).source ?? "q3_replay")}
                className={`clickable${d.date === selected && ((d as any).source === "daily_upload") === (source === "daily_upload") ? " selected" : ""}`}
                onClick={() => navigate("/operations", d.date, { source: (d as any).source === "daily_upload" ? "daily_upload" : "q3_replay" })}
              >
                <td className="strong">{longDate(d.date)}</td>
                <td>{d.source === "daily_upload" ? "Daily upload" : "Q3 replay"}</td>
                <td className="r num">{fmt(d.drive_logs)}</td>
                <td className="r num">{fmt(d.at_risk)}</td>
                <td className="r num">{fmt(d.actions)}</td>
                <td className="r num">{fmt(d.pending_approval)}</td>
                <td className="r num">{fmt(d.queued_tomorrow)}</td>
                <td className="r num">{typeof d.failures === "string" ? d.failures : fmt(d.failures)}</td>
                <td className="r num green">{typeof d.prevented === "string" ? d.prevented : fmt(d.prevented)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </>
  );
}

function DrivePage({
  id,
  date,
  navigate,
  decisions,
  decide,
}: {
  id: string;
  date: string;
  navigate: Nav;
  decisions: Decisions;
  decide: (k: string, v: Decision | null) => void;
}) {
  const [d, setD] = useState<DriveData | null>(null);
  const [missing, setMissing] = useState(false);
  useEffect(() => {
    setMissing(false);
    ops
      .drive(id, date)
      .then(setD)
      .catch(() => setMissing(true));
  }, [id, date]);
  if (missing) return <div className="ops-card">Drive {id} is not in the recording.</div>;
  if (!d) return <div className="ops-loading">Loading…</div>;
  const key = `${date}|${id}`;
  const dec = decisions[key];
  const pending = d.decision.pending;
  const status = pending && dec ? (dec === "approved" ? "Approved" : "Declined") : d.status;
  const log = d.log;
  return (
    <>
      <div className="ops-crumb">
        <button className="ops-linkbtn" onClick={() => navigate("/operations/logs")}>
          Drive logs
        </button>{" "}
        / {id}
      </div>
      <div className="ops-title-row">
        <h1 className="mono">{id}</h1>
        <span
          className={`ops-tag ${status === "Waiting for approval" ? "pending" : status === "At risk" ? "risk" : status === "Declined" ? "declined" : "done"}`}
        >
          {status}
        </span>
        <span className="ops-day-label">{weekdayDate(date)}</span>
      </div>
      <div className="ops-drive-meta">
        {d.drive.site} · {d.drive.model}
        {d.drive.capacity_tb ? ` · ${d.drive.capacity_tb} TB` : ""}
        {d.drive.vault ? ` · vault ${d.drive.vault}` : ""}
        {d.drive.pod !== null ? `, pod ${d.drive.pod}` : ""}
      </div>
      <div className="ops-three">
        <section className="ops-card">
          <h2>Drive log</h2>
          {log ? (
            <dl className="ops-kv wide">
              <dt>Reallocated sectors</dt>
              <dd className="num">{fmt(log.reallocated_sectors)}</dd>
              <dt>Pending sectors</dt>
              <dd className="num">{fmt(log.pending_sectors)}</dd>
              <dt>Offline uncorrectable</dt>
              <dd className="num">{fmt(log.offline_uncorrectable)}</dd>
              <dt>Reported uncorrectable</dt>
              <dd className="num">{fmt(log.reported_uncorrectable)}</dd>
              <dt>Power-on hours</dt>
              <dd className="num">{fmt(log.power_on_hours)}</dd>
            </dl>
          ) : (
            <div className="ops-none">No log today</div>
          )}
        </section>
        <section className="ops-card">
          <h2>Failure risk</h2>
          <div className="ops-big num">{risk6(d.risk)}</div>
          <dl className="ops-kv wide">
            <dt>Earlier watch</dt>
            <dd>{d.earlier_watch ? longDate(d.earlier_watch) : "–"}</dd>
            <dt>Site</dt>
            <dd>{d.drive.site ?? "–"}</dd>
            <dt>Location</dt>
            <dd>
              vault {d.drive.vault ?? "–"}, pod {d.drive.pod ?? "–"}
            </dd>
          </dl>
        </section>
        <section className="ops-card">
          <h2>Decision</h2>
          {d.decision.action ? (
            <>
              <dl className="ops-kv wide">
                <dt>Action</dt>
                <dd className="strong">{d.decision.action}</dd>
                <dt>Status</dt>
                <dd>{status === "Waiting for approval" || dec ? status : d.decision.status}</dd>
                {d.decision.hold_reason && (
                  <>
                    <dt>Hold reason</dt>
                    <dd className="strong">{d.decision.hold_reason}</dd>
                  </>
                )}
              </dl>
              {pending && !dec && (
                <div className="ops-btns">
                  <button className="ops-btn primary" onClick={() => decide(key, "approved")}>
                    Approve
                  </button>
                  <button className="ops-btn" onClick={() => decide(key, "declined")}>
                    Decline
                  </button>
                </div>
              )}
              {pending && dec && (
                <div className="ops-btns ops-decided">
                  <StatusTag status={dec === "approved" ? "Approved" : "Declined"} action={d.decision.action} />
                  <button className="ops-linkbtn" onClick={() => decide(key, null)}>
                    Undo
                  </button>
                </div>
              )}
            </>
          ) : (
            <div className="ops-none">No action today</div>
          )}
        </section>
      </div>
      <section className="ops-card">
        <h2>History</h2>
        <table className="ops-table">
          <thead>
            <tr>
              <th>Date</th>
              <th>Event</th>
            </tr>
          </thead>
          <tbody>
            {d.history.map((h, i) => (
              <tr key={i}>
                <td className="nowrap">{longDate(h.date)}</td>
                <td>{h.text}</td>
              </tr>
            ))}
            {d.history.length === 0 && (
              <tr>
                <td colSpan={2} className="ops-empty">
                  None
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </section>
    </>
  );
}

function Intake({ navigate }: { navigate: Nav }) {
  const [res, setRes] = useState<ImportResult | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [list, setList] = useState<(Partial<ImportResult> & { scoring_status?: string })[]>([]);
  const [logs, setLogs] = useState<{ total: number; rows: Record<string, string | number | null>[]; scored: boolean } | null>(null);
  const [showHidden, setShowHidden] = useState(false);

  const refreshList = () => intakeApi.list().then(setList).catch(() => undefined);
  useEffect(() => {
    refreshList();
    // Reopen the latest recorded Backblaze day that was accepted, so the page is ready for the meeting.
    intakeApi
      .list()
      .then((l) => {
        const last = l.find((r) => r.accepted);
        if (last?.id) return intakeApi.get(last.id).then(setRes);
        return undefined;
      })
      .catch(() => undefined);
  }, []);

  useEffect(() => {
    if (!res?.accepted) {
      setLogs(null);
      return;
    }
    intakeApi.logs(res.id, 1, 5).then(setLogs).catch(() => setLogs(null));
  }, [res?.id, res?.scoring?.status, res?.accepted]);

  useEffect(() => {
    if (!res || res.scoring?.status !== "running") return;
    const t = setInterval(() => {
      intakeApi.get(res.id).then((r) => {
        setRes(r);
        if (r.scoring?.status !== "running") refreshList();
      });
    }, 1500);
    return () => clearInterval(t);
  }, [res]);

  const onFile = async (file: File) => {
    setErr(null);
    setBusy("Checking file…");
    setLogs(null);
    try {
      const r = await uploadDaily(file);
      const full = r.accepted ? await intakeApi.get(r.id) : r;
      setRes(full);
      refreshList();
      if (full.accepted && full.scoring?.status === "ready") {
        setBusy("Scoring…");
        await intakeApi.score(full.id);
        setRes(await intakeApi.get(full.id));
      }
    } catch (e) {
      setErr(String(e));
    } finally {
      setBusy(null);
    }
  };

  const sc = res?.scoring;
  const scored = sc?.status === "done";
  const sites = res?.site_breakdown ?? (res?.sites || []).map((s) => ({ ...s }) as { site: string; drive_logs: number; scored?: number; at_risk?: number });
  const maxLogs = Math.max(1, ...sites.map((s) => s.drive_logs));
  const maxAtRisk = Math.max(1, ...sites.map((s) => s.at_risk ?? 0));
  const shownImports = list.filter((r) => r.accepted);
  const hiddenCount = list.length - shownImports.length;
  const importsToShow = showHidden ? list : shownImports;
  const received = (s?: string) => (s ? s.replace("T", " ").slice(0, 16) : "");

  return (
    <div className="ink">
      <div className="ops-title-row ink-title">
        <h1>Drive log intake</h1>
        <span className="ink-honesty">How daily drive logs would arrive · not a live connection to drives</span>
        <label className="ops-btn primary ops-file ink-upload">
          Choose daily file
          <input
            type="file"
            accept=".csv,text/csv"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) onFile(f);
              e.target.value = "";
            }}
          />
        </label>
      </div>
      {(busy || err) && (
        <div className="ink-status">
          {busy && <span className="ops-count">{busy}</span>}
          {err && <span className="ops-error">{err}</span>}
        </div>
      )}

      {!res && (
        <section className="ops-card ink-empty">
          <h2>No file loaded</h2>
          <p className="ops-note">Choose one daily health file in the Backblaze daily format, one row per drive.</p>
        </section>
      )}

      {res && !res.accepted && (
        <section className="ops-card">
          <h2>File not accepted · {res.filename}</h2>
          <ul className="ops-list">
            {(res.errors || []).map((e) => (
              <li key={e}>{plainColumns(e)}</li>
            ))}
          </ul>
        </section>
      )}

      {res && res.accepted && (
        <>
          <section className="ops-card ink-file">
            <div className="ink-file-main">
              <span className="ink-file-name mono">{res.filename}</span>
              <span className={`ops-tag ${res.recorded_backblaze_day ? "done" : "watching"}`}>
                {res.recorded_backblaze_day ? "Recorded Backblaze day" : "Uploaded file"}
              </span>
              <span className="ops-tag done">Accepted</span>
            </div>
            <div className="ink-file-meta">
              <span>Date <b>{res.date ? longDate(res.date) : "–"}</b></span>
              <span>Drive logs <b className="num">{fmt(res.drive_logs)}</b></span>
              <span>Drives <b className="num">{fmt(res.drives)}</b></span>
              <span>Models <b className="num">{fmt(res.models)}</b></span>
              <span>Sites <b className="num">{fmt(sites.length)}</b></span>
              <span>
                Prior daily history{" "}
                <b className="num">
                  {res.history ? `${res.history.prior_days_on_disk} of ${res.history.required_days} days` : "–"}
                </b>
              </span>
              <span>Received <b>{received(res.received_at)}</b></span>
            </div>
          </section>

          <div className="ink-mid">
            <section className="ops-card ink-fleet">
              <div className="ops-card-head">
                <h2>Fleet by site</h2>
                <span className="ink-legend">
                  <i className="ink-swatch logs" /> Drive logs
                  {scored && (
                    <>
                      <i className="ink-swatch risk" /> At risk
                    </>
                  )}
                </span>
              </div>
              <div className="ink-sites">
                {sites.map((s) => {
                  const at = s.at_risk;
                  return (
                    <div key={s.site} className="ink-site">
                      <div className="ink-site-head">
                        <span className="ink-site-name">{s.site === "unplaced" ? "Unplaced" : s.site}</span>
                        <span className="ink-site-share num">
                          {res.drive_logs ? `${((s.drive_logs / res.drive_logs) * 100).toFixed(1)}%` : ""}
                        </span>
                      </div>
                      <div className="ink-site-logs num">{fmt(s.drive_logs)}</div>
                      <div className="ink-site-logs-label">drive logs</div>
                      <div className="ink-bar" title="Drive logs">
                        <span className="ink-bar-logs" style={{ width: `${(s.drive_logs / maxLogs) * 100}%` }} />
                      </div>
                      {scored && at !== undefined && (
                        <div className="ink-bar risk" title="At risk">
                          <span className="ink-bar-risk" style={{ width: `${Math.max((at / maxAtRisk) * 100, at ? 1.5 : 0)}%` }} />
                        </div>
                      )}
                      {scored ? (
                        <div className="ink-site-risk">
                          <span>
                            At risk <b className="num">{fmt(at)}</b>
                          </span>
                          <span className="num">
                            {at !== undefined && s.drive_logs ? `${((at / s.drive_logs) * 100).toFixed(2)}%` : ""}
                          </span>
                        </div>
                      ) : (
                        <div className="ink-site-risk muted">Not scored</div>
                      )}
                    </div>
                  );
                })}
                {sites.length === 0 && <div className="ops-none">No site column in this file</div>}
              </div>
            </section>

            <div className="ink-side">
              <section className="ops-card">
                <div className="ops-card-head">
                  <h2>Checks</h2>
                  <span className="ops-count num">{fmt(res.mapped_rows)} rows mapped</span>
                </div>
                <div className="ink-checks">
                  {Object.entries(res.coverage || {}).map(([c, v]) => (
                    <div key={c} className="ink-check">
                      <span className="ink-check-name">{SMART_SHORT[c] ?? c}</span>
                      <span className="ink-check-track">
                        <span style={{ width: `${v * 100}%` }} />
                      </span>
                      <span className="num ink-check-val">{(v * 100).toFixed(1)}%</span>
                    </div>
                  ))}
                </div>
                {(res.warnings || []).length > 0 && (
                  <ul className="ops-list">
                    {res.warnings!.map((w) => (
                      <li key={w}>{plainColumns(w)}</li>
                    ))}
                  </ul>
                )}
              </section>

              <section className="ops-card">
                <div className="ops-card-head">
                  <h2>Scoring</h2>
                  <span className={`ops-tag ${scored ? "done" : sc?.status === "running" || sc?.status === "ready" ? "watching" : "pending"}`}>
                    {scored ? "Scored" : sc?.status === "running" || sc?.status === "ready" ? "Scoring" : "Not scored"}
                  </span>
                </div>
                {scored && (
                  <>
                    <div className="ink-score">
                      <div>
                        <div className="l">Scored drives</div>
                        <div className="v num">{fmt(sc?.scored_drives)}</div>
                      </div>
                      <div>
                        <div className="l">At risk</div>
                        <div className="v num">{fmt(sc?.at_risk)}</div>
                      </div>
                      <div>
                        <div className="l">Not scored</div>
                        <div className="v num">{fmt(sc?.not_scored_drives)}</div>
                      </div>
                    </div>
                    <p className="ink-small">
                      {sc?.scoring_notice
                        || (sc?.mode === "synthetic_demo"
                          ? "Simulation scores from the SMART heuristic. These are not frozen-model scores."
                          : `Scorer: ${sc?.scorer || "frozen model"}.`)}
                      {sc?.mode === "synthetic_demo" && sc?.scoring_notice ? " These are not frozen-model scores." : ""}
                      {sc?.recorded_check &&
                        (sc.recorded_check.correlation != null
                          ? ` Compared with ${fmt(sc.recorded_check.matched_drives)} recorded drives (correlation ${sc.recorded_check.correlation.toFixed(3)}, median absolute difference ${(sc.recorded_check.median_abs_difference ?? 0).toFixed(4)}).`
                          : sc.recorded_check.same
                            ? ` Matches the recorded replay scores for all ${fmt(sc.recorded_check.recorded_drives)} drives.`
                            : " Differs from the recorded replay scores.")}
                    </p>
                    {res.date && (
                      <button className="ops-linkbtn" onClick={() => navigate("/operations", res.date, { source: "daily_upload" })}>
                        Open {longDate(res.date)} in Operations ›
                      </button>
                    )}
                  </>
                )}
                {sc && (sc.status === "not_scored" || sc.status === "failed") && (
                  <p className="ink-small">{sc.scoring_notice || sc.reason}</p>
                )}
                {sc && (sc.status === "running" || sc.status === "ready") && <p className="ink-small">Scoring…</p>}
              </section>
            </div>
          </div>

          <div className="ink-bottom">
            <section className="ops-card">
              <div className="ops-card-head">
                <h2>Imported drive logs</h2>
                <span className="ops-count num">
                  {logs ? `${logs.scored ? "Highest failure risk" : "First rows"} · ${logs.rows.length} of ${fmt(logs.total)}` : ""}
                </span>
              </div>
              {logs && (
                <table className="ops-table ink-logs">
                  <thead>
                    <tr>
                      <th>Drive</th>
                      <th>Site</th>
                      <th className="r">Reallocated sectors</th>
                      <th className="r">Pending sectors</th>
                      <th className="r">Power-on hours</th>
                      {logs.scored && <th className="r">Failure risk</th>}
                    </tr>
                  </thead>
                  <tbody>
                    {logs.rows.map((r, i) => (
                      <tr key={i}>
                        <td className="mono">{r.drive_id}</td>
                        <td>{(r.datacenter as string) ?? "–"}</td>
                        <td className="r num">{fmt(r.smart_5_raw as number | null)}</td>
                        <td className="r num">{fmt(r.smart_197_raw as number | null)}</td>
                        <td className="r num">{fmt(r.smart_9_raw as number | null)}</td>
                        {logs.scored && <td className="r num">{risk6(r.p_fail as number | null)}</td>}
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </section>

            <section className="ops-card">
              <div className="ops-card-head">
                <h2>Recent imports</h2>
                {hiddenCount > 0 && (
                  <button className="ops-linkbtn" onClick={() => setShowHidden((v) => !v)}>
                    {showHidden ? "Hide rejected uploads" : `${hiddenCount} rejected uploads hidden`}
                  </button>
                )}
              </div>
              <table className="ops-table">
                <thead>
                  <tr>
                    <th>Received</th>
                    <th>File</th>
                    <th className="r">Drive logs</th>
                    <th>Scoring</th>
                  </tr>
                </thead>
                <tbody>
                  {importsToShow.slice(0, 6).map((r) => (
                    <tr
                      key={r.id}
                      className={`clickable${r.id === res.id ? " selected" : ""}`}
                      onClick={() => intakeApi.get(r.id!).then(setRes)}
                    >
                      <td className="nowrap">{received(r.received_at).slice(11)}</td>
                      <td>{r.filename}</td>
                      <td className="r num">{r.accepted ? fmt(r.drive_logs) : "–"}</td>
                      <td>{r.accepted ? (SCORE_STATUS[r.scoring_status ?? ""] ?? "–") : "Not accepted"}</td>
                    </tr>
                  ))}
                  {importsToShow.length === 0 && (
                    <tr>
                      <td colSpan={4} className="ops-empty">
                        None
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </section>
          </div>
        </>
      )}
    </div>
  );
}

function plainColumns(text: string): string {
  return text.replace(/smart_\d+_raw/g, (c) => SMART_SHORT[c] ?? c).replace(/\b(serial_number|capacity_bytes)\b/g, (c) =>
    c === "serial_number" ? "serial number" : "capacity",
  );
}

const SMART_SHORT: Record<string, string> = {
  smart_5_raw: "Reallocated sectors",
  smart_196_raw: "Reallocation events",
  smart_197_raw: "Pending sectors",
  smart_198_raw: "Offline uncorrectable",
  smart_187_raw: "Reported uncorrectable",
  smart_188_raw: "Command timeouts",
  smart_7_raw: "Seek errors",
  smart_9_raw: "Power-on hours",
  smart_194_raw: "Temperature",
  smart_199_raw: "CRC errors",
};

const SCORE_STATUS: Record<string, string> = {
  done: "Scored",
  ready: "Ready",
  running: "Scoring",
  not_scored: "Not scored",
  failed: "Failed",
};
