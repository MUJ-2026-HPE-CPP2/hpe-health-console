import { useCallback, useEffect, useMemo, useState } from "react";
import "./operator.css";
import { FleetHeatmap } from "./FleetHeatmap";
import {
  DayData,
  DailyAction,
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

const NAV = [
  { key: "operations", label: "Operations", path: "/operations" },
  { key: "logs", label: "Drive logs", path: "/operations/logs" },
  { key: "actions", label: "Actions", path: "/operations/actions" },
  { key: "approvals", label: "Approvals", path: "/operations/approvals" },
  { key: "sites", label: "Sites", path: "/operations/sites" },
  { key: "history", label: "History", path: "/operations/history" },
];

function parseRoute() {
  const routeText = window.location.hash.replace(/^#/, "") || "/operations";
  const [routePath, routeQuery = ""] = routeText.split("?");
  const p = routePath.replace(/\/+$/, "") || "/operations";
  const q = new URLSearchParams(routeQuery || window.location.search.replace(/^\?/, ""));
  const m = p.match(/^\/operations\/drives\/(.+)$/);
  let page = "operations";
  if (m) page = "drive";
  else if (p === "/operations/logs") page = "logs";
  else if (p === "/operations/actions") page = "actions";
  else if (p === "/operations/approvals") page = "approvals";
  else if (p === "/operations/sites") page = "sites";
  else if (p === "/operations/history") page = "history";
  else if (p === "/operations/intake") page = "intake";
  return { page, drive: m ? decodeURIComponent(m[1]) : null, query: q };
}

export default function OperatorApp() {
  const [meta, setMeta] = useState<Meta | null>(null);
  const [route, setRoute] = useState(parseRoute);
  const [date, setDate] = useState<string | null>(route.query.get("date"));
  const [day, setDay] = useState<DayData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [dailyImports, setDailyImports] = useState<(Partial<ImportResult> & { scoring_status?: string })[]>([]);
  const refreshDailyImports = useCallback(() => { intakeApi.list().then(setDailyImports).catch(() => undefined); }, []);
  const availableDates = useMemo(() => Array.from(new Set([...(meta?.dates ?? []), ...dailyImports.filter((r) => r.accepted && r.date).map((r) => r.date as string)])).sort(), [meta, dailyImports]);
  const hasUploadedDate = !!date && dailyImports.some((r) => r.accepted && r.date === date);
  const showUploadedDate = !!date && !!meta && route.query.get("view") !== "replay" && (hasUploadedDate || !meta.dates.includes(date));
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
    };
    window.addEventListener("popstate", onPop);
    window.addEventListener("hashchange", onPop);
    document.title = "Drive Health · Daily Upload Console";
    return () => { window.removeEventListener("popstate", onPop); window.removeEventListener("hashchange", onPop); };
  }, []);

  useEffect(() => {
    refreshDailyImports();
    const onDailyUpload = () => refreshDailyImports();
    window.addEventListener("daily-upload-updated", onDailyUpload);
    return () => window.removeEventListener("daily-upload-updated", onDailyUpload);
  }, [refreshDailyImports]);

  useEffect(() => {
    ops
      .meta()
      .then((m) => {
        setMeta(m);
        setDate((d) => d || m.default_date);
      })
      .catch(() => setError("The replay could not be loaded."));
  }, []);

  useEffect(() => {
    if (!date || !meta) return;
    if (!meta.dates.includes(date)) { setDay(null); return; }
    let live = true;
    ops
      .day(date)
      .then((d) => live && setDay(d))
      .catch(() => live && setError("This day could not be loaded."));
    return () => {
      live = false;
    };
  }, [date, meta]);

  const navigate = useCallback(
    (path: string, d?: string | null, extra?: Record<string, string>) => {
      const q = new URLSearchParams();
      const dd = d === undefined ? date : d;
      if (dd) q.set("date", dd);
      for (const [k, v] of Object.entries(extra || {})) if (v) q.set(k, v);
      const url = `${path}${q.toString() ? `?${q}` : ""}`;
      window.history.pushState({}, "", `${window.location.pathname}#${url}`);
      setRoute(parseRoute());
      window.scrollTo(0, 0);
    },
    [date],
  );

  const changeDate = (d: string) => {
    setDate(d);
    const current = window.location.hash.replace(/^#/, "") || "/operations";
    const [path, query = ""] = current.split("?");
    const q = new URLSearchParams(query);
    q.set("date", d);
    if (!meta?.dates.includes(d)) q.delete("view");
    window.history.replaceState({}, "", `${window.location.pathname}#${path}?${q}`);
    setRoute(parseRoute());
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

  const openDrive = (id: string) => navigate(`/operations/drives/${encodeURIComponent(id)}`);

  const pendingOpen = day
    ? day.approvals.filter((a) => !decisions[`${day.date}|${a.drive_id}`]).length
    : 0;

  const idx = date ? availableDates.indexOf(date) : -1;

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
          <span className="ops-replay">Recorded replay + daily uploads</span>
          {meta && date && (
            <div className="ops-date">
              <button
                aria-label="Previous day"
                disabled={idx <= 0}
                onClick={() => changeDate(availableDates[idx - 1])}
              >
                ‹
              </button>
              <label>
                <span>{longDate(date)}</span>
                <input
                  type="date"
                  aria-label="Day"
                  value={date}
                  min={availableDates[0]}
                  max={availableDates[availableDates.length - 1]}
                  onChange={(e) => {
                    if (availableDates.includes(e.target.value)) changeDate(e.target.value);
                  }}
                />
              </label>
              <button
                aria-label="Next day"
                disabled={idx < 0 || idx >= availableDates.length - 1}
                onClick={() => changeDate(availableDates[idx + 1])}
              >
                ›
              </button>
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
          <a
            href="/operations/intake"
            className={`ops-nav-item${route.page === "intake" ? " active" : ""}`}
            onClick={(e) => {
              e.preventDefault();
              navigate("/operations/intake");
            }}
          >
            <span className="ops-dot" />
            <span>Drive log intake</span>
          </a>
          <div className="ops-nav-foot">
            <a href="/">Workflow canvas</a>
          </div>
        </nav>
        <main className="ops-main">
          {error && <div className="ops-card">{error}</div>}
          {!error && (!date || !meta || (!showUploadedDate && meta.dates.includes(date) && !day)) && <div className="ops-loading">Loading…</div>}
          {!error && showUploadedDate && route.page !== "intake" && <UploadedDay date={date} imports={dailyImports} navigate={navigate} page={route.page} driveId={route.drive} replayDates={meta?.dates ?? []} />}
          {!error && !showUploadedDate && day && date && meta && route.page === "operations" && (
            <Operations day={day} openDrive={openDrive} navigate={navigate} decisions={decisions} decide={decide} />
          )}
          {!error && !showUploadedDate && day && date && meta && route.page === "logs" && (
            <DriveLogs date={date} meta={meta} openDrive={openDrive} initial={route.query} />
          )}
          {!error && !showUploadedDate && day && date && route.page === "actions" && (
            <Actions day={day} openDrive={openDrive} decisions={decisions} />
          )}
          {!error && !showUploadedDate && day && date && route.page === "approvals" && (
            <Approvals day={day} openDrive={openDrive} decisions={decisions} decide={decide} />
          )}
          {!error && !showUploadedDate && day && date && route.page === "sites" && (
            <Sites day={day} navigate={navigate} openDrive={openDrive} />
          )}
          {!error && !showUploadedDate && day && date && meta && route.page === "history" && (
            <History selected={date} navigate={navigate} meta={meta} uploads={dailyImports} />
          )}
          {!error && !showUploadedDate && date && route.page === "drive" && route.drive && (
            <DrivePage id={route.drive} date={date} navigate={navigate} decisions={decisions} decide={decide} />
          )}
          {!error && !showUploadedDate && hasUploadedDate && date && (
            <div className="ops-note">
              A daily upload also exists for this date.
              <button className="ops-linkbtn" onClick={() => navigate("/operations", date, { view: "upload" })}>Open uploaded daily file</button>
            </div>
          )}
          {!error && route.page === "intake" && <Intake navigate={navigate} />}
        </main>
      </div>
    </div>
  );
}

type Nav = (path: string, d?: string | null, extra?: Record<string, string>) => void;

function StatusTag({ status, action }: { status: string; action: string }) {
  let cls = "done";
  if (status === "Pending") cls = "pending";
  else if (status === "Watching") cls = "watching";
  else if (action === "Stop writes") cls = "done-stop";
  else if (status === "Declined") cls = "declined";
  return <span className={`ops-tag ${cls}`}>{status}</span>;
}

function effectiveStatus(r: QueueRow, date: string, decisions: Decisions): string {
  if (r.status !== "Pending") return r.status;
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
  { key: "pending", label: "Pending", match: (r) => r.kind === "review_requested" },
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
  // Overview: pending first, then protective actions, then watches, so every kind is visible.
  const rows =
    chip === "all"
      ? [
          ...filtered.filter((r) => r.kind === "review_requested"),
          ...filtered.filter((r) => ["drain", "migrate", "cordon"].includes(r.kind)).slice(0, 6),
          ...filtered.filter((r) => r.kind === "warn").slice(0, 2),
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
}: {
  date: string;
  meta: Meta;
  openDrive: (id: string) => void;
  initial: URLSearchParams;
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
      ops.logs(date, { q, site, risk, sort, page, size }).then((d) => live && setData(d));
    }, 150);
    return () => {
      live = false;
      clearTimeout(t);
    };
  }, [date, q, site, risk, sort, page]);
  const sites = meta.sites.filter((s) => s !== "unplaced").concat(meta.sites.includes("unplaced") ? ["unplaced"] : []);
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

function Sites({ day, navigate, openDrive }: { day: DayData; navigate: Nav; openDrive: (id: string) => void }) {
  const sites = day.sites.filter((s) => s.at_risk > 0 || s.site !== "unplaced");
  const max = Math.max(1, ...sites.map((s) => s.at_risk));
  const total = sites.reduce((a, s) => a + s.at_risk, 0);
  return (
    <>
      <div className="ops-title-row">
        <h1>Sites</h1>
        <span className="ops-day-label">{weekdayDate(day.date)}</span>
      </div>
      <FleetHeatmap date={day.date} openDrive={openDrive} />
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

function History({ selected, navigate, meta, uploads }: { selected: string; navigate: Nav; meta: Meta; uploads: (Partial<ImportResult> & { scoring_status?: string })[] }) {
  const [days, setDays] = useState<HistoryDay[] | null>(null);
  const historyDates = [...meta.dates, ...uploads.filter((u) => u.accepted && u.date).map((u) => u.date as string)].sort();
  const [qs, setQs] = useState<Record<string, number> | null>(null);
  useEffect(() => {
    ops.history().then((h) => {
      setDays(h.days);
      setQs(h.quarter_summary);
    });
  }, []);
  return (
    <>
      <div className="ops-title-row">
        <h1>History</h1>
        <span className="ops-day-label">
          {longDate(historyDates[0])} – {longDate(historyDates[historyDates.length - 1])}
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
                key={d.date}
                className={`clickable${d.date === selected ? " selected" : ""}`}
                onClick={() => navigate("/operations", d.date)}
              >
                <td className="strong">{longDate(d.date)}</td>
                <td className="r num">{fmt(d.drive_logs)}</td>
                <td className="r num">{fmt(d.at_risk)}</td>
                <td className="r num">{fmt(d.actions)}</td>
                <td className="r num">{fmt(d.pending_approval)}</td>
                <td className="r num">{fmt(d.queued_tomorrow)}</td>
                <td className="r num">{fmt(d.failures)}</td>
                <td className="r num green">{fmt(d.prevented)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>

      <section className="ops-card">
        <h2>Uploaded daily files</h2>
        <table className="ops-table">
          <thead><tr><th>Date</th><th>File</th><th className="r">Drive logs</th><th>Scoring</th></tr></thead>
          <tbody>
            {uploads.filter((u) => u.accepted && u.date).map((u) => (
              <tr key={u.id} className={`clickable${u.date === selected ? " selected" : ""}`} onClick={() => navigate("/operations", u.date)}>
                <td className="strong">{longDate(u.date as string)}</td>
                <td>{u.filename}</td>
                <td className="r num">{fmt(u.drive_logs)}</td>
                <td>{SCORE_STATUS[u.scoring_status ?? ""] ?? "Uploaded"}</td>
              </tr>
            ))}
            {uploads.filter((u) => u.accepted && u.date).length === 0 && <tr><td colSpan={4} className="ops-empty">No daily uploads yet</td></tr>}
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
        const last = l.find((r) => r.accepted && r.recorded_backblaze_day);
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
        if (r.scoring?.status !== "running") { refreshList(); window.dispatchEvent(new Event("daily-upload-updated")); }
      });
    }, 1500);
    return () => clearInterval(t);
  }, [res]);

  const retryScore = async () => {
    if (!res?.id) return;
    setErr(null);
    setBusy("Checking history and feature references…");
    try {
      await intakeApi.score(res.id);
      setRes(await intakeApi.get(res.id));
      refreshList();
      window.dispatchEvent(new Event("daily-upload-updated"));
    } catch (e) {
      setErr(String(e));
    } finally {
      setBusy(null);
    }
  };

  const onFile = async (file: File) => {
    setErr(null);
    setBusy("Checking file…");
    setLogs(null);
    try {
      const r = await uploadDaily(file);
      const full = r.accepted ? await intakeApi.get(r.id) : r;
      setRes(full);
      refreshList();
      window.dispatchEvent(new Event("daily-upload-updated"));
      if (full.accepted && full.scoring?.status === "ready") {
        setBusy("Scoring…");
        await intakeApi.score(full.id);
        setRes(await intakeApi.get(full.id));
      }
    } catch (e) {
      setErr(String(e));
    } finally {
      window.dispatchEvent(new Event("daily-upload-updated"));
      setBusy(null);
    }
  };

  const sc = res?.scoring;
  const scored = sc?.status === "done";
  const sites = res?.site_breakdown ?? (res?.sites || []).map((s) => ({ ...s }) as { site: string; drive_logs: number; scored?: number; at_risk?: number });
  const maxLogs = Math.max(1, ...sites.map((s) => s.drive_logs));
  const maxAtRisk = Math.max(1, ...sites.map((s) => s.at_risk ?? 0));
  const shownImports = list.filter((r) => r.accepted && r.recorded_backblaze_day);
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
                      Frozen model, using the prepared feature history on disk
                      {res.history ? ` with the prior ${res.history.required_days} days` : ""}.
                      {sc?.recorded_check &&
                        (sc.recorded_check.same
                          ? ` Matches the recorded replay scores for all ${fmt(sc.recorded_check.recorded_drives)} drives.`
                          : " Differs from the recorded replay scores.")}
                    </p>
                    {sc?.recorded_day && res.date && (
                      <button className="ops-linkbtn" onClick={() => navigate("/operations", res.date)}>
                        Open {longDate(res.date)} in Operations ›
                      </button>
                    )}
                  </>
                )}
                {sc && (sc.status === "not_scored" || sc.status === "failed") && <p className="ink-small">{sc.reason}</p>}
                {sc && (sc.status === "running" || sc.status === "ready") && <p className="ink-small">Scoring…</p>}
                {sc?.agent && <p className="ink-small">Agent: {sc.agent.status}{sc.agent.reason ? ` · ${sc.agent.reason}` : ""}</p>}
                {sc?.agent?.status === "failed" && (
                  <button className="ops-btn" onClick={retryScore} disabled={!!busy}>Retry agent stage</button>
                )}
                {sc && (sc.status === "not_scored" || sc.status === "failed") && (
                  <button className="ops-btn" onClick={retryScore} disabled={!!busy}>Retry scoring</button>
                )}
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
                    {showHidden ? "Hide test uploads" : `${hiddenCount} test uploads hidden`}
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


function UploadedDay({ date, imports, navigate, page, driveId, replayDates }: {
  date: string;
  imports: (Partial<ImportResult> & { scoring_status?: string })[];
  navigate: Nav;
  page: string;
  driveId: string | null;
  replayDates: string[];
}) {
  const [record, setRecord] = useState<ImportResult | null>(null);
  const [actions, setActions] = useState<DailyAction[]>([]);
  const [logs, setLogs] = useState<{ total: number; rows: Record<string, string | number | null>[]; scored: boolean } | null>(null);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [retrying, setRetrying] = useState(false);
  const [refreshKey, setRefreshKey] = useState(0);

  useEffect(() => {
    const match = imports.find((r) => r.accepted && r.date === date && r.id);
    if (!match?.id) { setRecord(null); return; }
    intakeApi.get(match.id).then(setRecord).catch(() => setRecord(null));
  }, [date, imports]);

  useEffect(() => {
    if (!record?.id) return;
    intakeApi.actions(record.id).then((payload) => setActions(payload.actions ?? [])).catch(() => setActions([]));
    if (page === "logs") intakeApi.logs(record.id, 1, 200).then(setLogs).catch(() => setLogs(null));
    if (page === "drive" && driveId) intakeApi.logs(record.id, 1, 1, driveId).then(setLogs).catch(() => setLogs(null));
  }, [record?.id, record?.scoring?.status, page, driveId, refreshKey]);

  useEffect(() => {
    if (!record?.id || record.scoring?.status !== "running") return;
    const timer = window.setInterval(() => {
      intakeApi.get(record.id!).then(setRecord).catch(() => undefined);
    }, 1500);
    return () => window.clearInterval(timer);
  }, [record?.id, record?.scoring?.status]);

  const retryScore = async () => {
    if (!record?.id) return;
    setRetrying(true);
    try {
      await intakeApi.score(record.id);
      setRecord(await intakeApi.get(record.id));
    } catch (e) {
      setActionError(String(e));
    } finally {
      setRetrying(false);
    }
  };

  const score = record?.scoring;
  const sites = record?.site_breakdown ?? (record?.sites || []);
  const pending = actions.filter((a) => a.status === "pending_approval");
  const runDecision = async (action: DailyAction, approve: boolean) => {
    if (!record?.id) return;
    setBusyAction(action.action_id);
    setActionError(null);
    try {
      await intakeApi.decideAction(record.id, action.action_id, approve);
      setRefreshKey((v) => v + 1);
    } catch (e) {
      setActionError(String(e));
    } finally {
      setBusyAction(null);
    }
  };
  const actionRows = (rows: DailyAction[]) => (
    <table className="ops-table">
      <thead><tr><th>Drive</th><th>Site</th><th className="r">Failure risk</th><th>Recommendation</th><th>Status</th></tr></thead>
      <tbody>
        {rows.map((a) => (
          <tr key={a.action_id}>
            <td><button className="ops-linkbtn mono" onClick={() => navigate(`/operations/drives/${encodeURIComponent(a.drive_id)}`, date)}>{a.drive_id}</button></td>
            <td>{a.site ?? "–"}</td>
            <td className="r num">{risk6(a.risk)}</td>
            <td className="strong">{a.action}</td>
            <td>{a.status === "pending_approval" ? "Pending approval" : a.status === "simulated" ? "Simulated" : a.status === "blocked" ? "Blocked by guardrail" : a.status === "awaiting_prior_approval" ? "Held until prior approval" : a.status}</td>
          </tr>
        ))}
        {rows.length === 0 && <tr><td colSpan={5} className="ops-empty">No actions for this date</td></tr>}
      </tbody>
    </table>
  );

  return (
    <>
      <div className="ops-title-row">
        <h1>{page === "approvals" ? "Approvals" : page === "actions" ? "Actions" : page === "sites" ? "Sites" : page === "logs" ? "Drive logs" : page === "history" ? "History" : "Daily upload"} · {longDate(date)}</h1>
        <span className="ops-day-label">Uploaded drive-log date · simulation only</span>
        {replayDates.includes(date) && <button className="ops-linkbtn" onClick={() => navigate("/operations", date, { view: "replay" })}>Open recorded Q3 replay</button>}
      </div>
      {!record && <div className="ops-loading">Loading uploaded file…</div>}
      {record && <>
        <section className="ops-card ink-file">
          <div className="ink-file-main">
            <span className="ink-file-name mono">{record.filename}</span>
            <span className="ops-tag done">Accepted</span>
            <span className={`ops-tag ${score?.status === "done" ? "done" : "watching"}`}>{SCORE_STATUS[score?.status ?? ""] ?? "Awaiting score"}</span>
          </div>
          <div className="ink-file-meta">
            <span>Drive logs <b className="num">{fmt(record.drive_logs)}</b></span>
            <span>Drives <b className="num">{fmt(record.drives)}</b></span>
            <span>Sites <b className="num">{fmt(record.sites?.length)}</b></span>
            <span>Prior history <b className="num">{record.history ? record.history.prior_days_on_disk + " / " + record.history.required_days + " days" : "–"}</b></span>
            <span>Received <b>{record.received_at?.replace("T", " ").slice(0, 16) ?? "–"}</b></span>
          </div>
        </section>

        {score?.agent?.status === "failed" && <div className="ops-error">Agent decision stage failed: {score.agent.reason ?? "Unknown error"}</div>}
        {actionError && <div className="ops-error">{actionError}</div>}
        {(score?.status === "failed" || score?.agent?.status === "failed") && (
          <button className="ops-btn" disabled={retrying} onClick={retryScore}>
            {retrying ? "Retrying…" : "Retry scoring and agent"}
          </button>
        )}

        {page === "operations" && <>
          <div className="ops-kpis ops-kpis-4">
            <div className="ops-kpi"><div className="l">Drive logs</div><div className="v num">{fmt(record.drive_logs)}</div><div className="n">Uploaded for this date</div></div>
            <div className="ops-kpi"><div className="l">Scored drives</div><div className="v num">{fmt(score?.scored_drives)}</div><div className="n">Frozen model output</div></div>
            <div className="ops-kpi"><div className="l">At risk</div><div className="v num">{fmt(score?.at_risk)}</div><div className="n">Scored drives only</div></div>
            <div className="ops-kpi"><div className="l">Pending approval</div><div className="v num">{fmt(pending.length)}</div><div className="n">Agent decisions awaiting operator</div></div>
          </div>
          <section className="ops-card">
            <div className="ops-card-head"><h2>Agent recommendations</h2><span className="ops-count">{actions.length} decisions</span></div>
            {actionRows(actions)}
          </section>
        </>}

        {page === "actions" && <section className="ops-card">
          <div className="ops-card-head"><h2>Daily agent actions</h2><span className="ops-count">Frozen model · MAPE-K · simulated</span></div>
          {actionRows(actions)}
          {actions.filter((a) => a.status === "blocked").map((a) => (
            <p className="ops-note" key={a.action_id}>
              {a.drive_id}: {(a.guardrails?.violations ?? []).map((v) => v.message).join("; ") || "Blocked by a hard guardrail."}
            </p>
          ))}
          <p className="ops-note">No real drive writes, migration, or retirement operations are performed.</p>
        </section>}

        {page === "approvals" && <>
          {actionError && <div className="ops-error">{actionError}</div>}
          <section className="ops-card">
            <div className="ops-card-head"><h2>Awaiting approval</h2><span className="ops-count">{pending.length} pending</span></div>
            {pending.map((a) => (
              <div className="ops-approval" key={a.action_id}>
                <div className="ops-drive-link">{a.drive_id}</div>
                <div className="ops-sub">{a.site ?? "Site unavailable"} · {a.action}</div>
                <dl className="ops-kv">
                  <dt>Failure risk</dt><dd className="num strong">{risk6(a.risk)}</dd>
                  <dt>Feature confidence</dt><dd className="num">{(a.feature_confidence * 100).toFixed(1)}%</dd>
                  <dt>Feature maturity</dt><dd>{a.feature_maturity}</dd>
                  <dt>Reason</dt><dd>{a.rationale ?? "Agent action requires operator review."}</dd>
                </dl>
                <div className="ops-btns">
                  <button className="ops-btn primary" disabled={busyAction === a.action_id} onClick={() => runDecision(a, true)}>{busyAction === a.action_id ? "Saving…" : "Approve (simulated)"}</button>
                  <button className="ops-btn" disabled={busyAction === a.action_id} onClick={() => runDecision(a, false)}>Decline</button>
                </div>
              </div>
            ))}
            {pending.length === 0 && <div className="ops-none">No daily actions are awaiting approval.</div>}
            {actions.filter((a) => a.status === "awaiting_prior_approval").map((a) => (
              <div className="ops-note" key={a.action_id}>
                {a.drive_id} is held while an earlier action is awaiting approval.
                {a.previous_action_date && (
                  <button className="ops-linkbtn" onClick={() => navigate("/operations/approvals", a.previous_action_date)}>
                    Review {longDate(a.previous_action_date)} approval
                  </button>
                )}
              </div>
            ))}
          </section>
          <section className="ops-card"><h2>Other decisions</h2>{actionRows(actions.filter((a) => a.status !== "pending_approval"))}</section>
        </>}

        {page === "sites" && <section className="ops-card">
          <h2>Sites in uploaded fleet</h2>
          <table className="ops-table">
            <thead><tr><th>Site</th><th className="r">Drive logs</th><th className="r">At risk</th><th className="r">Agent actions</th></tr></thead>
            <tbody>
              {sites.map((site) => (
                <tr key={site.site}>
                  <td>{site.site}</td><td className="r num">{fmt(site.drive_logs)}</td>
                  <td className="r num">{fmt(("at_risk" in site ? site.at_risk : undefined) as number | null | undefined)}</td>
                  <td className="r num">{actions.filter((a) => a.site === site.site).length}</td>
                </tr>
              ))}
              {sites.length === 0 && <tr><td colSpan={4} className="ops-empty">No site metadata in this upload</td></tr>}
            </tbody>
          </table>
        </section>}

        {page === "drive" && <section className="ops-card">
          <div className="ops-card-head"><h2>Uploaded drive details</h2><span className="ops-count">Daily snapshot · {date}</span></div>
          {(() => {
            const normalizedId = (driveId ?? "").trim().toUpperCase();
            const drive = logs?.rows.find((row) => String(row.drive_id ?? "").trim().toUpperCase() === normalizedId);
            const driveActions = actions.filter((action) => action.drive_id.trim().toUpperCase() === normalizedId);
            if (!drive) return <div className="ops-none">Drive {driveId ?? ""} was not found in this uploaded daily file.</div>;
            const smartFields = [
              ["Reallocated sectors", "smart_5_raw"],
              ["Reported uncorrectable", "smart_187_raw"],
              ["Command timeout", "smart_188_raw"],
              ["Pending sectors", "smart_197_raw"],
              ["Offline uncorrectable", "smart_198_raw"],
              ["Seek errors", "smart_7_raw"],
              ["Power-on hours", "smart_9_raw"],
              ["Temperature", "smart_194_raw"],
              ["UDMA CRC errors", "smart_199_raw"],
              ["Reallocation events", "smart_196_raw"],
            ] as const;
            return <>
              <div className="ops-kpis ops-kpis-4">
                <div className="ops-kpi"><div className="l">Failure risk</div><div className="v num">{risk6(drive.p_fail as number | null)}</div><div className="n">Frozen model output</div></div>
                <div className="ops-kpi"><div className="l">Feature confidence</div><div className="v num">{drive.feature_confidence == null ? "–" : `${(Number(drive.feature_confidence) * 100).toFixed(1)}%`}</div><div className="n">Input reliability</div></div>
                <div className="ops-kpi"><div className="l">Maturity</div><div className="v">{String(drive.feature_maturity ?? "–")}</div><div className="n">History quality</div></div>
                <div className="ops-kpi"><div className="l">Agent actions</div><div className="v num">{driveActions.length}</div><div className="n">Simulation only</div></div>
              </div>
              <dl className="ops-kv">
                <dt>Drive ID</dt><dd className="mono">{String(drive.drive_id)}</dd>
                <dt>Model</dt><dd>{String(drive.drive_model ?? "–")}</dd>
                <dt>Site</dt><dd>{String(drive.datacenter ?? "–")}</dd>
                <dt>Telemetry</dt><dd>{drive.stale_telemetry_flag ? "Stale" : "Current"}</dd>
              </dl>
              <h3>SMART attributes</h3>
              <table className="ops-table"><thead><tr><th>Attribute</th><th className="r">Value</th></tr></thead>
                <tbody>{smartFields.map(([label, key]) => <tr key={key}><td>{label}</td><td className="r num">{fmt(drive[key] as number | null)}</td></tr>)}</tbody>
              </table>
              <h3>Agent decisions</h3>
              {actionRows(driveActions)}
            </>;
          })()}
        </section>}

        {page === "logs" && <section className="ops-card">
          <div className="ops-card-head"><h2>Uploaded drive logs</h2><span className="ops-count">{logs ? `${logs.rows.length} of ${fmt(logs.total)}` : "Loading…"}</span></div>
          {logs && <table className="ops-table">
            <thead><tr><th>Drive</th><th>Site</th><th className="r">Reallocated sectors</th><th className="r">Pending sectors</th><th className="r">Failure risk</th></tr></thead>
            <tbody>{logs.rows.map((r, i) => <tr key={i}><td><button className="ops-linkbtn mono" onClick={() => navigate(`/operations/drives/${encodeURIComponent(String(r.drive_id))}`, date)}>{String(r.drive_id)}</button></td><td>{String(r.datacenter ?? "–")}</td><td className="r num">{fmt(r.smart_5_raw as number | null)}</td><td className="r num">{fmt(r.smart_197_raw as number | null)}</td><td className="r num">{risk6(r.p_fail as number | null)}</td></tr>)}</tbody>
          </table>}
        </section>}

        {page === "history" && <section className="ops-card">
          <h2>Uploaded-date history</h2>
          <table className="ops-table">
            <thead><tr><th>Date</th><th>File</th><th className="r">Drive logs</th><th>Scoring</th></tr></thead>
            <tbody>{imports.filter((u) => u.accepted && u.date).map((u) => <tr key={u.id} className={`clickable${u.date === date ? " selected" : ""}`} onClick={() => navigate("/operations", u.date)}><td>{longDate(u.date as string)}</td><td>{u.filename}</td><td className="r num">{fmt(u.drive_logs)}</td><td>{SCORE_STATUS[u.scoring_status ?? ""] ?? "Uploaded"}</td></tr>)}</tbody>
          </table>
        </section>}

        {!["operations", "actions", "approvals", "sites", "logs", "history"].includes(page) && <section className="ops-card">
          <h2>Daily pipeline status</h2>
          <p className="ops-note">{score?.reason ?? (score?.status === "done" ? "The uploaded date has been scored." : "The upload is stored in daily history. Scoring is not yet available for this date.")}</p>
          <p className="ops-note">Agent action, approval, and drive-level records are shown only when the backend supplies them. Every executor result is simulation-only.</p>
          <button className="ops-btn primary" onClick={() => navigate("/operations/intake")}>Open upload details</button>
        </section>}
      </>}
    </>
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
