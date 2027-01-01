import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import "./agentRun.css";

/** One run of the live fleet through the real agent (`/api/live-sim/runs`).
 *
 * Everything drawn here comes from the server's view of the run. The page keeps no state
 * of its own except which run is open, so a reload or a server restart loses nothing. */

type Rack = { rack: number; vault: string; drives: string[] };
type Meta = { ready: boolean; message?: string; racks?: Rack[] };
type RunRow = { run_id: string; created_at: string; site?: string };
type DriveState = { drive: string; state: string; action: string | null; acted_on: string | null };
type Review = {
  drive: string;
  requested_on: string;
  action: string;
  p_fail: number;
  rules: string[];
};
type RunEvent = {
  date: string;
  kind: string;
  drive: string;
  action: string | null;
  p_fail: number | null;
  lead_days: number | null;
};
type View = {
  run_id: string;
  phase: "running" | "done";
  day: number;
  days: number;
  date: string | null;
  drives: DriveState[];
  reviews: Review[];
  events: RunEvent[];
  results: {
    failures: number;
    prevented: number;
    not_prevented: number;
    failed_while_waiting: number;
    acted_outcome_unknown: number;
    waiting_for_capacity: number;
  } | null;
};

const RUNS = "/api/live-sim/runs";
const PROTECTIVE = ["cordon", "migrate", "drain"];
const RULES: Record<string, string> = {
  OPERATOR_APPROVAL: "Every Move data and Retire drive needs a person",
};

/** Engine state -> slot colour and the words for it. */
const LOOK: Record<string, { look: string; label: string }> = {
  warned: { look: "watch", label: "Being watched" },
  review: { look: "waiting", label: "Waiting for approval" },
  cordon: { look: "acted", label: "Agent acted" },
  migrate: { look: "acted", label: "Agent acted" },
  drain: { look: "acted", label: "Agent acted" },
  false_alarm: { look: "acted", label: "Agent acted" },
  declined: { look: "declined", label: "Action rejected" },
  prevented: { look: "saved", label: "Failed after the agent acted" },
  warned_failure: { look: "lost", label: "Failed unprotected" },
  surprise: { look: "lost", label: "Failed unprotected" },
  late_failure: { look: "lost", label: "Failed unprotected" },
};
const LEGEND = ["warned", "review", "cordon", "declined", "prevented", "surprise"];

function eventText(e: RunEvent): string {
  switch (e.kind) {
    case "warn":
      return "Put on watch";
    case "cordon":
    case "migrate":
    case "drain":
      return `${e.action} carried out`;
    case "review_requested":
      return `Asked to approve: ${e.action}`;
    case "review_approved":
      return `${e.action} approved`;
    case "review_rejected":
      return `${e.action} rejected`;
    case "review_expired":
      return `Failed before anyone answered: ${e.action}`;
    case "prevented":
      return `Drive failed ${e.lead_days} days after ${e.action}`;
    case "false_alarm":
      return `No failure within 30 days of ${e.action}`;
    case "warned_failure":
      return "Drive failed while only on watch";
    case "late_failure":
      return "Drive failed later than the 30-day window";
    case "surprise":
      return "Drive failed with no action taken";
    default:
      return e.kind;
  }
}

async function call<T>(path: string, body?: unknown): Promise<T> {
  const r = await fetch(path, {
    method: body === undefined ? "GET" : "POST",
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!r.ok) {
    const detail = await r
      .json()
      .then((b: { detail?: unknown }) => b.detail)
      .catch(() => null);
    throw new Error(typeof detail === "string" ? detail : `The server answered ${r.status}.`);
  }
  return (await r.json()) as T;
}

const dayText = (iso: string) =>
  new Date(`${iso}T00:00:00Z`).toLocaleDateString("en-GB", {
    day: "numeric",
    month: "short",
    timeZone: "UTC",
  });

function openRunInUrl(id: string) {
  const q = new URLSearchParams(window.location.search);
  q.set("run", id);
  window.history.replaceState({}, "", `${window.location.pathname}?${q}`);
}

export function AgentRun({
  query,
  onStatus,
}: {
  query: URLSearchParams;
  onStatus: (text: string) => void;
}) {
  const [meta, setMeta] = useState<Meta | null>(null);
  const [runs, setRuns] = useState<RunRow[]>([]);
  const [view, setView] = useState<View | null>(null);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [auto, setAuto] = useState(false);
  const [pause, setPause] = useState(true);
  const [wait, setWait] = useState(1500);
  const [operator, setOperator] = useState("operator");
  const working = useRef(false);
  const asked = useRef(query.get("run"));

  useEffect(() => {
    let live = true;
    let timer = 0;
    const pull = () => {
      call<Meta>("/api/live-sim/meta")
        .then((body) => {
          if (!live) return;
          setMeta(body);
          if (!body.ready) timer = window.setTimeout(pull, 1500);
        })
        .catch(() => {
          if (live) timer = window.setTimeout(pull, 2000);
        });
    };
    pull();
    return () => {
      live = false;
      window.clearTimeout(timer);
    };
  }, []);

  /** One request at a time, so a double click cannot send two. */
  const act = useCallback(async (label: string, work: () => Promise<View>) => {
    if (working.current) return;
    working.current = true;
    setBusy(label);
    setError("");
    try {
      const next = await work();
      setView(next);
      openRunInUrl(next.run_id);
    } catch (e) {
      setAuto(false);
      setError(e instanceof Error ? e.message : "The request failed.");
    } finally {
      working.current = false;
      setBusy("");
    }
  }, []);

  const open = useCallback(
    (id: string) => act("Opening the run", () => call<View>(`${RUNS}/${encodeURIComponent(id)}`)),
    [act],
  );

  useEffect(() => {
    if (!meta?.ready) return;
    call<RunRow[]>(RUNS)
      .then((rows) => {
        setRuns(rows);
        const id = asked.current || rows[0]?.run_id;
        if (id) void open(id);
      })
      .catch((e: Error) => setError(e.message));
  }, [meta?.ready, open]);

  const start = () => {
    setAuto(false);
    void act("Starting a run", async () => {
      const next = await call<View>(RUNS, {});
      setRuns(await call<RunRow[]>(RUNS));
      return next;
    });
  };

  const step = useCallback(() => {
    if (!view || view.phase === "done") return;
    const day = view.day + 1;
    void act(`Scoring day ${day} and running the agent`, () =>
      call<View>(`${RUNS}/${view.run_id}/step`, { day }),
    );
  }, [act, view]);

  const decide = (r: Review, approved: boolean) => {
    if (!view) return;
    void act(approved ? "Approving" : "Rejecting", () =>
      call<View>(`${RUNS}/${view.run_id}/reviews`, {
        drive: r.drive,
        requested_on: r.requested_on,
        approved,
        operator: operator.trim(),
      }),
    );
  };

  const held = auto && pause && !!view && view.reviews.length > 0;
  useEffect(() => {
    if (!auto || !view || busy) return;
    if (view.phase === "done") {
      setAuto(false);
      return;
    }
    if (held) return;
    // The first day should not wait: nothing is on screen to read yet.
    const id = window.setTimeout(step, view.day === 0 ? 0 : wait);
    return () => window.clearTimeout(id);
  }, [auto, view, busy, held, wait, step]);

  useEffect(() => {
    onStatus(
      view ? `Agent run · day ${view.day} of ${view.days} · simulated fleet` : "Agent run · simulated fleet",
    );
  }, [view, onStatus]);

  const states = useMemo(() => new Map((view?.drives || []).map((d) => [d.drive, d])), [view]);
  const events = useMemo(() => [...(view?.events || [])].reverse(), [view]);
  const actions = events.filter((e) => PROTECTIVE.includes(e.kind)).length;
  const results = view?.results;

  if (!meta?.ready) {
    return <div className="ops-loading">{meta?.message || "Loading the simulated fleet."}</div>;
  }

  return (
    <div className="ls ar">
      <div className="ls-head">
        <div>
          <h1>Agent run</h1>
          <p className="ls-banner">
            Synthetic live logs, simulated fleet, real agent. No action is sent to hardware.
          </p>
        </div>
        <div className="ls-controls">
          <button
            className="ops-btn primary"
            disabled={!view || view.phase === "done" || !!busy || auto}
            onClick={step}
          >
            Next day
          </button>
          <button
            className="ops-btn"
            disabled={!view || view.phase === "done"}
            onClick={() => setAuto((on) => !on)}
          >
            {auto ? "Stop auto-play" : "Auto-play"}
          </button>
          <select
            className="ls-select"
            aria-label="Auto-play speed"
            value={wait}
            onChange={(e) => setWait(Number(e.target.value))}
          >
            <option value={3000}>Slow</option>
            <option value={1500}>Normal</option>
            <option value={400}>Fast</option>
          </select>
          <label className="ar-check">
            <input type="checkbox" checked={pause} onChange={(e) => setPause(e.target.checked)} />
            Pause for approvals
          </label>
          <button className="ops-btn" disabled={!!busy} onClick={start}>
            New run
          </button>
          {runs.length > 0 && (
            <select
              className="ls-select"
              aria-label="Open a run"
              value={view?.run_id || ""}
              disabled={!!busy}
              onChange={(e) => {
                setAuto(false);
                void open(e.target.value);
              }}
            >
              {!view && <option value="">Choose a run</option>}
              {runs.map((r) => (
                <option key={r.run_id} value={r.run_id}>
                  Run {r.run_id.slice(0, 6)}
                </option>
              ))}
            </select>
          )}
        </div>
      </div>

      <p className={error ? "ar-line ops-error" : "ar-line"} role="status">
        {error ||
          (busy && `${busy}…`) ||
          (held && "Auto-play is paused until the waiting actions are answered.") ||
          (view?.phase === "done" && "This run has finished all its days.") ||
          (view
            ? "Each day starts from what the agent already did to the fleet."
            : "Press New run to start. The agent then remembers its actions from day to day.")}
      </p>

      {view && (
        <>
          <div className="ops-kpis">
            <div className="ops-kpi">
              <div className="l">Simulated day</div>
              <div className="v">
                {view.day} of {view.days}
              </div>
              <div className="n">{view.date ? dayText(view.date) : "Not started"}</div>
            </div>
            <div className="ops-kpi">
              <div className="l">Protective actions</div>
              <div className="v">{actions}</div>
              <div className="n">One per drive at most</div>
            </div>
            <div className="ops-kpi">
              <div className="l">Waiting for approval</div>
              <div className={view.reviews.length ? "v amber" : "v"}>{view.reviews.length}</div>
              <div className="n">Move data and Retire drive</div>
            </div>
            <div className="ops-kpi">
              <div className="l">Failures prevented</div>
              <div className="v">
                {results ? `${results.prevented} of ${results.failures}` : "0 of 0"}
              </div>
              <div className="n">Drives that failed so far</div>
            </div>
            <div className="ops-kpi">
              <div className="l">Not prevented</div>
              <div className="v">{results?.not_prevented ?? 0}</div>
              <div className="n">
                {results?.failed_while_waiting ?? 0} failed while waiting for approval
              </div>
            </div>
          </div>

          <section className="ls-fleet">
            <div className="ls-fleet-head">
              <h2>Server fleet</h2>
              <span>Each slot is one drive</span>
            </div>
            <div className="ls-racks">
              {(meta.racks || []).map((rack) => (
                <div key={rack.rack}>
                  <div className="ls-rack-label">
                    <span>rack {String(rack.rack).padStart(2, "0")}</span>
                    <span>vault {rack.vault}</span>
                  </div>
                  <div className="ls-chassis ar-slots">
                    {rack.drives.map((id) => {
                      const s = states.get(id);
                      const look = s && LOOK[s.state];
                      return (
                        <i
                          key={id}
                          className={`ls-slot ar-slot ${look?.look || ""}`}
                          title={
                            look
                              ? `${id} · ${look.label}${s?.action ? ` · ${s.action}` : ""}`
                              : `${id} · No action`
                          }
                        />
                      );
                    })}
                  </div>
                </div>
              ))}
            </div>
            <div className="ls-legend ar-legend">
              <span>
                <i className="ls-slot ar-slot" /> No action
              </span>
              {LEGEND.map((s) => (
                <span key={s}>
                  <i className={`ls-slot ar-slot ${LOOK[s].look}`} /> {LOOK[s].label}
                </span>
              ))}
            </div>
          </section>

          <div className="ar-split">
            <section className="ops-card">
              <div className="ops-card-head">
                <h2>Waiting for your approval</h2>
                <label className="ar-check">
                  Your name
                  <input
                    className="ops-input"
                    value={operator}
                    maxLength={60}
                    onChange={(e) => setOperator(e.target.value)}
                  />
                </label>
              </div>
              {view.reviews.length === 0 ? (
                <p className="ls-empty">
                  Nothing is waiting. Stop writes and Watch are carried out without asking.
                </p>
              ) : (
                <div className="ar-scroll">
                  <table className="ops-table">
                    <thead>
                      <tr>
                        <th>Drive</th>
                        <th>Action</th>
                        <th className="r">Failure risk</th>
                        <th>Asked on</th>
                        <th>Why it stopped</th>
                        <th />
                      </tr>
                    </thead>
                    <tbody>
                      {view.reviews.map((r) => (
                        <tr key={`${r.drive} ${r.requested_on}`}>
                          <td className="mono">{r.drive}</td>
                          <td>{r.action}</td>
                          <td className="r num">{r.p_fail.toFixed(3)}</td>
                          <td className="nowrap">{dayText(r.requested_on)}</td>
                          <td>{r.rules.map((rule) => RULES[rule] || rule).join(", ")}</td>
                          <td>
                            <div className="ar-btns">
                              <button
                                className="ops-btn primary"
                                disabled={!!busy || !operator.trim()}
                                onClick={() => decide(r, true)}
                              >
                                Approve
                              </button>
                              <button
                                className="ops-btn"
                                disabled={!!busy || !operator.trim()}
                                onClick={() => decide(r, false)}
                              >
                                Reject
                              </button>
                            </div>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
              <p className="ls-footnote">
                A drive can fail while its action waits. That counts as not prevented.
              </p>
            </section>

            <section className="ops-card">
              <h2>What happened</h2>
              {events.length === 0 ? (
                <p className="ls-empty">The agent's decisions appear here, newest first.</p>
              ) : (
                <div className="ar-scroll ar-events">
                  <table className="ops-table">
                    <thead>
                      <tr>
                        <th>Date</th>
                        <th>Drive</th>
                        <th>Event</th>
                      </tr>
                    </thead>
                    <tbody>
                      {events.map((e, i) => (
                        <tr key={events.length - i}>
                          <td className="nowrap">{dayText(e.date)}</td>
                          <td className="mono">{e.drive}</td>
                          <td>{eventText(e)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
              {!!results?.acted_outcome_unknown && (
                <p className="ls-footnote">
                  {results.acted_outcome_unknown} drives the agent acted on have not failed. They are
                  not counted as right or wrong, because the model predicts 30 days ahead.
                </p>
              )}
            </section>
          </div>
        </>
      )}
    </div>
  );
}
