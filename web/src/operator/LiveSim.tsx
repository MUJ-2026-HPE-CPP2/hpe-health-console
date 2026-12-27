import { useEffect, useMemo, useRef, useState } from "react";

type Nav = (path: string, d?: string | null, extra?: Record<string, string>) => void;

type Rack = { rack: number; vault: string; drives: string[] };
type SimDay = { index: number; date: string; label: string };
type Meta = {
  ready: boolean;
  message?: string;
  site?: string;
  scope?: string;
  missing_smart_reason?: string;
  slot_rows?: number;
  slot_cols?: number;
  racks?: Rack[];
  days?: SimDay[];
  default_day?: number;
};

/** Visual chassis layout. Real drives fill these bays; unused bays stay empty. */
const UNITS_PER_RACK = 6;
const SLOTS_PER_UNIT = 15;

function driveAt(drives: string[], unit: number, offset: number): string | undefined {
  const total = drives.length;
  const base = Math.floor(total / UNITS_PER_RACK);
  const extra = total % UNITS_PER_RACK;
  const size = base + (unit < extra ? 1 : 0);
  if (offset >= size) return undefined;
  let start = 0;
  for (let i = 0; i < unit; i++) start += base + (i < extra ? 1 : 0);
  return drives[start + offset];
}
type LogRow = {
  seq: number;
  time: string;
  drive: string;
  site: string;
  s5_realloc: number | null;
  s9_hours: number | null;
  s187_uncorr: number | null;
  s188_timeout: number | null;
  s194_temp: number | null;
  s196_realloc_ev: number | null;
  s197_pending: number | null;
  s198_offline: number | null;
  s199_crc: number | null;
};


type ScoreRow = { drive: string; site: string; p_fail: number; status: string };
type ActionRow = {
  drive: string;
  rack: string;
  p_fail: number;
  action: string;
  guardrail: string;
  status: string;
};
type DayCheck = {
  ready: boolean;
  caught: number | null;
  missed: number | null;
  prevented: number | null;
  false_alarms: number | null;
  hidden_failures?: number;
  reason?: string;
};
type Run = {
  ready: boolean;
  phase: string;
  message?: string;
  rows: ScoreRow[];
  actions: ActionRow[];
  pending_drive: { drive: string; site: string } | null;
  watch_line: number | null;
  scoring_scope?: string;
  day_check?: DayCheck | null;
  error?: string | null;
};

const AGENT = [
  { title: "Monitor", text: "Read the risk score" },
  { title: "Analyze", text: "Check how serious it is" },
  { title: "Plan", text: "Choose the action" },
  { title: "Execute", text: "Apply it in simulation" },
  { title: "Validate", text: "Check the result" },
];

function riskText(value: number) {
  return value.toFixed(3);
}

const COLUMNS: { key: keyof LogRow; label: string }[] = [
  { key: "time", label: "time" },
  { key: "drive", label: "drive" },
  { key: "site", label: "site" },
  { key: "s5_realloc", label: "s5_realloc" },
  { key: "s9_hours", label: "s9_hours" },
  { key: "s187_uncorr", label: "s187_uncorr" },
  { key: "s188_timeout", label: "s188_timeout" },
  { key: "s194_temp", label: "s194_temp" },
  { key: "s196_realloc_ev", label: "s196_realloc_ev" },
  { key: "s197_pending", label: "s197_pending" },
  { key: "s198_offline", label: "s198_offline" },
  { key: "s199_crc", label: "s199_crc" },
];

function cell(value: LogRow[keyof LogRow]) {
  if (value === null || value === undefined || value === "") return "-";
  return String(value);
}

export function LiveSim({
  query,
  navigate,
  onStatus,
}: {
  query: URLSearchParams;
  navigate: Nav;
  onStatus: (text: string) => void;
}) {
  const initial = Number(query.get("sim") || 3);
  const [day, setDay] = useState(initial >= 1 && initial <= 30 ? initial : 3);
  const [speed, setSpeed] = useState(1);
  const [meta, setMeta] = useState<Meta | null>(null);
  const [rows, setRows] = useState<LogRow[]>([]);
  const [label, setLabel] = useState("");
  const [seen, setSeen] = useState(0);
  const [running, setRunning] = useState(false);
  const [run, setRun] = useState<Run | null>(null);
  const [started, setStarted] = useState(false);
  const [play, setPlay] = useState<{ drive: string; step: number } | null>(null);
  const [shownActions, setShownActions] = useState<ActionRow[]>([]);
  const [agentDone, setAgentDone] = useState(false);
  const acted = useRef(new Set<string>());
  const readyRef = useRef<ActionRow[]>([]);

  useEffect(() => {
    let live = true;
    const pull = () => {
      fetch("/api/live-sim/meta")
        .then((r) => r.json() as Promise<Meta>)
        .then((body) => {
          if (!live) return;
          setMeta(body);
          if (!body.ready) window.setTimeout(pull, 1000);
        })
        .catch(() => {
          if (live) window.setTimeout(pull, 1500);
        });
    };
    pull();
    return () => {
      live = false;
    };
  }, []);

  useEffect(() => {
    if (!meta?.ready) return;
    let live = true;
    setRows([]);
    setSeen(0);
    setRunning(false);
    setStarted(false);
    setRun(null);
    setPlay(null);
    setShownActions([]);
    setAgentDone(false);
    acted.current = new Set();
    fetch(`/api/live-sim/logs?day=${day}`)
      .then((r) => r.json() as Promise<{ rows: LogRow[]; label: string }>)
      .then((body) => {
        if (!live) return;
        setRows(body.rows || []);
        setLabel(body.label || "");
      })
      .catch(() => {
        if (live) setRows([]);
      });
    return () => {
      live = false;
    };
  }, [meta?.ready, day]);

  useEffect(() => {
    if (!running) return;
    const id = window.setInterval(() => {
      setSeen((current) => {
        const next = Math.min(rows.length, current + speed);
        if (next >= rows.length) setRunning(false);
        return next;
      });
    }, 100);
    return () => window.clearInterval(id);
  }, [running, speed, rows.length]);

  useEffect(() => {
    onStatus(
      running ? "Collecting SMART readings · synthetic logs" : "Synthetic logs ready · one site",
    );
  }, [running, onStatus]);


  useEffect(() => {
    if (!started) return;
    let live = true;
    const pull = () => {
      fetch(`/api/live-sim/run?day=${day}`)
        .then((r) => r.json() as Promise<Run>)
        .then((body) => {
          if (live) setRun(body);
        })
        .catch(() => undefined);
    };
    pull();
    const id = window.setInterval(pull, 500);
    return () => {
      live = false;
      window.clearInterval(id);
    };
  }, [started, day]);

  const collected = useMemo(() => new Set(rows.slice(0, seen).map((row) => row.drive)), [rows, seen]);

  const scored = useMemo(() => new Set((run?.rows || []).map((row) => row.drive)), [run]);
  const shownScores = useMemo(
    () => (started ? (run?.rows || []).filter((row) => collected.has(row.drive)) : []),
    [run, collected, started],
  );
  const readyActions = useMemo(
    () =>
      started
        ? (run?.actions || []).filter((row) => collected.has(row.drive) && scored.has(row.drive))
        : [],
    [run, collected, scored, started],
  );
  const collectionDone = rows.length > 0 && seen >= rows.length;
  const scoringDone = run?.phase === "done";
  const resultsReady = started && collectionDone && scoringDone && agentDone;
  const currentAction = play ? readyActions.find((row) => row.drive === play.drive) : undefined;
  readyRef.current = readyActions;

  useEffect(() => {
    if (!started || play) return;
    const next = readyActions.find((row) => !acted.current.has(row.drive));
    if (next) {
      setAgentDone(false);
      setPlay({ drive: next.drive, step: 0 });
      return;
    }
    if (collectionDone && scoringDone && readyActions.every((row) => acted.current.has(row.drive))) {
      setAgentDone(true);
    }
  }, [started, play, readyActions, collectionDone, scoringDone]);

  useEffect(() => {
    if (!play) return;
    const id = window.setTimeout(() => {
      const action = readyRef.current.find((row) => row.drive === play.drive);
      if (!action) {
        setPlay(null);
        return;
      }
      if (play.step >= 4) {
        acted.current.add(action.drive);
        setShownActions((current) => (current.some((row) => row.drive === action.drive) ? current : [...current, action]));
        setPlay(null);
        return;
      }
      setPlay({ drive: play.drive, step: play.step + 1 });
    }, 650);
    return () => window.clearTimeout(id);
  }, [play]);

  const tail = rows.slice(Math.max(0, seen - 8), seen);
  const dayLabel = meta?.days?.find((item) => item.index === day)?.label || label || "Day 3 · 3 Oct 2026";
  const dateText = dayLabel.split("·").slice(1).join("·").trim() || "";

  const chooseDay = (next: number) => {
    setDay(next);
    const q = new URLSearchParams(window.location.search);
    q.set("sim", String(next));
    window.history.replaceState({}, "", `${window.location.pathname}?${q}`);
  };

  if (!meta?.ready) {
    return (
      <div className="ops-loading">
        {meta?.message || "Building the one-site fleet from the real 30 Sep 2026 logs."}
      </div>
    );
  }

  return (
    <div className="ls">
      <div className="ls-head">
        <div>
          <h1>Live simulation</h1>
          <p className="ls-banner">Synthetic live logs, simulated fleet. No action is sent to hardware.</p>
        </div>
        <div className="ls-controls">
          <button className="ops-btn primary" disabled={running || rows.length === 0} onClick={() => {
              if (seen >= rows.length) {
                setSeen(0);
                setShownActions([]);
                setPlay(null);
                setAgentDone(false);
                acted.current = new Set();
              }
              setStarted(true);
              setRunning(true);
              fetch(`/api/live-sim/run?day=${day}`, { method: "POST" })
                .then((r) => r.json() as Promise<Run>)
                .then(setRun)
                .catch(() => undefined);
            }}>
            Start collecting
          </button>
          <button className="ops-btn" onClick={() => navigate("/operations/pipeline", undefined, { sim: String(day) })}>
            Open pipeline →
          </button>
          <button
            className="ops-btn"
            onClick={() => {
              setRunning(false);
              setSeen(0);
              setStarted(false);
              setRun(null);
              setPlay(null);
              setShownActions([]);
              setAgentDone(false);
              acted.current = new Set();
            }}
          >
            Reset
          </button>
          <select className="ls-select" aria-label="Fleet" value="one-site" onChange={() => undefined}>
            <option value="one-site">Fleet: one site</option>
          </select>
          <select className="ls-select" aria-label="Speed" value={speed} onChange={(e) => setSpeed(Number(e.target.value))}>
            <option value={1}>Speed 1x</option>
            <option value={2}>Speed 2x</option>
            <option value={4}>Speed 4x</option>
          </select>
          <select className="ls-select" aria-label="Simulated day" value={day} onChange={(e) => chooseDay(Number(e.target.value))}>
            {(meta.days || []).map((item) => (
              <option key={item.index} value={item.index}>
                {item.label}
              </option>
            ))}
          </select>
        </div>
      </div>

      <section className="ls-fleet">
        <div className="ls-fleet-head">
          <h2>Server fleet</h2>
          <span>Each slot is one drive</span>
        </div>
        <div className="ls-racks">
          {(meta.racks || []).map((rack) => (
            <div key={rack.rack} className="ls-rack">
              <div className="ls-rack-label">
                <span>rack {String(rack.rack).padStart(2, "0")}</span>
                <span>vault {rack.vault}</span>
              </div>
              <div className="ls-chassis">
                {Array.from({ length: UNITS_PER_RACK }, (_, unit) => (
                  <div key={unit} className="ls-unit">
                    <i className="ls-unit-light" aria-hidden="true" />
                    <div className="ls-unit-slots">
                      {Array.from({ length: SLOTS_PER_UNIT }, (_, offset) => {
                        const id = driveAt(rack.drives, unit, offset);
                        if (!id) return <i key={offset} className="ls-slot empty" />;
                        return (
                          <i
                            key={id}
                            className={collected.has(id) ? "ls-slot got" : "ls-slot"}
                            title={id}
                          />
                        );
                      })}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          ))}
        </div>
        <div className="ls-legend">
          <span><i className="ls-slot" /> Waiting for data</span>
          <span><i className="ls-slot got" /> Data collected</span>
        </div>
      </section>

      <section className="ls-log">
        <div className="ls-log-head">
          <h2>Live drive logs</h2>
          <span>{running ? "Collector running" : seen > 0 && seen < rows.length ? "Collector paused" : "Collector idle"}</span>
        </div>
        <div className="ls-term">
          <div className="ls-term-bar">
            <span className="ls-dots" aria-hidden="true"><i /><i /><i /></span>
            <span className="ls-term-title">drive-log-stream · SMART readings · {dateText}</span>
          </div>
          <div className="ls-term-body">
            <table>
              <thead>
                <tr>
                  {COLUMNS.map((column) => (
                    <th key={column.key}>{column.label}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {tail.map((row) => (
                  <tr key={row.seq}>
                    {COLUMNS.map((column) => (
                      <td key={column.key}>{cell(row[column.key])}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
            {seen === 0 && <p className="ls-term-empty">Start collecting to stream this day's SMART readings.</p>}
          </div>
        </div>
        {meta.missing_smart_reason && <p className="ls-footnote">{meta.missing_smart_reason}</p>}
      </section>

      <div className="ls-split ls-parallel">
        <section className="ops-card ls-card">
          <div className="ls-card-head">
            <div>
              <h2>Processing</h2>
              <p>
                {!started
                  ? "Starts with collection. Each log is scored as it arrives."
                  : run?.phase === "failed"
                    ? run.error || "Scoring did not finish."
                    : scoringDone
                      ? `${shownScores.length} collected drives scored.`
                      : "Scoring collected logs while collection continues."}
              </p>
            </div>
          </div>
          <div className="ls-term">
            <div className="ls-term-bar">
              <span className="ls-dots" aria-hidden="true"><i /><i /><i /></span>
              <span className="ls-term-title">score-stream · day {day}</span>
            </div>
            <div className="ls-term-body">
              <table>
                <thead>
                  <tr>
                    <th>drive</th>
                    <th>site</th>
                    <th>failure risk</th>
                    <th>status</th>
                  </tr>
                </thead>
                <tbody>
                  {shownScores.slice(-8).map((row) => (
                    <tr key={row.drive}>
                      <td>{row.drive}</td>
                      <td>{row.site}</td>
                      <td className={run?.watch_line != null && row.p_fail >= run.watch_line ? "ls-hot" : ""}>{riskText(row.p_fail)}</td>
                      <td className="ls-ok">scored</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {shownScores.length === 0 && (
                <p className="ls-term-empty">
                  {started ? "Waiting for the first collected log to be scored." : "Start collecting to send logs for processing."}
                </p>
              )}
            </div>
          </div>
        </section>

        <section className="ops-card ls-card">
          <div className="ls-card-head">
            <div>
              <h2>Agent loop</h2>
              <p>
                {currentAction
                  ? `${currentAction.drive} · rack ${currentAction.rack} · ${currentAction.action}`
                  : agentDone
                    ? "Finished for this day."
                    : started
                      ? "Waiting for a scored drive."
                      : "Starts when a collected drive has a score."}
              </p>
            </div>
          </div>
          <ol className="ls-loop">
            {AGENT.map((step, index) => {
              const active = !!play && play.step === index;
              const done = !!play && play.step > index;
              return (
                <li key={step.title} className={active ? "active" : done ? "done" : "wait"}>
                  <i>{index + 1}</i>
                  <b>{step.title}</b>
                  <span>{step.text}</span>
                </li>
              );
            })}
          </ol>
          <p className="ls-loop-back">Returns to Monitor for the next scored drive at or above the watch line.</p>
          {currentAction && (
            <div className="ls-loop-now">
              <span>Failure risk {riskText(currentAction.p_fail)}</span>
              <span>{currentAction.action}</span>
              <span>Guardrail {currentAction.guardrail}</span>
            </div>
          )}
        </section>
      </div>

      <div className="ls-split ls-bottom">
        <section className="ops-card ls-card">
          <h2>Agent actions</h2>
          {shownActions.length === 0 ? (
            <p className="ls-empty">Actions appear here as the agent finishes each drive.</p>
          ) : (
            <table className="ops-table">
              <thead>
                <tr>
                  <th>Drive</th>
                  <th>Rack</th>
                  <th className="r">Failure risk</th>
                  <th>Action</th>
                  <th>Guardrail</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                {shownActions.map((row) => (
                  <tr key={row.drive}>
                    <td className="mono">{row.drive}</td>
                    <td>{row.rack}</td>
                    <td className="r num">{riskText(row.p_fail)}</td>
                    <td>{row.action}</td>
                    <td>{row.guardrail}</td>
                    <td>{row.status}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </section>
        <section className="ops-card ls-card">
          <h2>Results</h2>
          {!resultsReady ? (
            <p className="ls-empty">Results appear here when collection, scoring, and the agent loop have finished.</p>
          ) : (
            <>
              <dl className="ls-truth">
                <dt>Drives scored</dt>
                <dd>{shownScores.length}</dd>
                <dt>Agent actions</dt>
                <dd>{shownActions.length}</dd>
                <dt>Caught</dt>
                <dd>{run?.day_check?.ready ? run.day_check.caught : "—"}</dd>
                <dt>Missed</dt>
                <dd>{run?.day_check?.ready ? run.day_check.missed : "—"}</dd>
                <dt>Prevented</dt>
                <dd>{run?.day_check?.ready ? run.day_check.prevented : "—"}</dd>
                <dt>False alarms</dt>
                <dd>{run?.day_check?.ready ? run.day_check.false_alarms : "—"}</dd>
              </dl>
              <p className="ls-footnote">{run?.day_check?.reason || "Compared with the hidden failure file for this day."}</p>
            </>
          )}
        </section>
      </div>
    </div>
  );
}
