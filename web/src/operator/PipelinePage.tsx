import { useEffect, useRef, useState } from "react";

type Nav = (path: string, d?: string | null, extra?: Record<string, string>) => void;

type SimDay = { index: number; date: string; label: string };
type Check = {
  ready: boolean;
  caught: number | null;
  missed: number | null;
  prevented: number | null;
  false_alarms: number | null;
  reason?: string;
};
type Meta = {
  ready: boolean;
  message?: string;
  days?: SimDay[];
  feature_columns?: number;
  feature_window_days?: number;
  scoring_scope?: string;
  check?: Check;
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
type Run = {
  ready: boolean;
  phase: string;
  day?: number;
  label?: string;
  message?: string;
  rows: ScoreRow[];
  actions: ActionRow[];
  revealed: number;
  total: number;
  pending_drive: { drive: string; site: string } | null;
  error?: string | null;
  watch_line: number | null;
  scoring_scope?: string;
};

const AGENT = [
  { title: "Monitor", text: "Read the drive's risk score." },
  { title: "Analyze", text: "Check how serious the risk is." },
  { title: "Plan", text: "Choose watch, stop writes, move data or retire." },
  { title: "Execute", text: "Apply the action in simulation." },
  { title: "Validate", text: "Check the result, then the next drive." },
];

function riskText(value: number) {
  return value.toFixed(3);
}

export function PipelinePage({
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
  const [meta, setMeta] = useState<Meta | null>(null);
  const [run, setRun] = useState<Run | null>(null);
  const [play, setPlay] = useState<{ index: number; step: number } | null>(null);
  const [shownActions, setShownActions] = useState<ActionRow[] | null>(null);
  const sawScoring = useRef(false);

  const loadMeta = () => {
    fetch("/api/live-sim/meta")
      .then((r) => r.json() as Promise<Meta>)
      .then(setMeta)
      .catch(() => undefined);
  };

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
    setPlay(null);
    setShownActions(null);
    sawScoring.current = false;
    fetch(`/api/live-sim/run?day=${day}`)
      .then((r) => r.json() as Promise<Run>)
      .then((body) => live && setRun(body))
      .catch(() => undefined);
    return () => {
      live = false;
    };
  }, [meta?.ready, day]);

  useEffect(() => {
    if (!run || (run.phase !== "features" && run.phase !== "scoring")) return;
    const id = window.setInterval(() => {
      fetch(`/api/live-sim/run?day=${day}`)
        .then((r) => r.json() as Promise<Run>)
        .then((body) => {
          setRun(body);
          if (body.phase === "done") loadMeta();
        })
        .catch(() => undefined);
    }, 400);
    return () => window.clearInterval(id);
  }, [run?.phase, day]);

  useEffect(() => {
    if (run?.phase === "scoring" || run?.phase === "features") sawScoring.current = true;
  }, [run?.phase]);

  useEffect(() => {
    if (run?.phase !== "done" || !sawScoring.current || play) return;
    if (run.actions.length === 0) {
      setShownActions([]);
      sawScoring.current = false;
      return;
    }
    setShownActions([]);
    setPlay({ index: 0, step: 0 });
    sawScoring.current = false;
  }, [run?.phase, run?.actions, play]);

  useEffect(() => {
    if (!play || !run) return;
    const id = window.setTimeout(() => {
      const action = run.actions[play.index];
      if (!action) {
        setPlay(null);
        return;
      }
      if (play.step >= 4) {
        const next = play.index + 1;
        if (next >= run.actions.length) setPlay(null);
        else setPlay({ index: next, step: 0 });
        return;
      }
      const step = play.step + 1;
      if (step === 3) setShownActions(run.actions.slice(0, play.index + 1));
      setPlay({ index: play.index, step });
    }, 650);
    return () => window.clearTimeout(id);
  }, [play, run]);

  const phase = run?.phase || "idle";
  const dayLabel = meta?.days?.find((item) => item.index === day)?.label || run?.label || "";
  const shortDate = dayLabel.split("·").slice(1).join("·").trim();
  const busy = phase === "features" || phase === "scoring";
  const check = meta?.check;
  const watch = run?.watch_line;
  const visibleScores = run?.rows || [];
  const actions = shownActions ?? (phase === "done" ? run?.actions || [] : []);
  const agentWaiting = phase === "idle" || phase === "features" || phase === "scoring" || phase === "failed";

  useEffect(() => {
    const name = shortDate ? `day ${day}` : "day";
    if (phase === "scoring") onStatus(`Scoring live · ${name}`);
    else if (phase === "features") onStatus(`Building features · ${name}`);
    else if (phase === "failed") onStatus(`Scoring failed · ${name}`);
    else if (phase === "done") onStatus(`Scored · ${name}`);
    else onStatus(`Pipeline idle · ${name}`);
  }, [phase, day, shortDate, onStatus]);

  const flow = [
    {
      key: "collected",
      title: "Collected logs",
      text: "SMART readings from the live simulation.",
      state: meta?.ready ? "done" : "wait",
    },
    {
      key: "features",
      title: "Build features",
      text: `${meta?.feature_columns ?? 246} features from the last ${meta?.feature_window_days ?? 30} days.`,
      state: phase === "features" ? "active" : phase === "scoring" || phase === "done" ? "done" : "wait",
    },
    {
      key: "score",
      title: "Score failure risk",
      text: "Frozen model scoring each drive.",
      state: phase === "scoring" ? "active" : phase === "done" ? "done" : "wait",
    },
    {
      key: "agent",
      title: "Agent loop",
      text: "Starts after scoring finishes.",
      state: play ? "active" : phase === "done" && !agentWaiting ? "done" : "wait",
    },
    {
      key: "results",
      title: "Results",
      text: "Actions and the hidden-failure check.",
      state: check?.ready ? "done" : "wait",
    },
  ];

  const caption =
    run?.error ||
    run?.message ||
    (meta?.ready ? "This day's SMART logs are ready." : meta?.message || "Preparing the fleet.");

  if (!meta?.ready) {
    return <div className="ops-loading">{meta?.message || "Building the one-site fleet from the real 30 Sep 2026 logs."}</div>;
  }

  return (
    <div className="ls">
      <div className="ls-head">
        <div>
          <h1>Pipeline and agent</h1>
          <p className="ls-banner">Synthetic live logs, simulated fleet. No action is sent to hardware.</p>
        </div>
        <div className="ls-controls">
          <button className="ops-btn" onClick={() => navigate("/operations/live", undefined, { sim: String(day) })}>
            ← Back to live logs
          </button>
          <button
            className="ops-btn primary"
            disabled={busy}
            onClick={() => {
              setPlay(null);
              setShownActions(null);
              sawScoring.current = false;
              fetch(`/api/live-sim/run?day=${day}`, { method: "POST" })
                .then((r) => r.json() as Promise<Run>)
                .then(setRun)
                .catch(() => undefined);
            }}
          >
            Run pipeline
          </button>
          <button
            className="ops-btn"
            onClick={() => {
              setPlay(null);
              setShownActions(null);
              sawScoring.current = false;
              fetch(`/api/live-sim/reset?day=${day}`, { method: "POST" })
                .then((r) => r.json() as Promise<Run>)
                .then((body) => {
                  setRun(body);
                  loadMeta();
                })
                .catch(() => undefined);
            }}
          >
            Reset
          </button>
          <select
            className="ls-select"
            aria-label="Simulated day"
            value={day}
            onChange={(e) => {
              const next = Number(e.target.value);
              setDay(next);
              const q = new URLSearchParams(window.location.search);
              q.set("sim", String(next));
              window.history.replaceState({}, "", `${window.location.pathname}?${q}`);
            }}
          >
            {(meta.days || []).map((item) => (
              <option key={item.index} value={item.index}>
                {item.label}
              </option>
            ))}
          </select>
        </div>
      </div>

      <section className="ls-flow">
        <div className="ls-flow-head">
          <h2>Processing this day's logs</h2>
          <span>{caption}</span>
        </div>
        <div className="ls-steps">
          {flow.map((step, index) => (
            <div key={step.key} className="ls-step-wrap">
              {index > 0 && <span className="ls-arrow" aria-hidden="true">→</span>}
              <div className={`ls-step ${step.state}`}>
                <div className="ls-step-title">
                  {step.state === "done" && <i className="ls-check" aria-hidden="true" />}
                  {step.state === "active" && <i className="ls-pulse" aria-hidden="true" />}
                  {step.title}
                </div>
                <p>{step.text}</p>
              </div>
            </div>
          ))}
        </div>
      </section>

      <div className="ls-split">
        <section className="ops-card ls-card">
          <div className="ls-card-head">
            <div>
              <h2>Live scoring</h2>
              <p>Each drive gets a 30-day failure risk.</p>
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
                  {visibleScores.slice(-8).map((row) => (
                    <tr key={row.drive}>
                      <td>{row.drive}</td>
                      <td>{row.site}</td>
                      <td className={watch != null && row.p_fail >= watch ? "ls-hot" : ""}>{riskText(row.p_fail)}</td>
                      <td className="ls-ok">scored</td>
                    </tr>
                  ))}
                  {phase === "scoring" && run?.pending_drive && (
                    <tr>
                      <td>{run.pending_drive.drive}</td>
                      <td>{run.pending_drive.site}</td>
                      <td>...</td>
                      <td className="ls-ok">scoring...</td>
                    </tr>
                  )}
                </tbody>
              </table>
              {visibleScores.length === 0 && phase !== "scoring" && (
                <p className="ls-term-empty">Scores appear here after the frozen model returns them.</p>
              )}
            </div>
          </div>
          <p className="ls-footnote">{run?.scoring_scope || meta.scoring_scope}</p>
        </section>

        <section className="ops-card ls-card">
          <div className="ls-card-head">
            <div>
              <h2>Agent loop</h2>
              <p>{agentWaiting ? "Waiting for scoring." : play ? run?.actions[play.index]?.drive : "Finished for this day."}</p>
            </div>
          </div>
          <ol className="ls-agent">
            {AGENT.map((step, index) => {
              const active = !!play && play.step === index;
              return (
                <li key={step.title} className={active ? "active" : agentWaiting ? "wait" : "done"}>
                  <b>{step.title}</b>
                  <span>{step.text}</span>
                </li>
              );
            })}
          </ol>
          <p className="ls-footnote">
            Back to Monitor for the next drive at or above the watch line, highest risk first. If a safety rule blocks an action, the drive goes to human review. Nothing is sent to hardware.
          </p>
        </section>
      </div>

      <div className="ls-split ls-bottom">
        <section className="ops-card ls-card">
          <h2>Agent actions</h2>
          {actions.length === 0 ? (
            <p className="ls-empty">
              {phase === "done" && !play
                ? "No drive is at or above the watch line."
                : "Actions appear here as the agent loop runs."}
            </p>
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
                {actions.map((row) => (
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
          <h2>Check against hidden failures</h2>
          <dl className="ls-truth">
            <dt>Caught</dt>
            <dd>{check?.ready ? check.caught : "After the run"}</dd>
            <dt>Missed</dt>
            <dd>{check?.ready ? check.missed : "After the run"}</dd>
            <dt>Prevented</dt>
            <dd>{check?.ready ? check.prevented : "After the run"}</dd>
            <dt>False alarms</dt>
            <dd>{check?.ready ? check.false_alarms : "After the run"}</dd>
          </dl>
          <p className="ls-footnote">{check?.reason || "Shown after 30 simulated days."}</p>
        </section>
      </div>
    </div>
  );
}
