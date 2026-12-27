import { useEffect, useMemo, useState } from "react";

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

  const collected = useMemo(() => new Set(rows.slice(0, seen).map((row) => row.drive)), [rows, seen]);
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
          <button className="ops-btn primary" disabled={running || rows.length === 0} onClick={() => { if (seen >= rows.length) setSeen(0); setRunning(true); }}>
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
    </div>
  );
}
