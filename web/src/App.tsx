import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Background,
  BackgroundVariant,
  Controls,
  MarkerType,
  MiniMap,
  ReactFlow,
  ReactFlowProvider,
  useEdgesState,
  useNodesState,
  useReactFlow,
  type Edge,
  type Node,
} from "@xyflow/react";
import { ChevronLeft, ChevronRight, FlaskConical, Pause, Play, SkipForward, Workflow } from "lucide-react";
import { api, fmtDate, money } from "./api";
import type { Flow, Guardrails, Meta, ModelInfo } from "./types";
import { initialEdges, initialNodes, type CardData, type EdgeData, type NodeId } from "./flow/graph";
import { nodeTypes } from "./flow/nodes";
import { edgeTypes } from "./flow/edges";
import { buildDay, type LogEntry, type Step } from "./flow/player";
import { panelFor } from "./inspector";
import { Inspector } from "./ui/Inspector";
import { ExecLog } from "./ui/ExecLog";

type Phase = "idle" | "running" | "paused" | "waiting" | "done";
const LOOP_EDGES = new Set(["monitor-analyze", "analyze-plan", "plan-guardrails", "guardrails-execute", "execute-validate", "human-execute"]);
const SPEEDS = [0.5, 1, 2, 4] as const;
const PER_DAY = 8;
const FIT = { padding: { top: "28px", left: "36px", right: "36px", bottom: "104px" } } as const;

function idleText(meta: Meta, f: Flow | null): Partial<Record<NodeId, string>> {
  const th = meta.thresholds;
  const apd = meta.settings?.actions_per_day as number | undefined;
  return {
    telemetry: f ? `Next run · ${fmtDate(f.date, { month: "short", day: "numeric", year: "numeric" })}` : "Daily",
    features: "6 error + 4 context counters",
    model: `Scorer: ${meta.scorer}`,
    filter: `Watch line ${th.warn.toFixed(3)}`,
    noaction: "Scored again tomorrow",
    monitor: "Highest risk first",
    analyze: "One drive per cycle",
    plan: `Cordon ${th.cordon.toFixed(2)} · migrate ${th.migrate.toFixed(2)} · drain ${th.drain.toFixed(2)}`,
    guardrails: "Safety > operational > efficiency",
    execute: apd ? `Up to ${apd} actions a day` : "One action per drive",
    human: "Decided the next morning",
    validate: "Then the next drive",
    ledger: "Totals appear after a run",
  };
}

function Canvas() {
  const [meta, setMeta] = useState<Meta | null>(null);
  const [model, setModel] = useState<ModelInfo | null>(null);
  const [rails, setRails] = useState<Guardrails | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [day, setDay] = useState(0);
  const [flow, setFlow] = useState<Flow | null>(null);
  const [steps, setSteps] = useState<Step[]>([]);
  const [ptr, setPtr] = useState(0);
  const [phase, setPhase] = useState<Phase>("idle");
  const [playAll, setPlayAll] = useState(false);
  const [speed, setSpeed] = useState<number>(1);
  const [pauseOnHuman, setPauseOnHuman] = useState(true);
  const [log, setLog] = useState<LogEntry[]>([]);
  const [logOpen, setLogOpen] = useState(false);
  const [sel, setSel] = useState<NodeId | null>(null);
  const [nodes, setNodes, onNodesChange] = useNodesState<Node>(initialNodes());
  const [edges, setEdges, onEdgesChange] = useEdgesState<Edge>(initialEdges());
  const rf = useReactFlow();
  useEffect(() => {
    const t = setTimeout(() => void rf.fitView({ ...FIT, duration: 350 }), 60);
    return () => clearTimeout(t);
  }, [logOpen, rf]);
  const seq = useRef(0);
  const pulse = useRef(0);
  const cache = useRef(new Map<number, Flow>());

  useEffect(() => {
    api.meta().then(setMeta).catch((e) => setErr(String(e)));
    api.model().then(setModel).catch(() => setModel(null));
  }, []);

  const getFlow = useCallback(async (i: number) => {
    const hit = cache.current.get(i);
    if (hit) return hit;
    const f = await api.flow(i);
    cache.current.set(i, f);
    return f;
  }, []);

  const resetCanvas = useCallback(
    (m: Meta, f: Flow) => {
      const idle = idleText(m, f);
      setNodes((ns) =>
        ns.map((n) =>
          n.type === "group"
            ? { ...n, data: { ...n.data, active: false, cycle: undefined } }
            : { ...n, data: { ...(n.data as CardData), status: "idle", detail: undefined, badge: undefined, stats: undefined, idle: idle[n.id as NodeId], showPorts: true } },
        ),
      );
      setEdges((es) => es.map((e) => ({ ...e, data: { variant: (e.data as EdgeData)?.variant } })));
    },
    [setNodes, setEdges],
  );

  const loadDay = useCallback(
    async (i: number) => {
      if (!meta) return null;
      const f = await getFlow(i);
      setDay(i);
      setFlow(f);
      setSteps(buildDay(f, PER_DAY));
      setPtr(0);
      resetCanvas(meta, f);
      api.guardrails(i).then(setRails).catch(() => null);
      return f;
    },
    [meta, getFlow, resetCanvas],
  );

  useEffect(() => {
    if (meta) void loadDay(0);
  }, [meta, loadDay]);

  const apply = useCallback(
    (st: Step, f: Flow) => {
      pulse.current += 1;
      const p = pulse.current;
      setNodes((ns) =>
        ns.map((n) => {
          if (n.type === "group") {
            return { ...n, data: { ...n.data, active: !!st.cycle, cycle: st.cycle ? (st.cycle.drive ? `Cycle ${st.cycle.index} of ${st.cycle.total} · drive ${st.cycle.drive}` : `${st.cycle.total} cycles`) : (n.data as { cycle?: string }).cycle } };
          }
          const d = n.data as CardData;
          const patch = st.nodes[n.id as NodeId];
          let next: CardData = d.showPorts ? { ...d, showPorts: false } : d;
          if (patch) next = { ...next, ...patch };
          else if (d.status === "running") next = { ...next, status: "success" };
          if (n.id === "ledger" && st.ledger) {
            const L = st.ledger;
            next = {
              ...next,
              stats: [
                { label: "prevented", value: String(L.prevented), tone: "ok" },
                { label: "unplanned", value: String(L.unplanned), tone: L.unplanned ? "bad" : undefined },
                { label: "false alarms", value: String(L.false_alarms), tone: L.false_alarms ? "warn" : undefined },
                { label: "net savings", value: money(L.net_savings), tone: "accent" },
              ],
            };
          }
          return next === d ? n : { ...n, data: next };
        }),
      );
      setEdges((es) =>
        es.map((e) => {
          const d = (e.data ?? {}) as EdgeData;
          const patch = st.edges[e.id];
          const clear = st.newCycle && LOOP_EDGES.has(e.id) && !patch;
          if (!patch && !d.active && !clear) return e;
          const next: EdgeData = clear ? { variant: d.variant } : { ...d, active: false, ...(patch ?? {}) };
          if (patch?.active) next.pulse = p;
          return { ...e, data: next, zIndex: next.active ? 5 : 0 };
        }),
      );
      if (st.log) {
        seq.current += 1;
        const entry: LogEntry = { ...st.log, seq: seq.current, date: f.date };
        setLog((l) => (l.length > 3000 ? [...l.slice(-2500), entry] : [...l, entry]));
      }
    },
    [setNodes, setEdges],
  );

  // playback clock
  useEffect(() => {
    if (phase !== "running" || !flow || !meta) return;
    if (ptr >= steps.length) {
      const wait = setTimeout(() => {
        if (playAll && day < meta.dates.length - 1) {
          void loadDay(day + 1);
        } else {
          setPhase("done");
          setPlayAll(false);
        }
      }, (steps[steps.length - 1]?.ms ?? 300) / speed);
      return () => clearTimeout(wait);
    }
    const delay = ptr === 0 ? 220 : steps[ptr - 1].ms / speed;
    const t = setTimeout(() => {
      const st = steps[ptr];
      apply(st, flow);
      setPtr(ptr + 1);
      if (st.holdForHuman && pauseOnHuman) setPhase("waiting");
    }, delay);
    return () => clearTimeout(t);
  }, [phase, ptr, steps, flow, meta, speed, playAll, day, apply, loadDay, pauseOnHuman]);

  const lastDay = meta ? meta.dates.length - 1 : 0;

  const execute = async () => {
    if (!meta) return;
    if (ptr > 0) await loadDay(day);
    setLogOpen(true);
    setPlayAll(false);
    setPhase("running");
  };
  const play = async () => {
    if (!meta) return;
    if (phase === "running") {
      setPhase("paused");
      return;
    }
    if (ptr >= steps.length && day < lastDay) await loadDay(day + 1);
    else if (ptr >= steps.length) await loadDay(0);
    setLogOpen(true);
    setPlayAll(true);
    setPhase("running");
  };
  const step = async () => {
    if (!flow || !meta) return;
    if (ptr >= steps.length) {
      if (day < lastDay) await loadDay(day + 1);
      setPhase("paused");
      return;
    }
    apply(steps[ptr], flow);
    setPtr(ptr + 1);
    setPhase("paused");
  };
  const scrub = async (i: number) => {
    setPhase("idle");
    setPlayAll(false);
    await loadDay(Math.max(0, Math.min(lastDay, i)));
  };

  const selNode = sel ? nodes.find((n) => n.id === sel) : null;
  const panel = useMemo(() => (sel && flow && meta ? panelFor(sel, flow, model, rails, meta.scorer) : null), [sel, flow, model, rails, meta]);

  const markedEdges = useMemo(
    () =>
      edges.map((e) => {
        const d = (e.data ?? {}) as EdgeData;
        const tone = d.active || d.label ? d.tone ?? "accent" : "idle";
        return { ...e, markerEnd: { type: MarkerType.ArrowClosed, width: 16, height: 16, color: `var(--edge-${tone})` } };
      }),
    [edges],
  );

  if (err) return <div className="fatal">Could not reach the replay API: {err}</div>;
  if (!meta) return <div className="fatal muted">Loading the recorded replay…</div>;

  const status =
    phase === "running"
      ? { cls: "run", text: playAll ? `Running · day ${day + 1} of ${meta.dates.length}` : "Running" }
      : phase === "waiting"
        ? { cls: "warn", text: "Waiting for a person" }
        : phase === "paused"
          ? { cls: "idle", text: "Paused" }
          : phase === "done"
            ? { cls: "ok", text: "Succeeded" }
            : { cls: "idle", text: "Not run yet" };
  const waiting = phase === "waiting" ? steps[ptr - 1] : null;
  const progress = steps.length ? ptr / steps.length : 0;

  return (
    <div className={`app ${logOpen ? "log-open" : ""}`}>
      <header className="top">
        <div className="crumbs">
          <div className="logo">
            <Workflow size={16} />
          </div>
          <span className="crumb-dim">Workflows</span>
          <span className="crumb-sep">/</span>
          <span className="crumb">Disk failure self-healing</span>
          {meta.sample ? (
            <span className="badge-sample" title="A small test recording with made-up drives. Run the real quarter for real figures.">
              <FlaskConical size={12} /> Sample data
            </span>
          ) : null}
        </div>
        <div className="top-mid">
          <span className="top-title">{meta.title}</span>
        </div>
        <div className="top-right">
          <span className={`status-pill ${status.cls}`}>
            <span className="dot" />
            {status.text}
          </span>
          <span className="top-meta">
            {meta.n_drives.toLocaleString()} drives · {meta.dates.length} days · scorer {meta.scorer}
          </span>
        </div>
      </header>

      <main className="stage">
        <ReactFlow
          nodes={nodes}
          edges={markedEdges}
          onNodesChange={onNodesChange}
          onEdgesChange={onEdgesChange}
          nodeTypes={nodeTypes}
          edgeTypes={edgeTypes}
          onNodeClick={(_, n) => setSel(n.id as NodeId)}
          onPaneClick={() => setSel(null)}
          fitView
          fitViewOptions={FIT}
          minZoom={0.2}
          maxZoom={1.8}
          proOptions={{ hideAttribution: true }}
          nodesConnectable={false}
          colorMode="dark"
        >
          <Background variant={BackgroundVariant.Dots} gap={22} size={1.3} color="#2b2f38" />
          <Controls position="bottom-left" showInteractive={false} />
          <MiniMap
            position="bottom-right"
            pannable
            zoomable
            maskColor="rgba(10,11,14,0.72)"
            nodeColor={(n) => {
              const s = (n.data as CardData)?.status;
              if (n.type === "group") return "#1a1d24";
              return s === "running" ? "#7c8cff" : s === "success" ? "#3ecf8e" : s === "warning" ? "#f5a524" : s === "error" ? "#f2555a" : "#3a3f4b";
            }}
            nodeStrokeWidth={0}
          />
        </ReactFlow>

        {waiting ? (
          <div className="hold">
            <div className="hold-mark" />
            <div className="hold-text">
              <div className="hold-title">Guardrails held an action back for a person</div>
              <div className="hold-sub">{waiting.log?.message}. In the replay the decision comes at the start of the next day.</div>
            </div>
            <button className="btn" onClick={() => setPhase("running")}>
              Continue
            </button>
          </div>
        ) : null}

        <div className="dock">
          <button className="btn primary" onClick={execute} disabled={phase === "running"}>
            <Play size={14} fill="currentColor" /> Execute workflow
          </button>
          <div className="dock-sep" />
          <button className="icon-btn" onClick={play} title={phase === "running" ? "Pause" : "Play every day"}>
            {phase === "running" ? <Pause size={15} /> : <Play size={15} />}
          </button>
          <button className="icon-btn" onClick={step} title="Step" disabled={phase === "running"}>
            <SkipForward size={15} />
          </button>
          <div className="seg small">
            {SPEEDS.map((s) => (
              <button key={s} className={speed === s ? "on" : ""} onClick={() => setSpeed(s)}>
                {s}×
              </button>
            ))}
          </div>
          <div className="dock-sep" />
          <button className="icon-btn" onClick={() => scrub(day - 1)} disabled={day === 0} title="Previous day">
            <ChevronLeft size={15} />
          </button>
          <div className="scrub">
            <div className="scrub-label">
              <span>{flow ? fmtDate(flow.date, { weekday: "short", month: "short", day: "numeric" }) : ""}</span>
              <span className="dim">
                day {day + 1} / {meta.dates.length}
              </span>
            </div>
            <input type="range" min={0} max={lastDay} value={day} onChange={(e) => scrub(Number(e.target.value))} />
            <div className="scrub-prog" style={{ width: `${progress * 100}%` }} />
          </div>
          <button className="icon-btn" onClick={() => scrub(day + 1)} disabled={day === lastDay} title="Next day">
            <ChevronRight size={15} />
          </button>
          <div className="dock-sep" />
          <label className="toggle" title="Stop when guardrails send a drive to a person">
            <input type="checkbox" checked={pauseOnHuman} onChange={(e) => setPauseOnHuman(e.target.checked)} />
            <span />
            Pause on approval
          </label>
        </div>

        {selNode && panel && flow ? (
          <Inspector
            key={sel}
            icon={sel === "loop" ? "eye" : (selNode.data as CardData).icon}
            kind={sel === "loop" ? "agent" : (selNode.data as CardData).kind}
            title={sel === "loop" ? "Agent loop" : (selNode.data as CardData).title}
            subtitle={sel === "loop" ? "monitor → analyze → plan → guardrails → execute / human → validate" : (selNode.data as CardData).subtitle}
            date={fmtDate(flow.date, { month: "short", day: "numeric", year: "numeric" })}
            panel={panel}
            onClose={() => setSel(null)}
          />
        ) : null}
      </main>

      <ExecLog entries={log} open={logOpen} onToggle={() => setLogOpen((o) => !o)} onPick={(e) => setSel(e.node)} />
    </div>
  );
}

export default function App() {
  return (
    <ReactFlowProvider>
      <Canvas />
    </ReactFlowProvider>
  );
}
