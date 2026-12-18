import type { Edge, Node } from "@xyflow/react";

/** Node ids, in pipeline order. Mirrors the repo: ingest → features → scorer → watch line →
 * the agent's MAPE-K cycle (src/agent/graph.py) → outcomes. */
export type NodeId =
  | "telemetry"
  | "features"
  | "model"
  | "filter"
  | "noaction"
  | "loop"
  | "monitor"
  | "analyze"
  | "plan"
  | "guardrails"
  | "execute"
  | "human"
  | "validate"
  | "ledger";

export type Status = "idle" | "running" | "success" | "warning" | "error";
export type Kind = "trigger" | "data" | "model" | "if" | "agent" | "human" | "noop" | "output";

export type Side = "left" | "right" | "top" | "bottom";
export type Port = { id: string; type: "source" | "target"; side: Side; label?: string; tone?: "ok" | "warn" | "muted"; at?: number };

export type CardData = {
  kind: Kind;
  icon: string;
  title: string;
  subtitle: string;
  status: Status;
  ports: Port[];
  badge?: string;
  detail?: string;
  idle?: string;
  showPorts?: boolean;
  stats?: { label: string; value: string; tone?: "ok" | "warn" | "bad" | "accent" }[];
  [k: string]: unknown;
};

export type EdgeData = {
  label?: string;
  tone?: "accent" | "ok" | "warn" | "bad" | "muted";
  active?: boolean;
  /** Packets in flight; bumping the key restarts the animation. */
  pulse?: number;
  variant?: "elbow" | "straight";
  [k: string]: unknown;
};

const P = (id: string, type: Port["type"], side: Side, extra: Partial<Port> = {}): Port => ({ id, type, side, ...extra });
const IN_L = P("in", "target", "left");
const OUT_R = P("out", "source", "right");

const PIPE = 340;
const STEP = 300;
const Y = 150;
export const GROUP_X = 4 * PIPE - 10;
export const GROUP_Y = 0;
export const GROUP_W = 40 + 2 * STEP + 236 + 40;
export const GROUP_H = 610;
const TOP = 86;
const BOTTOM = 318;

function card(id: NodeId, x: number, y: number, data: Omit<CardData, "status">, parentId?: string): Node<CardData> {
  return {
    id,
    type: "card",
    position: { x, y },
    data: { ...data, status: "idle", showPorts: true } as CardData,
    ...(parentId ? { parentId, extent: "parent" as const } : {}),
  };
}

export function initialNodes(): Node[] {
  return [
    card("telemetry", 0, Y, {
      kind: "trigger",
      icon: "hard-drive",
      title: "Daily SMART telemetry",
      subtitle: "Backblaze drive stats · runs daily",
      ports: [OUT_R, P("fail", "source", "bottom")],
    }),
    card("features", PIPE, Y, {
      kind: "data",
      icon: "table",
      title: "Feature builder",
      subtitle: "10 SMART counters → 246 features",
      ports: [IN_L, OUT_R],
    }),
    card("model", 2 * PIPE, Y, {
      kind: "model",
      icon: "brain",
      title: "Failure model",
      subtitle: "Frozen scorer · risk per drive",
      ports: [IN_L, OUT_R],
    }),
    card("filter", 3 * PIPE, Y, {
      kind: "if",
      icon: "split",
      title: "Risk filter",
      subtitle: "Score at or above watch line?",
      ports: [IN_L, P("risk", "source", "right", { label: "at risk", tone: "warn" }), P("ok", "source", "bottom", { label: "healthy", tone: "ok" })],
    }),
    card("noaction", 3 * PIPE, Y + 250, {
      kind: "noop",
      icon: "circle-check",
      title: "No action",
      subtitle: "Healthy drives keep serving",
      ports: [P("in", "target", "top")],
    }),
    {
      id: "loop",
      type: "group",
      position: { x: GROUP_X, y: GROUP_Y },
      data: { title: "Agent loop", subtitle: "one cycle per drive, highest risk first" },
      style: { width: GROUP_W, height: GROUP_H },
      draggable: false,
    },
    card(
      "monitor",
      40,
      TOP,
      { kind: "agent", icon: "eye", title: "Observe", subtitle: "Monitor · take the next drive", ports: [IN_L, OUT_R, P("loop", "target", "bottom")] },
      "loop",
    ),
    card("analyze", 40 + STEP, TOP, { kind: "agent", icon: "activity", title: "Analyze", subtitle: "Read its risk score", ports: [IN_L, OUT_R] }, "loop"),
    card(
      "plan",
      40 + 2 * STEP,
      TOP,
      { kind: "agent", icon: "list-checks", title: "Plan action", subtitle: "Score → watch, cordon, migrate or drain", ports: [IN_L, P("out", "source", "bottom")] },
      "loop",
    ),
    card(
      "guardrails",
      40 + 2 * STEP,
      BOTTOM,
      {
        kind: "if",
        icon: "shield",
        title: "Guardrails",
        subtitle: "11 safety rules",
        ports: [P("in", "target", "top"), P("ok", "source", "left", { label: "allowed", tone: "ok" }), P("block", "source", "bottom", { label: "blocked", tone: "warn" })],
      },
      "loop",
    ),
    card(
      "execute",
      40 + STEP,
      BOTTOM,
      {
        kind: "agent",
        icon: "zap",
        title: "Execute action",
        subtitle: "Watch · cordon · migrate · drain",
        ports: [P("in", "target", "right"), P("out", "source", "left"), P("approved", "target", "bottom")],
      },
      "loop",
    ),
    card(
      "human",
      40 + STEP + 150,
      BOTTOM + 160,
      { kind: "human", icon: "user", title: "Human approval", subtitle: "Waits for a person", ports: [P("in", "target", "right"), P("out", "source", "left")] },
      "loop",
    ),
    card(
      "validate",
      40,
      BOTTOM,
      {
        kind: "agent",
        icon: "check-check",
        title: "Verify outcome",
        subtitle: "Post-action checks",
        ports: [P("in", "target", "right"), P("out", "source", "top"), P("ledger", "source", "bottom")],
      },
      "loop",
    ),
    card("ledger", GROUP_X + 40 + 118 - 158, GROUP_Y + GROUP_H + 70, {
      kind: "output",
      icon: "book",
      title: "Outcome ledger",
      subtitle: "Prevented · unplanned · savings",
      ports: [P("in", "target", "top"), P("fail", "target", "left")],
    }),
  ];
}

function edge(id: string, source: NodeId, sh: string, target: NodeId, th: string, data: EdgeData = {}): Edge<EdgeData> {
  return { id, source, target, sourceHandle: sh, targetHandle: th, type: "flow", data };
}

export function initialEdges(): Edge[] {
  return [
    edge("telemetry-features", "telemetry", "out", "features", "in"),
    edge("features-model", "features", "out", "model", "in"),
    edge("model-filter", "model", "out", "filter", "in"),
    edge("filter-monitor", "filter", "risk", "monitor", "in"),
    edge("filter-noaction", "filter", "ok", "noaction", "in"),
    edge("monitor-analyze", "monitor", "out", "analyze", "in"),
    edge("analyze-plan", "analyze", "out", "plan", "in"),
    edge("plan-guardrails", "plan", "out", "guardrails", "in"),
    edge("guardrails-execute", "guardrails", "ok", "execute", "in"),
    edge("guardrails-human", "guardrails", "block", "human", "in", { variant: "elbow" }),
    edge("human-execute", "human", "out", "execute", "approved", { variant: "elbow" }),
    edge("execute-validate", "execute", "out", "validate", "in"),
    edge("validate-monitor", "validate", "out", "monitor", "loop", { variant: "straight" }),
    edge("validate-ledger", "validate", "ledger", "ledger", "in", { variant: "straight" }),
    edge("telemetry-ledger", "telemetry", "fail", "ledger", "fail", { variant: "elbow" }),
  ];
}
