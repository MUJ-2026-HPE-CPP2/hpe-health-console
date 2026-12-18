import type { Cycle, Flow, Ledger } from "../types";
import { money, plural } from "../api";
import type { EdgeData, NodeId, Status } from "./graph";

export type NodePatch = { status?: Status; detail?: string; badge?: string };
export type LogEntry = {
  seq: number;
  date: string;
  clock: string;
  node: NodeId;
  title: string;
  message: string;
  status: Status;
  drive?: string;
};

export type Step = {
  nodes: Partial<Record<NodeId, NodePatch>>;
  /** Edges that carry packets during this step; their labels persist for the day. */
  edges: Record<string, Partial<EdgeData>>;
  log?: Omit<LogEntry, "seq" | "date">;
  ms: number;
  cycle?: { index: number; total: number; drive: string } | null;
  ledger?: Ledger;
  /** Playback stops here (a guardrail sent a drive to a person). */
  holdForHuman?: boolean;
  /** A new drive enters the loop: clear the previous drive's labels inside the loop. */
  newCycle?: boolean;
};

const TITLES: Record<NodeId, string> = {
  telemetry: "Daily SMART telemetry",
  features: "Feature builder",
  model: "Failure model",
  filter: "Risk filter",
  noaction: "No action",
  loop: "Agent loop",
  monitor: "Observe",
  analyze: "Analyze",
  plan: "Plan action",
  guardrails: "Guardrails",
  execute: "Execute action",
  human: "Human approval",
  validate: "Verify outcome",
  ledger: "Outcome ledger",
};

const TIER_VERB: Record<string, string> = { warn: "watch", cordon: "cordon", migrate: "migrate", drain: "drain" };
const CYCLE_NODES: NodeId[] = ["monitor", "analyze", "plan", "guardrails", "execute", "human", "validate"];

const strip = (s: string | null | undefined) => (s ?? "").replace(" · guardrails ✓", "");
const DONE: Record<string, string> = { warn: "watch notice", cordon: "cordoned", migrate: "migrated", drain: "drained" };
const pf = (p: number | null) => (p === null ? "—" : p.toFixed(3));

function log(node: NodeId, clock: string, message: string, status: Status = "success", drive?: string): Step["log"] {
  return { node, clock, title: TITLES[node], message, status, drive };
}

function resetCycle(): Step["nodes"] {
  const out: Step["nodes"] = {};
  for (const n of CYCLE_NODES) if (n !== "human") out[n] = { status: "idle", detail: undefined };
  return out;
}

/** The engine's day, as a sequence of canvas steps. `perDay` caps how many cycles play one by one. */
export function buildDay(f: Flow, perDay: number): Step[] {
  const c = f.counts;
  const s: Step[] = [];
  const at = "start of day";

  s.push({
    nodes: { telemetry: { status: "running", detail: `${plural(c.reported, "drive")} reported`, badge: `${c.reported.toLocaleString()} items` } },
    edges: {},
    ms: 520,
  });
  s.push({
    nodes: { telemetry: { status: "success" }, features: { status: "running", detail: "Rolling 7 / 14 / 30-day windows" } },
    edges: { "telemetry-features": { label: plural(c.reported, "item"), active: true } },
    log: log("telemetry", at, `${plural(c.reported, "drive")} reported SMART counters for ${f.date}`),
    ms: 700,
  });
  if (c.failures_today > 0) {
    s.push({
      nodes: { ledger: { status: "running" } },
      edges: { "telemetry-ledger": { label: `${plural(c.failures_today, "failure")} landed`, tone: "bad", active: true } },
      log: log(
        "ledger",
        at,
        `${plural(c.failures_today, "drive")} failed today: ` +
          f.outcomes.filter((o) => ["prevented", "warned_failure", "surprise", "late_failure"].includes(o.kind)).map((o) => `${o.drive_id} (${o.outcome.toLowerCase()})`).join(", "),
        "error",
      ),
      ms: 700,
    });
  }
  s.push({
    nodes: { features: { status: "success", detail: "246 features per drive", badge: `${c.scored.toLocaleString()} items` }, model: { status: "running", detail: "Scoring each drive" } },
    edges: { "features-model": { label: plural(c.scored, "item"), active: true } },
    log: log("features", at, `Built 246 features per drive from 10 SMART counters`),
    ms: 700,
  });
  s.push({
    nodes: {
      model: { status: "success", detail: `${plural(c.scored, "drive")} scored`, badge: `${c.scored.toLocaleString()} items` },
      filter: { status: "running", detail: `Watch line ${f.thresholds.warn.toFixed(3)}` },
    },
    edges: { "model-filter": { label: plural(c.scored, "score"), active: true } },
    log: log("model", at, `Scored ${plural(c.scored, "drive")}; ${c.at_risk.toLocaleString()} at or above the watch line`),
    ms: 700,
  });
  s.push({
    nodes: {
      filter: { status: "success", detail: `${c.at_risk.toLocaleString()} at risk · ${c.healthy.toLocaleString()} healthy`, badge: `${c.scored.toLocaleString()} items` },
      noaction: { status: "success", detail: `${plural(c.healthy, "drive")} below the watch line`, badge: `${c.healthy.toLocaleString()} items` },
      monitor: { status: "running", detail: `${c.at_risk.toLocaleString()} at risk to look at` },
    },
    edges: {
      "filter-monitor": { label: `${c.at_risk.toLocaleString()} at risk`, tone: c.at_risk ? "warn" : "muted", active: c.at_risk > 0 },
      "filter-noaction": { label: `${c.healthy.toLocaleString()} healthy`, tone: "ok", active: c.healthy > 0 },
    },
    log: log("filter", at, `${c.at_risk.toLocaleString()} at risk go to the agent, ${c.healthy.toLocaleString()} healthy need nothing`),
    ms: 900,
  });

  const cycles = f.cycles;
  const solo = cycles.slice(0, perDay);
  const rest = cycles.slice(perDay);
  const total = c.cycles;

  if (total === 0) {
    s.push({
      nodes: {
        monitor: {
          status: "success",
          detail: c.at_risk ? "Nothing new: at-risk drives already handled" : "Nothing at risk today",
          badge: "0 cycles",
        },
      },
      edges: {},
      log: log(
        "monitor",
        "agent",
        c.at_risk
          ? `No new decisions: all ${plural(c.at_risk, "drive")} at risk already have an action, a watch notice or a decision pending`
          : "No drive at risk, the agent has nothing to do",
      ),
      ms: 800,
    });
  }

  solo.forEach((cy, k) => s.push(...cycleSteps(cy, k, total, k === 0)));

  if (rest.length) {
    const ex = rest.filter((r) => r.route === "executed").length;
    const w = rest.filter((r) => r.route === "watch").length;
    const b = rest.filter((r) => r.route === "blocked").length;
    s.push({
      nodes: {
        ...resetCycle(),
        monitor: { status: "success", detail: `+${rest.length.toLocaleString()} more cycles` },
        execute: { status: "success", detail: `${ex} acted · ${w} watch` },
        human: b ? { status: "warning", detail: `${b} more waiting for a person` } : { status: "idle" },
        validate: { status: "success" },
      },
      edges: {
        "validate-monitor": { label: `+${rest.length.toLocaleString()} cycles`, active: true },
        "guardrails-execute": { active: true },
        ...(b ? { "guardrails-human": { active: true, tone: "warn" as const } } : {}),
      },
      cycle: { index: total, total, drive: "" },
      log: log("monitor", "agent", `Fast-forwarded ${plural(rest.length, "more cycle")}: ${ex} acted, ${w} watch, ${b} sent to a person`),
      ms: 900,
    });
  }

  if (c.deferred > 0) {
    s.push({
      nodes: { monitor: { status: "warning", detail: `${plural(c.deferred, "drive")} wait for capacity` } },
      edges: {},
      log: log("monitor", "agent", `Daily action limit reached; ${plural(c.deferred, "drive")} at risk wait for tomorrow`, "warning"),
      ms: 700,
    });
  }

  const nonFail = f.outcomes.filter((o) => !["prevented", "warned_failure", "surprise", "late_failure"].includes(o.kind));
  s.push({
    nodes: { ledger: { status: "running" } },
    edges: { "validate-ledger": { label: `${plural(c.executed + c.watch, "action")} · ${plural(nonFail.length, "outcome")}`, active: true } },
    ms: 700,
  });
  const L = f.ledger;
  s.push({
    nodes: {
      ledger: {
        status: "success",
        detail: `${L.prevented} prevented · ${L.unplanned} unplanned · ${money(L.net_savings)}`,
        badge: `${(f.outcomes.length + c.executed + c.watch).toLocaleString()} items`,
      },
    },
    edges: {},
    ledger: L,
    log: log(
      "ledger",
      "end of day",
      [
        nonFail.length ? nonFail.map((o) => `${o.drive_id}: ${o.outcome.toLowerCase()}`).join(", ") : "No action outcomes resolved today",
        `running total ${L.prevented} prevented, ${L.unplanned} unplanned, ${L.false_alarms} false alarms, net savings ${money(L.net_savings)}`,
      ].join(" · "),
    ),
    ms: 900,
  });
  return s;
}

function cycleSteps(cy: Cycle, k: number, total: number, first: boolean): Step[] {
  const t = cy.sim_time;
  const id = cy.drive_id;
  const where = [cy.datacenter, cy.vault !== null && cy.vault !== undefined ? `vault ${cy.vault}` : null].filter(Boolean).join(" · ");
  const cycle = { index: k + 1, total, drive: id };
  const into: Step["edges"] = first ? {} : { "validate-monitor": { label: "next drive", active: true } };
  const steps: Step[] = [];

  if (cy.phase === "review") {
    const ok = cy.route === "approved";
    steps.push({
      nodes: { ...resetCycle(), human: { status: ok ? "running" : "warning", detail: `Drive ${id} · ${TIER_VERB[cy.tier ?? ""] ?? cy.tier} ${cy.route}` } },
      edges: { ...into },
      cycle,
      newCycle: true,
      log: log("human", t, `Drive ${id}: the ${cy.tier} held back yesterday was ${cy.route}${cy.detail ? ` (${cy.detail})` : ""}`, ok ? "success" : "warning", id),
      ms: 1000,
    });
    if (ok) {
      steps.push({
        nodes: { human: { status: "success" }, execute: { status: "running", detail: `Drive ${id}` } },
        edges: { "human-execute": { label: "approved", tone: "ok", active: true } },
        cycle,
        ms: 700,
      });
      steps.push({
        nodes: { execute: { status: "success", detail: `Drive ${id} · ${DONE[cy.tier ?? ""] ?? ""} after approval` }, validate: { status: "running", detail: `Drive ${id}` } },
        edges: { "execute-validate": { label: TIER_VERB[cy.tier ?? ""] ?? "", active: true } },
        cycle,
        log: log("execute", t, `Drive ${id}: ${strip(cy.execute_detail)}`, "success", id),
        ms: 700,
      });
      steps.push({
        nodes: { validate: { status: "success", detail: `Drive ${id} · action recorded` } },
        edges: {},
        cycle,
        ms: 450,
      });
    }
    return steps;
  }

  const verb = TIER_VERB[cy.tier ?? ""] ?? cy.tier ?? "";
  steps.push({
    nodes: { ...resetCycle(), monitor: { status: "running", detail: `Drive ${id}${where ? ` · ${where}` : ""}` } },
    edges: { ...into },
    cycle,
    newCycle: true,
    ms: 520,
  });
  steps.push({
    nodes: { monitor: { status: "success" }, analyze: { status: "running", detail: `Drive ${id}` } },
    edges: { "monitor-analyze": { label: `drive ${id}`, active: true } },
    cycle,
    log: log("monitor", t, `Picked drive ${id}${cy.model ? ` (${cy.model}${where ? `, ${where}` : ""})` : ""}`, "success", id),
    ms: 460,
  });
  steps.push({
    nodes: { analyze: { status: "success", detail: `Risk ${pf(cy.p_fail)} · ${cy.level ?? ""}` }, plan: { status: "running" } },
    edges: { "analyze-plan": { label: `risk ${pf(cy.p_fail)}`, active: true } },
    cycle,
    log: log("analyze", t, `Drive ${id} risk ${pf(cy.p_fail)}, level: ${cy.level}`, "success", id),
    ms: 460,
  });
  steps.push({
    nodes: { plan: { status: "success", detail: verb === "watch" ? "Watch notice" : `Propose ${verb}` }, guardrails: { status: "running", detail: "Checking 11 rules" } },
    edges: { "plan-guardrails": { label: verb, active: true } },
    cycle,
    log: log("plan", t, verb === "watch" ? `Drive ${id}: below the action line, plan a watch notice` : `Drive ${id}: propose ${verb}`, "success", id),
    ms: 460,
  });

  if (cy.route === "blocked") {
    steps.push({
      nodes: {
        guardrails: { status: "warning", detail: `Blocked: ${cy.rules}` },
        human: { status: "warning", detail: `Drive ${id} · ${verb} on hold`, badge: "waiting" },
      },
      edges: { "guardrails-human": { label: cy.rules ?? "blocked", tone: "warn", active: true } },
      cycle,
      log: log("guardrails", t, `Drive ${id}: ${cy.detail ?? "blocked"}. The ${verb} waits for a person`, "warning", id),
      holdForHuman: true,
      ms: 1500,
    });
    return steps;
  }

  steps.push({
    nodes: { guardrails: { status: "success", detail: "All rules pass" }, execute: { status: "running", detail: `Drive ${id}` } },
    edges: { "guardrails-execute": { label: "allowed", tone: "ok", active: true } },
    cycle,
    log: log("guardrails", t, `Drive ${id}: guardrails passed`, "success", id),
    ms: 460,
  });
  const did = cy.route === "watch" ? "flagged for watch, no data moved" : strip(cy.detail);
  steps.push({
    nodes: { execute: { status: "success", detail: `Drive ${id} · ${DONE[cy.tier ?? ""] ?? did}` }, validate: { status: "running", detail: `Drive ${id}` } },
    edges: { "execute-validate": { label: verb, active: true } },
    cycle,
    log: log("execute", t, `Drive ${id}: ${did}`, "success", id),
    ms: 520,
  });
  steps.push({
    nodes: { validate: { status: "success", detail: `Drive ${id} · recorded` } },
    edges: {},
    cycle,
    ms: 380,
  });
  return steps;
}
