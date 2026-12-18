import type { Cycle, Flow, Guardrails, ModelInfo, Row } from "./types";
import type { NodeId } from "./flow/graph";
import { money } from "./api";

export type Section = { title: string; rows: Row[]; note?: string; total?: number };
export type Panel = { input: Section[]; output: Section[]; about: { k: string; v: string }[] };

const cyc = (cs: Cycle[]): Row[] =>
  cs.map((c) => ({
    sim_time: c.sim_time,
    drive_id: c.drive_id,
    p_fail: c.p_fail === null ? null : Number(c.p_fail.toFixed(4)),
    level: c.level ?? null,
    tier: c.tier,
    route: c.route,
    rules: c.rules,
    detail: c.detail,
    datacenter: c.datacenter,
    vault: c.vault,
  }));

const CYCLE_NOTE =
  "One agent cycle per drive, highest score first, as the engine ran them. sim_time is the engine's simulated clock (12 minutes per action already taken that day), not a measured duration.";

export function panelFor(id: NodeId, f: Flow, model: ModelInfo | null, rails: Guardrails | null, scorer: string): Panel {
  const c = f.counts;
  const decided = f.cycles.filter((x) => x.phase === "decide");
  const settled = f.cycles.filter((x) => x.phase === "review");
  const atRisk: Section = { title: "At risk (score ≥ watch line)", rows: f.filter.at_risk, total: c.at_risk };
  const telem: Section = { title: "SMART counters per drive", rows: f.telemetry.items, note: f.telemetry.note, total: c.reported };
  const attrs = [...f.features.attributes.error_counters.map((a) => ({ ...a, family: "error counter", windows: "value, 7 / 14 / 30-day change and stats" })), ...f.features.attributes.context.map((a) => ({ ...a, family: "context", windows: "value, 7 / 30-day change" }))];
  const featSec: Section = {
    title: "Counters the features are built from",
    rows: attrs.map((a) => ({ smart_id: a.smart_id, name: a.name, label: a.label, family: a.family, windows: a.windows })),
    note: f.features.note,
  };
  const modelSec: Section = { title: "Risk score per drive", rows: f.model.items, note: f.model.note, total: c.scored };
  const card = model?.card;
  const th = f.thresholds;
  const thr = `watch ${th.warn.toFixed(3)} · cordon ${th.cordon.toFixed(3)} · migrate ${th.migrate.toFixed(3)} · drain ${th.drain.toFixed(3)}`;

  switch (id) {
    case "telemetry":
      return {
        input: [{ title: "Trigger", rows: [{ run: "daily", date: f.date }], note: "One run per replayed day of the recorded quarter." }],
        output: [telem],
        about: [
          { k: "Source", v: "Backblaze drive stats, one row per drive per day" },
          { k: "Drives today", v: c.reported.toLocaleString() },
        ],
      };
    case "features":
      return {
        input: [telem],
        output: [featSec],
        about: [
          { k: "Features", v: "246 per drive (configs/features.yaml)" },
          { k: "Counters", v: "6 error counters + 4 context counters" },
        ],
      };
    case "model":
      return {
        input: [{ ...featSec, title: "Feature families in" }],
        output: [modelSec],
        about: [
          { k: "Scorer in this recording", v: scorer },
          ...(card
            ? [
                { k: "Repo model", v: `${card.name} (${card.folder})` },
                { k: "Stages", v: `${card.stage1.kind} ${card.stage1.trees} trees → ${card.stage2.map((s) => `${s.kind} ${s.trees ?? "?"} trees × ${s.weight}`).join(" + ")}` },
                { k: "Horizon", v: `${card.horizon_days} days` },
                { k: "Validation drive AP", v: card.validation_drive_ap?.toFixed(3) ?? "—" },
                { k: "Card source", v: model?.card_source ?? "" },
              ]
            : []),
        ],
      };
    case "filter":
      return {
        input: [modelSec],
        output: [atRisk, { title: "Healthy (below watch line)", rows: f.filter.below, total: c.healthy, note: f.filter.below.length ? undefined : "Scores below the watch line are not in the recording; they need the score cache." }],
        about: [{ k: "Cut-offs", v: thr }],
      };
    case "noaction":
      return {
        input: [{ title: "Healthy drives", rows: f.filter.below, total: c.healthy, note: f.filter.below.length ? undefined : "Scores below the watch line are not in the recording; they need the score cache." }],
        output: [],
        about: [{ k: "What happens", v: "Nothing. The drive keeps serving and is scored again tomorrow." }],
      };
    case "loop":
    case "monitor":
    case "analyze":
    case "plan":
      return {
        input: [atRisk],
        output: [{ title: "Agent cycles today", rows: cyc(f.cycles), note: CYCLE_NOTE, total: c.cycles }],
        about: [
          { k: "Graph", v: "monitor → analyze → plan → (guardrails) → execute | human review → validate (src/agent/graph.py)" },
          { k: "Cut-offs", v: thr },
          { k: "Waiting for capacity", v: c.deferred.toLocaleString() },
        ],
      };
    case "guardrails":
      return {
        input: [{ title: "Proposed actions", rows: cyc(decided), total: decided.length, note: CYCLE_NOTE }],
        output: [
          { title: "Allowed", rows: cyc(decided.filter((x) => x.route !== "blocked")) },
          { title: "Blocked → human", rows: cyc(decided.filter((x) => x.route === "blocked")) },
          {
            title: "Rules (configs/guardrails.yaml)",
            rows: (rails?.rules ?? []).map((r) => ({ id: r.id, type: r.type, severity: r.severity, description: r.description, stops_so_far: rails?.stops_so_far[r.id] ?? 0 })),
          },
        ],
        about: [{ k: "Conflicts", v: "safety > operational > efficiency" }],
      };
    case "execute":
      return {
        input: [{ title: "Allowed or approved", rows: cyc(f.cycles.filter((x) => ["executed", "watch", "approved"].includes(x.route))) }],
        output: [
          {
            title: "Actions taken",
            rows: f.cycles
              .filter((x) => ["executed", "watch", "approved"].includes(x.route))
              .map((x) => ({ drive_id: x.drive_id, tier: x.tier, result: (x.route === "approved" ? x.execute_detail : x.detail) ?? "", sim_time: x.sim_time })),
          },
        ],
        about: [{ k: "Tiers", v: "watch (no data moved) · cordon (no new writes) · migrate (data copied off) · drain (data moved, drive out of service). The engine has no separate replace step: a failed drive is swapped as part of its outcome." }],
      };
    case "human":
      return {
        input: [{ title: "Sent by guardrails today", rows: cyc(decided.filter((x) => x.route === "blocked")) }],
        output: [{ title: "Decided at the start of today", rows: cyc(settled), note: "The replay settles held-back actions at the start of the next day." }],
        about: [
          { k: "Waiting now", v: c.reviews_pending.toLocaleString() },
          { k: "Approved so far", v: f.ledger.reviews_approved.toLocaleString() },
        ],
      };
    case "validate":
      return {
        input: [{ title: "Executed", rows: cyc(f.cycles.filter((x) => ["executed", "watch", "approved"].includes(x.route))) }],
        output: [{ title: "Recorded", rows: cyc(f.cycles.filter((x) => ["executed", "watch", "approved"].includes(x.route))), note: "The engine runs post-action checks (data integrity, service continuity, quorum after a drain) but the recording keeps only the finished action, not each check's result." }],
        about: [{ k: "Then", v: "back to Observe for the next drive" }],
      };
    case "ledger": {
      const L = f.ledger;
      return {
        input: [{ title: "Outcomes that resolved today", rows: f.outcomes.map((o) => ({ drive_id: o.drive_id, outcome: o.outcome, lead_days: o.lead_days, detail: o.detail, datacenter: o.datacenter })) }],
        output: [
          {
            title: "Running totals up to today",
            rows: [
              { metric: "Failures", value: L.failures },
              { metric: "Prevented (acted before it failed)", value: L.prevented },
              { metric: "Unplanned failures", value: L.unplanned },
              { metric: "False alarms", value: L.false_alarms },
              { metric: "Outcome still pending", value: L.outcome_pending },
              { metric: "Average warning (days)", value: L.avg_lead_days === null ? null : Number(L.avg_lead_days.toFixed(1)) },
              { metric: "Cost without the agent", value: money(L.reactive_cost) },
              { metric: "Cost with the agent", value: money(L.agent_cost) },
              { metric: "Net savings", value: money(L.net_savings) },
            ],
            note: "Savings use the recording's default costs (meta.json).",
          },
        ],
        about: [],
      };
    }
  }
}
