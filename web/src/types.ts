export type Meta = {
  title: string;
  scorer: string;
  sample: boolean;
  bundle_dir: string;
  scores_available: boolean;
  dates: string[];
  thresholds: Record<string, number>;
  settings: Record<string, unknown>;
  n_drives: number;
  git_sha: string | null;
};

export type Row = Record<string, string | number | boolean | null>;

export type Cycle = {
  phase: "review" | "decide";
  drive_id: string;
  drive_idx: number;
  p_fail: number | null;
  level?: string;
  tier: string | null;
  route: "executed" | "watch" | "blocked" | "approved" | "rejected" | "expired";
  rules: string | null;
  detail: string | null;
  execute_detail?: string | null;
  sim_time: string;
  model: string | null;
  datacenter: string | null;
  vault: string | null;
  pod: number | null;
};

export type Outcome = {
  drive_id: string;
  drive_idx: number;
  outcome: string;
  kind: string;
  lead_days: number | null;
  detail: string | null;
  model: string | null;
  datacenter: string | null;
};

export type SmartAttr = { name: string; smart_id: number | null; label: string };

export type Ledger = {
  failures: number;
  prevented: number;
  unplanned: number;
  false_alarms: number;
  outcome_pending: number;
  avg_lead_days: number | null;
  reviews_approved: number;
  net_savings: number;
  reactive_cost: number;
  agent_cost: number;
};

export type Flow = {
  index: number;
  date: string;
  thresholds: Record<string, number>;
  counts: Record<string, number>;
  telemetry: { items: Row[]; note: string };
  features: {
    attributes: { error_counters: SmartAttr[]; context: SmartAttr[]; windows_days: number[]; context_delta_windows_days: number[]; source: string };
    present_in_cache: string[];
    note: string;
  };
  model: { items: Row[]; note: string };
  filter: { at_risk: Row[]; below: Row[]; deferred: number };
  cycles: Cycle[];
  outcomes: Outcome[];
  ledger: Ledger;
};

export type ModelCard = {
  name: string;
  folder: string;
  horizon_days: number;
  windows: Record<string, string>;
  features: number;
  stage1: { kind: string; trees: number };
  stage2: { kind: string; weight: number; trees: number | null }[];
  validation_drive_ap: number | null;
};

export type ModelInfo = { card: ModelCard | null; card_source: string };

export type Guardrails = {
  rules: { id: string; type: string; severity: string; description: string; params: Record<string, unknown> }[];
  stops_so_far: Record<string, number>;
};
