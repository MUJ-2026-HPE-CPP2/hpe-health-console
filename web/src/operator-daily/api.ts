export type DailyAction = {
  action_id: string;
  upload_id: string;
  date: string;
  drive_id: string;
  site?: string | null;
  risk: number;
  feature_confidence: number;
  feature_maturity: string;
  action_tier: string;
  action: string;
  status: string;
  approval_required: boolean;
  previous_action_date?: string;
  previous_upload_id?: string;
  guardrails?: { passed?: boolean; violations?: { rule_id: string; severity: string; message: string }[] };
  rationale?: string;
  simulated: boolean;
};
export type DailyActionsPayload = {
  upload_id?: string;
  date?: string | null;
  model_version?: string;
  feature_version?: number;
  simulation_only?: boolean;
  actions: DailyAction[];
};

export type Kpis = {
  drive_logs: number;
  healthy: number;
  at_risk: number;
  actions: number;
  watch: number;
  stop_writes: number;
  move_data: number;
  retire: number;
  protective: number;
  pending_approval: number;
  queued_tomorrow: number;
};
export type QueueRow = {
  drive_id: string;
  site: string | null;
  model: string | null;
  risk: number | null;
  kind: string;
  action: string;
  status: string;
  hold_reason: string | null;
  requested: string | null;
  vault?: string | null;
  pod?: number | null;
  capacity_tb?: number | null;
};
export type SiteRow = { site: string; at_risk: number; drive_logs: number; share: number };
export type LogRow = {
  drive_id: string;
  site: string | null;
  model: string | null;
  risk: number | null;
  reallocated_sectors: number | null;
  pending_sectors: number | null;
  offline_uncorrectable: number | null;
  reported_uncorrectable: number | null;
  power_on_hours: number | null;
};
export type Outcomes = {
  failures: number;
  prevented: number;
  no_warning: number;
  late_failures: number;
  warned_failures: number;
  false_alarms: number;
};
export type DayData = {
  index: number;
  date: string;
  kpis: Kpis;
  approvals: QueueRow[];
  sites: SiteRow[];
  queue: QueueRow[];
  drive_logs_sample: LogRow[];
  outcomes: Outcomes;
  scores_available: boolean;
};
export type Meta = {
  dates: string[];
  default_date: string;
  thresholds: Record<string, number>;
  actions_per_day: number;
  sample: boolean;
  sites: string[];
  quarter_summary: Record<string, number> | null;
};
export type HistoryDay = {
  index: number;
  date: string;
  drive_logs: number;
  at_risk: number;
  actions: number;
  pending_approval: number;
  queued_tomorrow: number;
  failures: number;
  prevented: number;
};
export type DriveData = {
  drive: {
    drive_id: string;
    site: string | null;
    vault: string | null;
    pod: number | null;
    slot: number | null;
    model: string | null;
    capacity_tb: number | null;
    failure_date: string | null;
  };
  date: string;
  status: string;
  reported: boolean;
  log: LogRow | null;
  risk: number | null;
  watch_line: number;
  earlier_watch: string | null;
  decision: { action: string | null; status: string | null; hold_reason: string | null; pending?: boolean; requested?: string };
  history: { date: string; kind: string; text: string; risk: number | null }[];
};

async function get<T>(path: string): Promise<T> {
  const r = await fetch(path);
  if (!r.ok) throw new Error(`${r.status}`);
  return (await r.json()) as T;
}

export const ops = {
  meta: () => get<Meta>("/api/operator/meta"),
  day: (d: string) => get<DayData>(`/api/operator/day/${d}`),
  logs: (d: string, p: Record<string, string | number>) =>
    get<{ total: number; page: number; size: number; rows: LogRow[] }>(
      `/api/operator/logs/${d}?${new URLSearchParams(Object.entries(p).map(([k, v]) => [k, String(v)]))}`,
    ),
  history: () => get<{ days: HistoryDay[]; quarter_summary: Record<string, number> | null }>("/api/operator/history"),
  drive: (id: string, d: string) => get<DriveData>(`/api/operator/drive/${encodeURIComponent(id)}?day=${d}`),
};

export const fmt = (n: number | null | undefined) =>
  n === null || n === undefined ? "–" : n.toLocaleString("en-US");
export const risk6 = (n: number | null | undefined) => (n === null || n === undefined ? "–" : n.toFixed(6));

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

export function longDate(iso: string): string {
  const [y, m, d] = iso.split("-").map(Number);
  return `${d} ${MONTHS[m - 1]} ${y}`;
}
export function weekdayDate(iso: string): string {
  const [y, m, d] = iso.split("-").map(Number);
  return new Date(Date.UTC(y, m - 1, d)).toLocaleDateString("en-GB", {
    weekday: "long",
    day: "numeric",
    month: "long",
    year: "numeric",
    timeZone: "UTC",
  });
}

export type ImportResult = {
  id: string;
  filename: string;
  accepted: boolean;
  errors?: string[];
  warnings?: string[];
  date?: string;
  rows_in_file?: number;
  drive_logs?: number;
  drives?: number;
  models?: number;
  sites?: { site: string; drive_logs: number }[];
  site_breakdown?: { site: string; drive_logs: number; scored?: number; at_risk?: number }[];
  columns_in_file?: number;
  core_smart_present?: string[];
  context_smart_present?: string[];
  location_present?: string[];
  coverage?: Record<string, number>;
  mapped_columns?: string[];
  mapped_rows?: number;
  recorded_backblaze_day?: boolean;
  received_at?: string;
  history?: { required_days: number; prior_days_on_disk: number; from: string; to: string };
  scoring?: {
    status: string;
    reason?: string | null;
    imported_drives?: number;
    scored_drives?: number;
    not_scored_drives?: number;
    at_risk?: number;
    healthy_scored?: number;
    watch_line?: number;
    elapsed_s?: number;
    scorer?: string;
    recorded_check?: { recorded_drives: number; matched_drives: number; max_abs_difference: number | null; same: boolean };
    recorded_day?: { index: number; actions: number; watch: number; protective: number; pending_approval: number; queued_tomorrow: number };
    agent?: { status: string; actions?: number; pending_approval?: number; blocked?: number; reason?: string };
  };
};

export async function uploadDaily(file: File): Promise<ImportResult> {
  const r = await fetch(`/api/intake/upload?filename=${encodeURIComponent(file.name)}`, {
    method: "POST",
    body: file,
  });
  if (!r.ok) throw new Error(`upload failed (${r.status})`);
  return (await r.json()) as ImportResult;
}
export const intakeApi = {
  list: () => get<(Partial<ImportResult> & { scoring_status?: string })[]>("/api/intake"),
  get: (id: string) => get<ImportResult>(`/api/intake/${id}`),
  score: async (id: string) => {
    const r = await fetch(`/api/intake/${id}/score`, { method: "POST" });
    return (await r.json()) as ImportResult;
  },
  logs: (id: string, page: number, size: number, q = "", site = "") => {
    const params = new URLSearchParams({ page: String(page), size: String(size) });
    if (q) params.set("q", q);
    if (site) params.set("site", site);
    return get<{ total: number; rows: Record<string, string | number | null>[]; scored: boolean }>(
      `/api/intake/${id}/logs?${params.toString()}`,
    );
  },
  actions: (id: string) => get<DailyActionsPayload>(`/api/intake/${id}/actions`),
  decideAction: async (id: string, actionId: string, approve: boolean) => {
    const r = await fetch(`/api/intake/${id}/actions/${encodeURIComponent(actionId)}/decision`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        approve,
        operator_id: "operator-console",
        reason_code: approve ? "operator_approved" : "operator_declined",
        comment: approve ? "Approved in daily-upload console" : "Declined in daily-upload console",
      }),
    });
    if (!r.ok) throw new Error(`approval update failed (${r.status})`);
    return (await r.json()) as DailyAction;
  },
};
