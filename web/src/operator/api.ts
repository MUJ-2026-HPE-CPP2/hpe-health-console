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
  scoringNotice?: string | null;
  outcomesNote?: string | null;
  simulationOnly?: boolean;
  scorer?: string | null;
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
  failures: number | string;
  prevented: number | string;
  source?: string;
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
  duplicate?: boolean;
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
    mode?: string;
    scorer?: string;
    simulation_only?: boolean;
    scoring_notice?: string;
    recorded_check?: {
      recorded_drives: number;
      matched_drives: number;
      max_abs_difference: number | null;
      median_abs_difference?: number | null;
      correlation?: number | null;
      same: boolean;
      note?: string | null;
    };
    recorded_day?: { index: number; actions: number; watch: number; protective: number; pending_approval: number; queued_tomorrow: number };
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
  logs: (id: string, page: number, size: number) =>
    get<{ total: number; rows: Record<string, string | number | null>[]; scored: boolean }>(
      `/api/intake/${id}/logs?page=${page}&size=${size}`,
    ),
};


export type DailyDate = { date: string; upload_id: string; filename?: string; scoring_status?: string };
export type DailyHistoryDay = HistoryDay & { source: "daily_upload"; scoring_status: string; simulation_only: boolean };
export type DailyDayData = {
  date: string;
  source: "daily_upload";
  simulation_only: boolean;
  scorer?: string | null;
  scoring_status: string;
  scoring_notice: string;
  kpis: Record<string, number>;
  queue: Array<Record<string, unknown>>;
  approvals: Array<Record<string, unknown>>;
  sites: SiteRow[];
  drive_logs_sample: Array<Record<string, unknown>>;
  outcomes: Record<string, unknown>;
  feature_window: { days: number; prior_history_days_available: number };
};
export const dailyOps = {
  dates: () => get<DailyDate[]>("/api/daily/dates"),
  day: (d: string) => get<DailyDayData>(`/api/daily/day/${encodeURIComponent(d)}`),
  logs: (d: string, p: Record<string, string | number>) =>
    get<{ total: number; page: number; size: number; rows: Record<string, unknown>[]; scored: boolean }>(
      `/api/daily/logs/${encodeURIComponent(d)}?${new URLSearchParams(Object.entries(p).map(([k, v]) => [k, String(v)]))}`,
    ),
  history: () => get<{ days: DailyHistoryDay[] }>("/api/daily/history"),
};

export function adaptDailyDay(d: DailyDayData): DayData {
  const queue: QueueRow[] = d.queue.map((r) => {
    const action = String(r.action ?? "No action");
    const kind = action === "Watch" ? "warn" : action === "Stop writes" ? "cordon" : action === "Move data" ? "migrate" : action === "Retire drive" ? "drain" : "review_requested";
    return {
      drive_id: String(r.drive_id ?? ""),
      site: (r.site as string | null) ?? null,
      model: (r.model as string | null) ?? null,
      risk: (r.risk as number | null) ?? null,
      kind,
      action,
      status: String(r.status ?? "Simulation only — not executed"),
      hold_reason: (r.hold_reason as string | null) ?? null,
      requested: null,
    };
  });
  const approvals: QueueRow[] = d.approvals.map((r) => {
    const row = queue.find((q) => q.drive_id === r.drive_id);
    return row ?? {
      drive_id: String(r.drive_id ?? ""), site: (r.site as string | null) ?? null,
      model: (r.model as string | null) ?? null, risk: (r.risk as number | null) ?? null,
      kind: "review_requested", action: String(r.action ?? "Approval required"),
      status: String(r.status ?? "Pending (simulation)"),
      hold_reason: (r.hold_reason as string | null) ?? "Simulation only", requested: null,
    };
  });
  return {
    index: 0, date: d.date,
    kpis: {
      drive_logs: Number(d.kpis.drive_logs ?? 0),
      healthy: Number(d.kpis.healthy ?? 0),
      at_risk: Number(d.kpis.at_risk ?? 0),
      actions: Number(d.kpis.actions ?? 0),
      watch: Number(d.kpis.watch ?? 0),
      stop_writes: 0, move_data: 0, retire: 0,
      protective: Number(d.kpis.protective ?? 0),
      pending_approval: Number(d.kpis.pending_approval ?? 0),
      queued_tomorrow: Number(d.kpis.queued_tomorrow ?? 0),
    },
    approvals, sites: d.sites, queue,
    drive_logs_sample: d.drive_logs_sample.map((r) => ({
      drive_id: String(r.drive_id ?? ""),
      site: (r.site as string | null) ?? null,
      model: (r.model as string | null) ?? null,
      risk: (r.risk as number | null) ?? null,
      reallocated_sectors: (r.reallocated_sectors as number | null) ?? null,
      pending_sectors: (r.pending_sectors as number | null) ?? null,
      offline_uncorrectable: null, reported_uncorrectable: null, power_on_hours: null,
    })),
    outcomes: { failures: 0, prevented: 0, no_warning: 0, late_failures: 0, warned_failures: 0, false_alarms: 0 },
    scores_available: d.scoring_status === "done",
    simulationOnly: d.simulation_only,
    scorer: d.scorer ?? null,
    scoringNotice: d.scoring_notice,
    outcomesNote:
      d.scoring_status === "done"
        ? "Failures and prevented failures are not modelled for an uploaded day."
        : d.scoring_notice || "Not scored.",
  };
}
