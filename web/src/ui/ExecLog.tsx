import { useEffect, useRef } from "react";
import { ChevronDown, ChevronUp } from "lucide-react";
import type { LogEntry } from "../flow/player";
import { ICONS } from "../flow/icons";
import { fmtDate } from "../api";

const NODE_ICON: Record<string, string> = {
  telemetry: "hard-drive",
  features: "table",
  model: "brain",
  filter: "split",
  noaction: "circle-check",
  monitor: "eye",
  analyze: "activity",
  plan: "list-checks",
  guardrails: "shield",
  execute: "zap",
  human: "user",
  validate: "check-check",
  ledger: "book",
};

export function ExecLog({
  entries,
  open,
  onToggle,
  onPick,
}: {
  entries: LogEntry[];
  open: boolean;
  onToggle: () => void;
  onPick: (e: LogEntry) => void;
}) {
  const body = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (body.current) body.current.scrollTop = body.current.scrollHeight;
  }, [entries.length]);
  return (
    <div className={`log ${open ? "open" : ""}`}>
      <button className="log-head" onClick={onToggle}>
        <span className="log-title">Executions</span>
        <span className="log-count">{entries.length.toLocaleString()} steps</span>
        <span className="log-note">
          Listed in the order the recorded run made them. Times are the engine's simulated clock (12 min per action), not measured durations.
        </span>
        {open ? <ChevronDown size={16} /> : <ChevronUp size={16} />}
      </button>
      {open ? (
        <div className="log-body" ref={body}>
          {entries.length === 0 ? (
            <div className="log-empty">Press Execute workflow to run the first day.</div>
          ) : (
            <table className="log-tbl">
              <tbody>
                {entries.map((e) => {
                  const Icon = ICONS[NODE_ICON[e.node]];
                  return (
                    <tr key={e.seq} onClick={() => onPick(e)}>
                      <td className="l-seq">{e.seq}</td>
                      <td className="l-date">{fmtDate(e.date)}</td>
                      <td className="l-clock">{e.clock}</td>
                      <td className="l-node">
                        <span className={`l-dot s-${e.status}`} />
                        {Icon ? <Icon size={13} /> : null}
                        {e.title}
                      </td>
                      <td className="l-msg">{e.message}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          )}
        </div>
      ) : null}
    </div>
  );
}
