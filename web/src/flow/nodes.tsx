import { Handle, Position, type NodeProps, type Node } from "@xyflow/react";
import { Check, Loader2, Pause, X, Zap as Bolt } from "lucide-react";
import type { CardData, Port, Side } from "./graph";
import { ICONS } from "./icons";

const POS: Record<Side, Position> = { left: Position.Left, right: Position.Right, top: Position.Top, bottom: Position.Bottom };

function StatusMark({ status }: { status: CardData["status"] }) {
  if (status === "running") return <Loader2 className="st st-run spin" size={15} />;
  if (status === "success") return <Check className="st st-ok" size={15} strokeWidth={3} />;
  if (status === "warning") return <Pause className="st st-warn" size={14} strokeWidth={3} />;
  if (status === "error") return <X className="st st-bad" size={15} strokeWidth={3} />;
  return null;
}

function PortLabel({ p }: { p: Port }) {
  if (!p.label) return null;
  return <span className={`port-label side-${p.side} ${p.tone ?? ""}`}>{p.label}</span>;
}

export function CardNode({ data }: NodeProps<Node<CardData>>) {
  const d = data;
  const Icon = ICONS[d.icon];
  return (
    <div className={`card s-${d.status} k-${d.kind}`}>
      {d.kind === "trigger" ? (
        <div className="trigger-bolt" title="Trigger">
          <Bolt size={11} fill="currentColor" />
        </div>
      ) : null}
      <div className="card-head">
        <div className={`card-icon k-${d.kind}`}>{Icon ? <Icon size={18} strokeWidth={1.8} /> : null}</div>
        <div className="card-titles">
          <div className="card-title">{d.title}</div>
          <div className="card-sub">{d.subtitle}</div>
        </div>
        <StatusMark status={d.status} />
      </div>
      {d.stats ? null : (
        <div className={`card-detail ${d.detail ? "" : "empty"}`} title={d.detail ?? d.idle}>
          {d.detail ?? d.idle ?? "Waiting for data"}
        </div>
      )}
      {d.stats ? (
        <div className="card-stats">
          {d.stats.map((x) => (
            <div key={x.label} className="cs">
              <div className={`cs-v ${x.tone ?? ""}`}>{x.value}</div>
              <div className="cs-l">{x.label}</div>
            </div>
          ))}
        </div>
      ) : null}
      {d.badge ? <div className="card-badge">{d.badge}</div> : null}
      {d.ports.map((p) => (
        <Handle key={p.id} id={p.id} type={p.type} position={POS[p.side]} className={`h ${p.tone ? `h-${p.tone}` : ""}`} />
      ))}
      {d.showPorts && d.ports.map((p) => (
        <PortLabel key={`l-${p.id}`} p={p} />
      ))}
    </div>
  );
}

export function GroupNode({ data, selected }: NodeProps<Node<{ title: string; subtitle: string; active?: boolean; cycle?: string }>>) {
  return (
    <div className={`group ${data.active ? "active" : ""} ${selected ? "sel" : ""}`}>
      <div className="group-head">
        <span className="group-tag">Sub-workflow</span>
        <span className="group-title">{data.title}</span>
        <span className="group-sub">{data.subtitle}</span>
        {data.cycle ? <span className="group-cycle">{data.cycle}</span> : null}
      </div>
    </div>
  );
}

export const nodeTypes = { card: CardNode, group: GroupNode };
