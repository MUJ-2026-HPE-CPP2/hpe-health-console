import { BaseEdge, EdgeLabelRenderer, Position, getBezierPath, getStraightPath, type Edge, type EdgeProps } from "@xyflow/react";
import type { EdgeData } from "./graph";

const R = 14;

/** One rounded corner: vertical then horizontal, or horizontal then vertical. */
function elbow(sx: number, sy: number, tx: number, ty: number, verticalFirst: boolean): string {
  const r = Math.min(R, Math.abs(tx - sx) / 2, Math.abs(ty - sy) / 2);
  const dx = tx > sx ? 1 : -1;
  const dy = ty > sy ? 1 : -1;
  if (verticalFirst) return `M ${sx} ${sy} L ${sx} ${ty - dy * r} Q ${sx} ${ty} ${sx + dx * r} ${ty} L ${tx} ${ty}`;
  return `M ${sx} ${sy} L ${tx - dx * r} ${sy} Q ${tx} ${sy} ${tx} ${sy + dy * r} L ${tx} ${ty}`;
}

export function FlowEdge(props: EdgeProps<Edge<EdgeData>>) {
  const { sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition, data, markerEnd, id } = props;
  const d = data ?? {};
  let path: string;
  let lx: number;
  let ly: number;
  if (d.variant === "elbow") {
    const vertical = sourcePosition === Position.Top || sourcePosition === Position.Bottom;
    path = elbow(sourceX, sourceY, targetX, targetY, vertical);
    const vLen = Math.abs(targetY - sourceY);
    const hLen = Math.abs(targetX - sourceX);
    if (vLen >= hLen) {
      lx = vertical ? sourceX : targetX;
      ly = (sourceY + targetY) / 2;
    } else {
      lx = (sourceX + targetX) / 2;
      ly = vertical ? targetY : sourceY;
    }
  } else if (d.variant === "straight") {
    [path, lx, ly] = getStraightPath({ sourceX, sourceY, targetX, targetY });
  } else {
    [path, lx, ly] = getBezierPath({ sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition, curvature: 0.3 });
    // sit the count above a flat edge so the moving packets stay visible
    if (Math.abs(targetY - sourceY) < 30 && sourcePosition === Position.Right) ly -= 15;
  }
  const tone = d.tone ?? "accent";
  const cls = `fe ${d.active ? "active" : ""} ${d.label ? "done" : ""} t-${tone}`;
  return (
    <>
      <BaseEdge id={id} path={path} markerEnd={markerEnd} className={cls} interactionWidth={18} />
      {d.active ? (
        <g key={d.pulse} className={`packets t-${tone}`}>
          {[0, 0.33, 0.66].map((b) => (
            <circle key={b} r={4.6}>
              <animateMotion dur="1.1s" begin={`${b * 1.1}s`} repeatCount="indefinite" path={path} />
            </circle>
          ))}
        </g>
      ) : null}
      {d.label ? (
        <EdgeLabelRenderer>
          <div
            className={`edge-label t-${tone} ${d.active ? "active" : ""} ${d.variant ?? ""}`}
            style={{ transform: `translate(-50%, -50%) translate(${lx}px, ${ly}px)` }}
          >
            {d.label}
          </div>
        </EdgeLabelRenderer>
      ) : null}
    </>
  );
}

export const edgeTypes = { flow: FlowEdge };
