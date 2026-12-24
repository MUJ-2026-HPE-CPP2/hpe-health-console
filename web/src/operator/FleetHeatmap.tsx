import { useEffect, useMemo, useRef, useState } from "react";
import { fmt, risk6 } from "./api";

type Layout = {
  n: number;
  width: number;
  height: number;
  labels: { name: string; row: number; drives: number }[];
  drive_id: string[];
  row: number[];
  col: number[];
  site: string[];
  model: (string | null)[];
};
type Heat = {
  date: string;
  scores: (number | null)[];
  reported: number;
  at_risk: number;
  drive_logs: number;
  watch_line: number;
  scores_available: boolean;
};

let layoutCache: Promise<Layout> | null = null;
const heatCache = new Map<string, Promise<Heat>>();
function loadLayout() {
  if (!layoutCache)
    layoutCache = fetch("/api/operator/fleet-layout").then((r) => r.json() as Promise<Layout>);
  return layoutCache;
}
function loadHeat(date: string, source: "q3_replay" | "daily_upload") {
  const key = `${source}:${date}`;
  if (!heatCache.has(key)) {
    if (heatCache.size > 8) heatCache.delete(heatCache.keys().next().value as string);
    const url =
      source === "daily_upload"
        ? `/api/daily/heatmap/${encodeURIComponent(date)}`
        : `/api/operator/heatmap/${date}`;
    heatCache.set(
      key,
      fetch(url).then((r) => r.json() as Promise<Heat>),
    );
  }
  return heatCache.get(key)!;
}

type RGB = [number, number, number];
const STOPS: [number, RGB][] = [
  [0, [232, 244, 239]],
  [0.5, [190, 226, 211]],
  [0.8, [253, 224, 138]],
  [0.9140876519214008, [240, 160, 48]],
  [0.9651255760731954, [226, 104, 42]],
  [0.995113541638829, [170, 38, 30]],
  [1, [120, 20, 18]],
];
const EMPTY: RGB = [226, 230, 230];

function colour(p: number, watch: number): RGB {
  // anchor the middle stop on the replay's watch line
  const stops = STOPS.map(([t, c], i) => (i === 3 ? ([watch, c] as [number, RGB]) : ([t, c] as [number, RGB])));
  if (p <= stops[0][0]) return stops[0][1];
  for (let i = 1; i < stops.length; i++) {
    if (p <= stops[i][0]) {
      const [t0, c0] = stops[i - 1];
      const [t1, c1] = stops[i];
      const f = (p - t0) / (t1 - t0 || 1);
      return [0, 1, 2].map((k) => Math.round(c0[k] + (c1[k] - c0[k]) * f)) as RGB;
    }
  }
  return stops[stops.length - 1][1];
}
const css = (c: RGB) => `rgb(${c[0]},${c[1]},${c[2]})`;

const SITE_NAMES: Record<string, string> = { unplaced: "Unplaced" };

export function FleetHeatmap({ date, openDrive, source = "q3_replay" }: { date: string; openDrive: (id: string) => void; source?: "q3_replay" | "daily_upload" }) {
  const [layout, setLayout] = useState<Layout | null>(null);
  const [heat, setHeat] = useState<Heat | null>(null);
  const [hover, setHover] = useState<{ x: number; y: number; drives: number[] } | null>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const wrapRef = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(1000);

  useEffect(() => {
    loadLayout().then(setLayout).catch(() => undefined);
  }, []);
  useEffect(() => {
    let live = true;
    setHeat(null);
    loadHeat(date, source).then((h) => live && setHeat(h));
    return () => {
      live = false;
    };
  }, [date, source]);
  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setWidth(el.clientWidth));
    ro.observe(el);
    setWidth(el.clientWidth);
    return () => ro.disconnect();
  }, []);

  // cell -> drives occupying it
  const cells = useMemo(() => {
    if (!layout) return null;
    const W = layout.width;
    const m = new Map<number, number[]>();
    for (let k = 0; k < layout.n; k++) {
      const key = layout.row[k] * W + layout.col[k];
      const a = m.get(key);
      if (a) a.push(k);
      else m.set(key, [k]);
    }
    return m;
  }, [layout]);

  const labelW = 64;
  const cell = Math.max(1, (width - labelW) / (layout?.width ?? 1116));
  const cssW = labelW + cell * (layout?.width ?? 1116);
  const cssH = cell * (layout?.height ?? 582);

  useEffect(() => {
    const c = canvasRef.current;
    if (!c || !layout || !heat || !cells) return;
    const dpr = window.devicePixelRatio || 1;
    c.width = Math.round(cssW * dpr);
    c.height = Math.round(cssH * dpr);
    const ctx = c.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);
    const W = layout.width;
    const watch = heat.watch_line;
    const img = ctx.createImageData(c.width, c.height);
    const data = img.data;
    const pxW = c.width;
    const pxH = c.height;
    const put = (x0: number, x1: number, y0: number, y1: number, col: RGB) => {
      for (let y = y0; y < y1 && y < pxH; y++) {
        for (let x = x0; x < x1 && x < pxW; x++) {
          const o = (y * pxW + x) * 4;
          data[o] = col[0];
          data[o + 1] = col[1];
          data[o + 2] = col[2];
          data[o + 3] = 255;
        }
      }
    };
    const step = cell * dpr;
    const x0px = labelW * dpr;
    for (const [key, drives] of cells) {
      const row = Math.floor(key / W);
      const col = key % W;
      const present = drives.filter((k) => heat.scores[k] !== null);
      const y0 = Math.round(row * step);
      const y1 = Math.max(y0 + 1, Math.round((row + 1) * step));
      const xa = Math.round(x0px + col * step);
      const xb = Math.max(xa + 1, Math.round(x0px + (col + 1) * step));
      if (present.length === 0) {
        put(xa, xb, y0, y1, EMPTY);
      } else if (present.length === 1) {
        const p = heat.scores[present[0]]!;
        put(xa, xb, y0, y1, colour(p, watch));
      } else {
        const sorted = [...present].sort((a, b) => a - b);
        if (y1 - y0 >= 2) {
          const mid = Math.round((y0 + y1) / 2);
          put(xa, xb, y0, mid, colour(heat.scores[sorted[0]]!, watch));
          put(xa, xb, mid, y1, colour(heat.scores[sorted[1]]!, watch));
        } else if (xb - xa >= 2) {
          const mid = Math.round((xa + xb) / 2);
          put(xa, mid, y0, y1, colour(heat.scores[sorted[0]]!, watch));
          put(mid, xb, y0, y1, colour(heat.scores[sorted[1]]!, watch));
        } else {
          // one pixel: show the higher risk of the two
          const hi = Math.max(heat.scores[sorted[0]]!, heat.scores[sorted[1]]!);
          put(xa, xb, y0, y1, colour(hi, watch));
        }
      }
    }
    ctx.putImageData(img, 0, 0);
    // site labels and band separators
    ctx.font = `600 ${Math.max(11, Math.min(13, cell * 8))}px "Inter Variable", Inter, sans-serif`;
    ctx.textBaseline = "middle";
    const labels = layout.labels;
    labels.forEach((l, i) => {
      const top = l.row * cell;
      if (i > 0) {
        const prevEnd = l.row;
        ctx.fillStyle = "#ffffff";
        ctx.fillRect(labelW, (prevEnd - 0.5) * cell - cell * 0.0, cssW - labelW, 0);
      }
      ctx.fillStyle = "#2c3333";
      ctx.textAlign = "left";
      ctx.fillText(SITE_NAMES[l.name] ?? l.name, 4, top + cell * 6);
    });
  }, [layout, heat, cells, cssW, cssH, cell]);

  const locate = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const c = canvasRef.current;
    if (!c || !layout || !cells || !heat) return null;
    const rect = c.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const col = Math.floor((x - labelW) / cell);
    const row = Math.floor(y / cell);
    if (col < 0 || col >= layout.width || row < 0 || row >= layout.height) return null;
    const drives = cells.get(row * layout.width + col);
    if (!drives) return null;
    const present = drives.filter((k) => heat.scores[k] !== null);
    // show every drive recorded in this position that reported; otherwise the drives with no reading
    const pick = present.length ? present : drives;
    return { x, y, drives: pick };
  };

  const watch = heat?.watch_line ?? 0.9140876519214008;
  const gradient = useMemo(() => {
    const parts: string[] = [];
    for (let i = 0; i <= 40; i++) {
      const p = i / 40;
      parts.push(`${css(colour(p, watch))} ${(p * 100).toFixed(1)}%`);
    }
    return `linear-gradient(90deg, ${parts.join(", ")})`;
  }, [watch]);

  return (
    <section className="ops-card hm">
      <div className="ops-card-head">
        <h2>Fleet heatmap</h2>
        <div className="hm-counts">
          {heat && (
            <>
              <span>
                Drive logs <b className="num">{fmt(heat.reported)}</b>
              </span>
              <span>
                At risk <b className="num amber">{fmt(heat.at_risk)}</b>
              </span>
              <span>
                No reading <b className="num">{fmt(layout ? layout.n - heat.reported : null)}</b>
              </span>
            </>
          )}
        </div>
      </div>
      <div className="hm-legend">
        <span className="hm-legend-label">Lower risk</span>
        <span className="hm-gradient" style={{ background: gradient }}>
          <span className="hm-watch" style={{ left: `${watch * 100}%` }} />
        </span>
        <span className="hm-legend-label">Higher risk</span>
        <span className="hm-legend-item">
          <i className="hm-watch-key" /> Watch line {watch.toFixed(4)}
        </span>
        <span className="hm-legend-item">
          <i className="hm-empty-key" /> No reading that day
        </span>
      </div>
      <div className="hm-wrap" ref={wrapRef}>
        <canvas
          ref={canvasRef}
          style={{ width: cssW, height: cssH, cursor: hover ? "pointer" : "default" }}
          onMouseMove={(e) => setHover(locate(e))}
          onMouseLeave={() => setHover(null)}
          onClick={(e) => {
            const h = locate(e);
            if (h && layout && heat) {
              const best = [...h.drives].sort(
                (a, b) => (heat.scores[b] ?? -1) - (heat.scores[a] ?? -1),
              )[0];
              openDrive(layout.drive_id[best]);
            }
          }}
        />
        {hover && layout && heat && (
          <div
            className="hm-tip"
            style={{
              left: Math.min(hover.x + 14, cssW - 230),
              top: hover.y + 14,
            }}
          >
            {hover.drives.map((k) => {
              const p = heat.scores[k];
              return (
                <div key={k} className="hm-tip-row">
                  <div className="hm-tip-id mono">{layout.drive_id[k]}</div>
                  <div className="hm-tip-sub">
                    {SITE_NAMES[layout.site[k]] ?? layout.site[k]} · {layout.model[k] ?? "–"}
                  </div>
                  <div className="hm-tip-risk">
                    {p === null ? (
                      "No reading that day"
                    ) : (
                      <>
                        Failure risk <b className="num">{risk6(p)}</b>
                        {p >= watch && <span className="ops-tag pending hm-tip-tag">At risk</span>}
                      </>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </section>
  );
}
