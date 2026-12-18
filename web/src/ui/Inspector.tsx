import { useState } from "react";
import { X } from "lucide-react";
import type { Panel, Section } from "../inspector";
import type { Row } from "../types";
import { ICONS } from "../flow/icons";

const MAX = 200;

function cell(v: Row[string]) {
  if (v === null || v === undefined || v === "") return <span className="null">—</span>;
  if (typeof v === "number") return <span className="num">{Number.isInteger(v) ? v.toLocaleString() : v}</span>;
  return String(v);
}

function Table({ s }: { s: Section }) {
  if (!s.rows.length) return <div className="empty-sec">No items</div>;
  const cols = Array.from(new Set(s.rows.flatMap((r) => Object.keys(r)))).filter((c) => c !== "drive_idx");
  return (
    <div className="tbl-wrap">
      <table className="tbl">
        <thead>
          <tr>
            {cols.map((c) => (
              <th key={c}>{c}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {s.rows.slice(0, MAX).map((r, i) => (
            <tr key={i}>
              {cols.map((c) => (
                <td key={c}>{cell(r[c])}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Sections({ list, mode }: { list: Section[]; mode: "table" | "json" }) {
  if (!list.length) return <div className="empty-sec big">This node has no output: it ends the branch.</div>;
  return (
    <>
      {list.map((s) => (
        <section key={s.title} className="sec">
          <div className="sec-head">
            <span>{s.title}</span>
            <span className="sec-count">
              {s.total !== undefined && s.total !== s.rows.length
                ? `${s.rows.length.toLocaleString()} shown of ${s.total.toLocaleString()}`
                : `${s.rows.length.toLocaleString()} ${s.rows.length === 1 ? "item" : "items"}`}
            </span>
          </div>
          {s.note ? <div className="sec-note">{s.note}</div> : null}
          {mode === "table" ? <Table s={s} /> : <pre className="json">{JSON.stringify(s.rows.slice(0, MAX), null, 2)}</pre>}
        </section>
      ))}
    </>
  );
}

export function Inspector({
  icon,
  kind,
  title,
  subtitle,
  date,
  panel,
  onClose,
}: {
  icon: string;
  kind: string;
  title: string;
  subtitle: string;
  date: string;
  panel: Panel;
  onClose: () => void;
}) {
  const [tab, setTab] = useState<"input" | "output">("output");
  const [mode, setMode] = useState<"table" | "json">("table");
  const Icon = ICONS[icon];
  return (
    <aside className="inspector">
      <div className="ins-head">
        <div className={`card-icon k-${kind}`}>{Icon ? <Icon size={18} strokeWidth={1.8} /> : null}</div>
        <div className="ins-titles">
          <div className="ins-title">{title}</div>
          <div className="ins-sub">{subtitle}</div>
        </div>
        <button className="icon-btn" onClick={onClose} aria-label="Close">
          <X size={16} />
        </button>
      </div>
      {panel.about.length ? (
        <dl className="about">
          {panel.about.map((a) => (
            <div key={a.k}>
              <dt>{a.k}</dt>
              <dd>{a.v}</dd>
            </div>
          ))}
        </dl>
      ) : null}
      <div className="ins-bar">
        <div className="tabs">
          {(["input", "output"] as const).map((t) => (
            <button key={t} className={tab === t ? "on" : ""} onClick={() => setTab(t)}>
              {t.toUpperCase()}
            </button>
          ))}
        </div>
        <span className="ins-date">{date}</span>
        <div className="seg">
          {(["table", "json"] as const).map((m) => (
            <button key={m} className={mode === m ? "on" : ""} onClick={() => setMode(m)}>
              {m === "table" ? "Table" : "JSON"}
            </button>
          ))}
        </div>
      </div>
      <div className="ins-body">
        <Sections list={tab === "input" ? panel.input : panel.output} mode={mode} />
      </div>
    </aside>
  );
}
