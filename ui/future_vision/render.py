"""HTML rendering for the Future Vision section. All text is escaped; diagrams are real HTML lists (not images)."""
from __future__ import annotations

import base64
from functools import lru_cache
from html import escape as e
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from ui.future_vision.model import EVIDENCE_LABELS, PARTS, STATUSES, STEP_KINDS

_ASSETS_DIR = Path(__file__).resolve().parent / "assets"

STATUS_CLASS = {"Existing foundation": "existing", "Enhancement candidate": "enh", "Future proposal": "future",
                "Research candidate": "research", "Not finalized": "nf"}
STEP_ICON = {"I": "▸", "S": "⚙", "H": "◆", "O": "✓"}

CSS = """
<style>
.fv-wrap{--fv-amber:#f59e0b;--fv-green:#34d399;--fv-violet:#a78bfa;--fv-cyan:#38bdf8;--fv-slate:#94a3b8;
  color:var(--text-primary,#f1f5f9);font-family:Inter,system-ui,sans-serif;max-width:100%;overflow-wrap:anywhere}
.fv-hero{border:1px solid rgba(56,189,248,.22);border-radius:14px;padding:28px 28px 24px;margin:4px 0 14px;
  background:radial-gradient(120% 140% at 0% 0%,rgba(56,189,248,.10),rgba(13,23,42,.85) 55%)}
.fv-eyebrow{font:600 12px 'JetBrains Mono',monospace;letter-spacing:.18em;color:var(--fv-cyan);text-transform:uppercase}
.fv-hero h1{font-size:clamp(26px,4vw,40px);line-height:1.1;margin:8px 0 6px;font-weight:800;letter-spacing:-.02em;text-wrap:balance}
.fv-hero .fv-tag{font-size:clamp(15px,1.8vw,19px);color:#cbd5e1;margin:0 0 10px;text-wrap:pretty}
.fv-hero .fv-note{font-size:13px;color:var(--fv-slate);margin:0}
.fv-quote{border-left:3px solid var(--fv-cyan);padding:8px 14px;margin:8px 0;font-size:15px;color:#e2e8f0;font-style:italic}
.fv-central{font-size:16px;line-height:1.55;color:#e2e8f0;border:1px solid rgba(148,163,184,.18);border-radius:10px;
  padding:14px 16px;background:rgba(13,23,42,.6)}
.fv-badge{display:inline-flex;align-items:center;gap:6px;font:600 11px 'JetBrains Mono',monospace;letter-spacing:.04em;
  padding:3px 8px;border-radius:999px;border:1px solid;margin:0 6px 6px 0;white-space:nowrap}
.fv-st-existing{color:#6ee7b7;border-color:rgba(52,211,153,.5);background:rgba(16,185,129,.10)}
.fv-st-enh{color:#7dd3fc;border-color:rgba(56,189,248,.5);background:rgba(56,189,248,.10)}
.fv-st-future{color:#c4b5fd;border-color:rgba(167,139,250,.5);background:rgba(139,92,246,.10)}
.fv-st-research{color:#fcd34d;border-color:rgba(245,158,11,.5);background:rgba(245,158,11,.10)}
.fv-st-nf{color:#cbd5e1;border-color:rgba(148,163,184,.6);border-style:dashed;background:rgba(148,163,184,.06)}
.fv-card h3{font-size:17px;line-height:1.3;margin:6px 0 8px;font-weight:700;color:#f8fafc;text-wrap:balance}
.fv-card p{font-size:14px;line-height:1.5;color:#cbd5e1;margin:0 0 10px}
.fv-card-top{display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;font:600 11px 'JetBrains Mono',monospace;
  letter-spacing:.06em;color:var(--fv-slate)}
.fv-scope{font-size:12px;color:#fde68a;border-top:1px dashed rgba(148,163,184,.25);padding-top:8px;margin-top:4px}
.fv-detail h2{font-size:22px;margin:4px 0 6px;font-weight:800;color:#f8fafc;text-wrap:balance}
.fv-detail h4{font:700 12px 'JetBrains Mono',monospace;letter-spacing:.12em;text-transform:uppercase;color:var(--fv-cyan);
  margin:18px 0 8px}
.fv-detail p,.fv-detail li{font-size:14.5px;line-height:1.55;color:#e2e8f0}
.fv-detail ul{margin:0 0 4px 18px;padding:0}
.fv-hier-path{font:500 12.5px 'JetBrains Mono',monospace;color:var(--fv-slate);margin-bottom:6px}
.fv-chips{display:flex;flex-wrap:wrap;gap:6px}
.fv-chip{font-size:13px;padding:4px 10px;border-radius:999px;border:1px solid rgba(148,163,184,.28);color:#e2e8f0;
  background:rgba(15,23,42,.7)}
.fv-callout{border:1px solid rgba(148,163,184,.25);border-radius:10px;padding:10px 14px;margin:10px 0;
  background:rgba(13,23,42,.6);font-size:14px;line-height:1.5;color:#e2e8f0}
.fv-callout.nf{border-style:dashed;border-color:rgba(148,163,184,.6)}
.fv-callout.found{border-color:rgba(52,211,153,.45)}
.fv-flow{margin:6px 0 4px}
.fv-flow ol{list-style:none;margin:0;padding:0}
.fv-step{position:relative;border:1px solid rgba(148,163,184,.3);border-left-width:5px;border-radius:10px;
  padding:10px 12px 10px 50px;margin:0 0 26px;background:rgba(15,23,42,.75)}
.fv-step:last-child{margin-bottom:0}
.fv-step:not(:last-child)::after{content:"";position:absolute;left:28px;bottom:-24px;width:2px;height:16px;
  background:rgba(148,163,184,.55)}
.fv-step:not(:last-child)::before{content:"";position:absolute;left:23px;bottom:-26px;border:6px solid transparent;
  border-top:7px solid rgba(148,163,184,.75);border-bottom:0}
.fv-num{position:absolute;left:12px;top:10px;width:26px;height:26px;border-radius:50%;display:flex;align-items:center;
  justify-content:center;font:700 12px 'JetBrains Mono',monospace;background:#0b1220;border:1px solid rgba(148,163,184,.5)}
.fv-kind{display:block;font:700 10.5px 'JetBrains Mono',monospace;letter-spacing:.12em;margin-bottom:2px}
.fv-txt{font-size:14.5px;line-height:1.45;color:#f1f5f9}
.fv-step.k-I{border-left-color:var(--fv-slate)} .fv-step.k-I .fv-kind{color:#cbd5e1}
.fv-step.k-S{border-left-color:var(--fv-cyan)} .fv-step.k-S .fv-kind{color:#7dd3fc}
.fv-step.k-H{border-left-color:var(--fv-amber);background:rgba(245,158,11,.08);border-style:solid dashed solid solid}
.fv-step.k-H .fv-kind{color:#fcd34d}
.fv-step.k-O{border-left-color:var(--fv-green)} .fv-step.k-O .fv-kind{color:#6ee7b7}
.fv-legend{display:flex;flex-wrap:wrap;gap:6px 14px;font:600 11px 'JetBrains Mono',monospace;color:var(--fv-slate);margin:8px 0 0}
.fv-hier{display:flex;flex-direction:column;gap:6px}
.fv-tier{border:1px solid rgba(56,189,248,.25);border-radius:12px;padding:14px;background:rgba(13,23,42,.7)}
.fv-tier.t2{border-color:rgba(167,139,250,.45)} .fv-tier.t3{border-color:rgba(245,158,11,.4)}
.fv-tier-label{font:700 12px 'JetBrains Mono',monospace;letter-spacing:.12em;color:var(--fv-cyan);margin-bottom:10px}
.fv-tier.t2 .fv-tier-label{color:#c4b5fd} .fv-tier.t3 .fv-tier-label{color:#fcd34d}
.fv-boxes{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:10px}
.fv-box{border:1px solid rgba(148,163,184,.25);border-radius:10px;padding:10px 12px;background:rgba(2,6,23,.45)}
.fv-box b{display:block;font-size:16px;letter-spacing:.04em;margin-bottom:4px}
.fv-box span{font-size:13px;color:#cbd5e1;line-height:1.45}
.fv-down{text-align:center;font:600 12px 'JetBrains Mono',monospace;color:var(--fv-slate);padding:2px 0}
.fv-tablewrap{overflow-x:auto;max-width:100%}
.fv-table{width:100%;border-collapse:collapse;font-size:14px;margin:6px 0 10px}
.fv-table th{text-align:left;font:700 11.5px 'JetBrains Mono',monospace;letter-spacing:.08em;color:var(--fv-cyan);
  border-bottom:1px solid rgba(56,189,248,.3);padding:8px 10px;text-transform:uppercase}
.fv-table td{border-bottom:1px solid rgba(148,163,184,.15);padding:8px 10px;vertical-align:top;color:#e2e8f0;line-height:1.45}
.fv-cmp{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px;margin:0 0 12px}
.fv-cmp-title{font-weight:700;font-size:15px;margin:14px 0 6px;color:#f8fafc}
.fv-cmp div{border:1px solid rgba(148,163,184,.22);border-radius:8px;padding:8px 10px;font-size:13.5px;line-height:1.45;
  background:rgba(15,23,42,.7)}
.fv-cmp b{display:block;font:700 10.5px 'JetBrains Mono',monospace;letter-spacing:.1em;color:var(--fv-slate);margin-bottom:3px}
.fv-stage{border-left:4px solid var(--fv-violet);padding:8px 14px;margin:0 0 14px;background:rgba(13,23,42,.6);border-radius:0 10px 10px 0}
.fv-stage h3{font-size:17px;margin:2px 0 6px}
.fv-stage .gate{font-size:13px;color:#fde68a;margin-top:6px}
.fv-sr{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap}
.fv-flag{border:1px solid rgba(56,189,248,.45);border-radius:16px;padding:26px 26px 20px;margin:6px 0 16px;
  background:linear-gradient(135deg,rgba(56,189,248,.14),rgba(139,92,246,.10) 45%,rgba(2,6,23,.85));
  box-shadow:0 0 0 1px rgba(167,139,250,.15) inset}
.fv-flag .fv-eyebrow{color:#c4b5fd}
.fv-flag h2{font-size:clamp(24px,3.6vw,36px);font-weight:800;margin:8px 0 4px;letter-spacing:-.02em;text-wrap:balance}
.fv-flag .fv-principle{font-size:clamp(16px,2vw,20px);color:#f8fafc;font-weight:600;margin:12px 0 8px;text-wrap:pretty}
.fv-flag p{font-size:14.5px;line-height:1.6;color:#cbd5e1}
.fv-tl{display:flex;flex-direction:column;gap:12px;margin:6px 0}
.fv-tl-row{border:1px solid rgba(148,163,184,.22);border-radius:10px;padding:10px 12px;background:rgba(15,23,42,.7)}
.fv-tl-head{display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;font:700 13px 'JetBrains Mono',monospace}
.fv-tl-bar{display:flex;gap:1px;height:16px;margin:8px 0 6px}
.fv-tl-bar i{flex:1;border-radius:2px;min-width:2px}
.fv-c-P{background:#10b981}.fv-c-R{background:#38bdf8}.fv-c-M{background:repeating-linear-gradient(45deg,#f59e0b 0 3px,#78350f 3px 6px)}
.fv-c-U{background:#a78bfa}.fv-c-F{background:rgba(148,163,184,.18)}
.fv-tl-text{font-size:13.5px;color:#e2e8f0;line-height:1.45}
.fv-tl-legend{display:flex;flex-wrap:wrap;gap:6px 14px;font-size:12.5px;color:#cbd5e1}
.fv-tl-legend i{display:inline-block;width:12px;height:12px;border-radius:2px;margin-right:5px;vertical-align:-1px}
.fv-ladder{list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:6px}
.fv-ladder li{display:grid;grid-template-columns:34px 1fr;gap:10px;align-items:start;border:1px solid rgba(148,163,184,.22);
  border-radius:10px;padding:8px 10px;background:rgba(15,23,42,.7);font-size:14px;line-height:1.45}
.fv-ladder b.n{display:flex;align-items:center;justify-content:center;width:28px;height:28px;border-radius:50%;
  border:1px solid rgba(196,181,253,.6);font:700 13px 'JetBrains Mono',monospace;color:#c4b5fd}
.fv-scn p{font-size:14px;color:#cbd5e1;margin:0 0 8px}
.fv-proposed{display:inline-flex;align-items:center;gap:6px;font:700 10.5px 'JetBrains Mono',monospace;letter-spacing:.12em;
  text-transform:uppercase;color:#fde68a;border:1px solid rgba(245,158,11,.55);background:rgba(245,158,11,.10);
  padding:3px 9px;border-radius:999px;margin:0 6px 6px 0}
.fv-evo{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:8px;margin:12px 0 18px}
.fv-evo-step{border:1px solid rgba(56,189,248,.28);border-radius:10px;padding:10px 12px;background:rgba(13,23,42,.75);
  transition:border-color .2s ease,transform .2s ease}
.fv-evo-step:hover{border-color:rgba(20,184,166,.65);transform:translateY(-1px)}
.fv-evo-step small{display:block;font:700 10px 'JetBrains Mono',monospace;letter-spacing:.12em;color:#14b8a6;margin-bottom:4px}
.fv-evo-step b{font-size:12.5px;line-height:1.35;color:#f1f5f9;display:block}
.fv-pillar-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px;margin:10px 0 18px}
.fv-pillar-card{border:1px solid rgba(56,189,248,.26);border-top:3px solid #14b8a6;border-radius:12px;padding:14px 15px;
  background:linear-gradient(180deg,rgba(13,23,42,.88),rgba(5,9,20,.92))}
.fv-pillar-card .fv-pnum{font:700 11px 'JetBrains Mono',monospace;letter-spacing:.14em;color:#38bdf8;margin-bottom:4px}
.fv-pillar-card h3{font-size:16px;margin:2px 0 6px;color:#f8fafc;font-weight:700}
.fv-pillar-card p{font-size:13.5px;line-height:1.48;color:#cbd5e1;margin:0 0 8px}
.fv-pillar-banner{border:1px solid rgba(20,184,166,.35);border-left:4px solid #38bdf8;border-radius:12px;
  padding:16px 20px;margin:6px 0 14px;background:linear-gradient(90deg,rgba(13,27,51,.9),rgba(5,9,20,.9))}
.fv-pillar-banner .fv-eyebrow{color:#14b8a6}
.fv-pillar-banner h2{font-size:clamp(20px,2.8vw,28px);margin:4px 0 6px;color:#f8fafc;font-weight:800}
.fv-pillar-banner p{font-size:14.5px;color:#cbd5e1;margin:0;line-height:1.55}
.fv-split{display:grid;grid-template-columns:1.05fr 1fr;gap:18px;align-items:start;margin:10px 0 18px;
  border:1px solid rgba(148,163,184,.2);border-radius:14px;padding:18px;background:rgba(13,23,42,.72)}
.fv-split.fv-flag-split{border-color:rgba(56,189,248,.48);
  background:linear-gradient(135deg,rgba(56,189,248,.12),rgba(20,184,166,.08) 45%,rgba(5,9,20,.92))}
.fv-split-body h3{font-size:19px;margin:4px 0 6px;color:#f8fafc;font-weight:750}
.fv-split-body p{font-size:14px;line-height:1.55;color:#cbd5e1;margin:0 0 10px}
.fv-split-body ul{margin:0 0 8px 18px;padding:0}
.fv-split-body li{font-size:13.5px;line-height:1.5;color:#e2e8f0;margin-bottom:3px}
.fv-media{margin:0;border:1px solid rgba(56,189,248,.28);border-radius:12px;overflow:hidden;background:#030712;
  box-shadow:0 10px 28px rgba(0,0,0,.45)}
.fv-media.flag{border-color:rgba(56,189,248,.55);box-shadow:0 12px 32px rgba(20,184,166,.16)}
.fv-media img{display:block;width:100%;aspect-ratio:16/9;object-fit:cover;background:#050914}
.fv-media figcaption{padding:8px 12px;font-size:12.5px;line-height:1.42;color:#94a3b8;border-top:1px solid rgba(148,163,184,.16);
  background:rgba(5,9,20,.88)}
@media (max-width:900px){.fv-split{grid-template-columns:1fr}.fv-evo{grid-template-columns:1fr 1fr}}
@media (max-width:640px){.fv-hero{padding:18px 16px}.fv-cmp{grid-template-columns:1fr}.fv-step{padding-left:46px}
  .fv-flag{padding:18px 16px}.fv-evo{grid-template-columns:1fr}}
@media (prefers-reduced-motion:reduce){.fv-wrap *{transition:none!important;animation:none!important}}
</style>
"""


def badge(status: str) -> str:
    return f'<span class="fv-badge fv-st-{STATUS_CLASS[status]}" title="{e(STATUSES[status])}">{e(status)}</span>'


def badges(item: Dict) -> str:
    return "".join(badge(s) for s in [item["status"]] + item.get("also", []))


def scope_line(item: Dict) -> str:
    if item["status"] in ("Existing foundation", "Enhancement candidate"):
        return "Builds on an existing foundation · the proposed enhancements are not implemented"
    return "Proposed future scope · not implemented"


def matches(item: Dict, query: str) -> bool:
    q = (query or "").strip().lower()
    if not q:
        return True
    hay = " ".join([item["id"], item["name"], item["purpose"], item["group"], item.get("keywords", ""),
                    " ".join(item["intelligence"])]).lower()
    return all(tok in hay for tok in q.split())


def ul(items: Iterable[str]) -> str:
    return "<ul>" + "".join(f"<li>{e(x)}</li>" for x in items) + "</ul>"


def workflow_html(steps: List[Tuple[str, str]], title: str) -> str:
    lis = "".join(
        f'<li class="fv-step k-{k}"><span class="fv-num" aria-hidden="true">{i}</span>'
        f'<span class="fv-kind">{STEP_ICON[k]} {e(STEP_KINDS[k])}</span>'
        f'<span class="fv-sr">Step {i}: </span><span class="fv-txt">{e(t)}</span></li>'
        for i, (k, t) in enumerate(steps, 1))
    legend = "".join(f"<span>{STEP_ICON[k]} {e(v)}</span>" for k, v in STEP_KINDS.items())
    return (f'<figure class="fv-flow" aria-label="{e(title)}"><ol>{lis}</ol>'
            f'<figcaption class="fv-legend">{legend} · ◆ steps are human decisions</figcaption></figure>')


def card_html(item: Dict) -> str:
    purpose = item["purpose"] if len(item["purpose"]) <= 210 else item["purpose"][:207].rsplit(" ", 1)[0] + "…"
    return (f'<article class="fv-wrap fv-card"><div class="fv-card-top"><span>{e(item["id"])}</span>'
            f'<span>{e(PARTS[item["part"]])}</span></div><h3>{e(item["name"])}</h3><div>{badges(item)}</div>'
            f'<p>{e(purpose)}</p><div class="fv-scope">{e(scope_line(item))}</div></article>')


def detail_html(item: Dict) -> str:
    parts = [f'<div class="fv-wrap fv-detail"><div class="fv-hier-path">{e(item["id"])} · {e(item["hierarchy"])}</div>',
             f'<h2>{e(item["name"])}</h2><div>{badges(item)}</div>',
             f'<div class="fv-callout">{e(scope_line(item))}. Illustrative roadmap content, not live system output.</div>']
    if item.get("foundation_note"):
        parts.append(f'<div class="fv-callout found"><b>Existing foundation / context.</b> {e(item["foundation_note"])}</div>')
    parts += [f"<h4>Purpose</h4><p>{e(item['purpose'])}</p>",
              "<h4>Deployment environments</h4><div class='fv-chips'>"
              + "".join(f"<span class='fv-chip'>{e(x)}</span>" for x in item["environments"]) + "</div>",
              f"<h4>Intelligence provided</h4>{ul(item['intelligence'])}",
              f"<h4>Workflow</h4>{workflow_html(item['workflow'], 'Workflow: ' + item['name'])}",
              f"<h4>Candidate technologies and models</h4>{ul(item['technologies'])}",
              f"<h4>Expected benefit</h4><p>{e(item['benefit'])}</p>",
              f"<h4>Limitations and safeguards</h4>{ul(item['safeguards'])}",
              f"<h4>Validation metrics</h4>{ul(item['metrics'])}"]
    for title, lines in item.get("extra_sections", []):
        parts.append(f"<h4>{e(title)}</h4>{ul(lines)}")
    for nf in item.get("not_finalized", []):
        parts.append(f'<div class="fv-callout nf">{badge("Not finalized")} {e(nf)}</div>')
    for s in item.get("subs", []):
        parts.append(f"<h4>Sub-capability · {e(s['name'])}</h4><p>{e(s['purpose'])}</p>"
                     + workflow_html(s["workflow"], "Workflow: " + s["name"])
                     + "<p><b>Safeguards:</b> " + e("; ".join(s["safeguards"])) + "</p>"
                     + "<p><b>Validation:</b> " + e("; ".join(s["metrics"])) + "</p>")
    parts.append("</div>")
    return "".join(parts)


def hero_html(tagline: str, note: str) -> str:
    return (f'<header class="fv-wrap fv-hero"><div class="fv-eyebrow">Future Vision · TRACE-AI SENTINEL</div>'
            f'<h1>FUTURE VISION</h1><p class="fv-tag">{e(tagline)}</p><p class="fv-note">{e(note)}</p></header>')


def hierarchy_html(divisions, counts: Dict[str, int], shared: List[str]) -> str:
    div_boxes = "".join(f'<div class="fv-box"><b>{e(n)}</b><span>{e(d)}</span></div>' for n, d in divisions)
    mission_boxes = (f'<div class="fv-box"><b>ANTI-CRIME</b><span>{counts["anti_crime"]} innovations + flagship CSEV · prevent crime, '
                     f'protect property, strengthen authorized community security</span></div>'
                     f'<div class="fv-box"><b>SAFETY</b><span>{counts["safety"]} innovations · prevent harm and help people, '
                     f'communities and infrastructure receive timely assistance</span></div>')
    chips = "".join(f"<span class='fv-chip'>{e(x)}</span>" for x in shared)
    return ('<div class="fv-wrap fv-hier" role="group" aria-label="TRACE-AI architecture hierarchy">'
            f'<div class="fv-tier t1"><div class="fv-tier-label">LEVEL 1 · TRACE-AI FOUNDATION · existing</div>'
            f'<div class="fv-boxes">{div_boxes}</div></div>'
            '<div class="fv-down" aria-hidden="true">↓ expands into ↓</div>'
            f'<div class="fv-tier t2"><div class="fv-tier-label">LEVEL 2 · TRACE-AI SENTINEL · proposed · exactly two missions</div>'
            f'<div class="fv-boxes">{mission_boxes}</div></div>'
            '<div class="fv-down" aria-hidden="true">↓ both, and the foundation, are powered by ↓</div>'
            f'<div class="fv-tier t3"><div class="fv-tier-label">LEVEL 3 · SHARED ADVANCED INTELLIGENCE · technology programme, '
            f'not a third mission · {counts["advanced"]} investigative innovations</div><div class="fv-chips">{chips}</div></div>'
            '</div>')


def table_html(headers: List[str], rows: Iterable[Iterable[str]], caption: str = "") -> str:
    head = "".join(f'<th scope="col">{e(h)}</th>' for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{e(str(c))}</td>" for c in r) + "</tr>" for r in rows)
    cap = f'<caption class="fv-sr">{e(caption)}</caption>' if caption else ""
    return f'<div class="fv-wrap fv-tablewrap"><table class="fv-table">{cap}<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def status_table_html() -> str:
    return table_html(["Status", "Meaning"], [(k, v) for k, v in STATUSES.items()], "Status definitions")


def evidence_table_html() -> str:
    return table_html(["Evidence label", "Meaning"], [(k, v) for k, v in EVIDENCE_LABELS.items()], "Evidence labels")


def comparison_html(dimensions) -> str:
    out = ['<div class="fv-wrap">']
    for dim, vision, sensor, hybrid in dimensions:
        out.append(f'<div class="fv-cmp-title">{e(dim)}</div><div class="fv-cmp">'
                   f'<div><b>COMPUTER VISION</b>{e(vision)}</div><div><b>PHYSICAL SENSORS</b>{e(sensor)}</div>'
                   f'<div><b>HYBRID CAMERA + SENSOR</b>{e(hybrid)}</div></div>')
    out.append("</div>")
    return "".join(out)


def stage_html(title: str, items: List[str], gate: str) -> str:
    return (f'<section class="fv-wrap fv-stage"><h3>{e(title)}</h3>{ul(items)}'
            f'<div class="gate">Gate before proceeding: {e(gate)}</div></section>')


def foundation_html(f: Dict) -> str:
    return (f'<div class="fv-wrap fv-detail"><p>{e(f["purpose"])}</p><h4>Responsibilities</h4>{ul(f["responsibilities"])}'
            f'<h4>Workflow</h4>{workflow_html(f["workflow"], "Workflow: " + f["name"])}</div>')


# ---------------------------------------------------------------------------------------------------- Assets & Pillars
@lru_cache(maxsize=16)
def _asset_data_uri(filename: str) -> str:
    p = _ASSETS_DIR / filename
    if not p.is_file():
        return ""
    ext = p.suffix.lower().lstrip(".") or "jpeg"
    mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext}"
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def media_figure_html(filename: str, caption: str, *, alt: Optional[str] = None, flagship: bool = False) -> str:
    uri = _asset_data_uri(filename)
    if not uri:
        return f'<div class="fv-wrap fv-callout nf">Visual asset pending: {e(filename)}</div>'
    cls = "fv-media flag" if flagship else "fv-media"
    return (f'<figure class="{cls}"><img src="{uri}" alt="{e(alt or caption)}" decoding="async">'
            f'<figcaption>{e(caption)}</figcaption></figure>')


def evolution_bar_html(stages: List[str]) -> str:
    cards = "".join(
        f'<div class="fv-evo-step"><small>STAGE 0{i}</small><b>{e(s)}</b></div>'
        for i, s in enumerate(stages, 1)
    )
    return f'<div class="fv-wrap fv-evo" role="list" aria-label="TRACE-AI technology evolution">{cards}</div>'


def pillars_overview_html(pillars: List[Dict]) -> str:
    cards = []
    for p in pillars:
        chips = "".join(f"<span class='fv-chip'>{e(it)}</span>" for it in p["items"])
        cards.append(
            f'<article class="fv-pillar-card"><div class="fv-pnum">{e(p["num"])}</div>'
            f'<h3>{e(p["title"])}</h3><p>{e(p["summary"])}</p>'
            f'<div class="fv-chips">{chips}</div></article>'
        )
    return f'<div class="fv-wrap fv-pillar-grid">{"".join(cards)}</div>'


def pillar_banner_html(num: str, title: str, subtitle: str, eyebrow_extra: str = "PROPOSED FUTURE DEVELOPMENT") -> str:
    return (f'<header class="fv-wrap fv-pillar-banner"><div class="fv-eyebrow">{e(num)} · {e(eyebrow_extra)}</div>'
            f'<h2>{e(title)}</h2><p>{e(subtitle)}</p></header>')


def showcase_split_html(
    title: str,
    hierarchy: str,
    statuses: List[str],
    summary: str,
    bullets: List[str],
    image_file: str,
    caption: str,
    *,
    eyebrow: str = "PROPOSED FUTURE DEVELOPMENT",
    callout: str = "",
    flagship: bool = False,
    image_first: bool = False,
) -> str:
    status_badges = f'<span class="fv-proposed">PROPOSED FUTURE DEVELOPMENT</span>' + "".join(badge(s) for s in statuses)
    extra = f'<div class="fv-callout nf">{e(callout)}</div>' if callout else ""
    body = (f'<div class="fv-split-body"><div class="fv-hier-path">{e(hierarchy)}</div>'
            f'<div class="fv-eyebrow">{e(eyebrow)}</div><h3>{e(title)}</h3><div>{status_badges}</div>'
            f'<p>{e(summary)}</p>{ul(bullets)}{extra}</div>')
    media = media_figure_html(image_file, caption, alt=title, flagship=flagship)
    inner = (media + body) if image_first else (body + media)
    cls = "fv-wrap fv-split fv-flag-split" if flagship else "fv-wrap fv-split"
    return f'<section class="{cls}" aria-label="{e(title)}">{inner}</section>'


# ---------------------------------------------------------------------------------------------------- Flagships
def flagship_html(
    name: str,
    hierarchy: str,
    statuses: List[str],
    principle: str,
    problem: str,
    scope_note: str,
    *,
    eyebrow: str = "Flagship innovation · PILLAR 03 · EVIDENCE SOVEREIGNTY",
    image_file: Optional[str] = None,
    image_caption: str = "",
) -> str:
    badge_row = f'<span class="fv-proposed">PROPOSED FUTURE DEVELOPMENT</span>' + "".join(badge(s) for s in statuses)
    header = (f'<div class="fv-eyebrow">{e(eyebrow)}</div><h2>{e(name)}</h2>'
              f'<div class="fv-hier-path">{e(hierarchy)}</div><div>{badge_row}</div>'
              f'<div class="fv-principle">“{e(principle)}”</div>')
    if image_file:
        media = media_figure_html(image_file, image_caption or name, alt=name, flagship=True)
        grid = f'<div class="fv-split" style="border:none;padding:0;margin:10px 0 0;background:transparent"><div><p>{e(problem)}</p><div class="fv-callout nf">{e(scope_note)}</div></div>{media}</div>'
        return f'<section class="fv-wrap fv-flag" aria-label="{e(name)}">{header}{grid}</section>'
    return (f'<section class="fv-wrap fv-flag" aria-label="{e(name)}">{header}'
            f'<p>{e(problem)}</p><div class="fv-callout nf">{e(scope_note)}</div></section>')


def timeline_html(camera: str, rows, legend) -> str:
    names = dict(legend)
    out = [f'<div class="fv-wrap fv-tl" role="group" aria-label="Illustrative one-hour evidence timeline for {e(camera)}">']
    for label, cells, text in rows:
        bar = "".join(f'<i class="fv-c-{c}" title="{e(names[c])}"></i>' for c in cells)
        out.append(f'<div class="fv-tl-row"><div class="fv-tl-head"><span>{e(camera)} · {e(label)}</span></div>'
                   f'<div class="fv-tl-bar" aria-hidden="true">{bar}</div><div class="fv-tl-text">{e(text)}</div></div>')
    out.append('<div class="fv-tl-legend">' + "".join(f'<span><i class="fv-c-{k}"></i>{e(v)}</span>' for k, v in legend)
               + "</div></div>")
    return "".join(out)


def ladder_html(rows) -> str:
    return ('<ol class="fv-wrap fv-ladder" aria-label="Owner authority hierarchy">' + "".join(
        f'<li><b class="n">{e(n)}</b><span><b>{e(who)}</b><br>{e(what)}</span></li>' for n, who, what in rows) + "</ol>")


def scenario_html(name: str, summary: str, steps) -> str:
    return (f'<div class="fv-wrap fv-detail fv-scn"><p>{e(summary)}</p>{workflow_html(steps, "Workflow: " + name)}</div>')
