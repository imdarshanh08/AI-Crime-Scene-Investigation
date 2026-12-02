"""Interactive Cytoscape.js Evidence Graph Component.

Renders an interactive Cytoscape.js graph using the locally bundled cytoscape.min.js,
preserving all SQLite + NetworkX provenance, epistemic status styling
(OBSERVED, INFERRED, HYPOTHETICAL, CONFLICT, UNVERIFIED), search, multi-hop neighborhood
focus, layout switching, fit/reset controls, and a clickable provenance inspector.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Set, Tuple

from core.provenance import (
    ESTIMATED,
    HYPOTHETICAL,
    INFERRED,
    OBSERVED,
    classify_graph_edge,
    classify_graph_node,
)
from services.evidence_graph import schema as S
from services.evidence_graph.visualization import (
    COMMUNITY_PALETTE,
    STATUS_BORDER,
    STATUS_BORDER_STYLE,
    _fmt_time,
    _js_json,
    get_detection_crop_data_uri,
)

CYTOSCAPE_JS_PATH = Path(__file__).parent / "cytoscape.min.js"

NODE_COLORS = {
    S.LOCATION: "#64748b",
    S.CAMERA: "#0284c7",
    S.VIDEO: "#3b82f6",
    S.AUDIO: "#06b6d4",
    S.IMAGE: "#6366f1",
    S.PERSON: "#22c55e",
    S.VEHICLE: "#10b981",
    S.BELONGING: "#84cc16",
    S.OBJECT: "#14b8a6",
    S.OBSERVATION: "#a855f7",
    S.TRANSCRIPT: "#eab308",
    S.EVENT: "#f97316",
    S.MENTION: "#fbbf24",
    S.SPEAKER: "#f472b6",
    S.RECONSTRUCTION: "#c084fc",
    S.EXAMINATION: "#0d9488",
    S.ALERT: "#e11d48",
    S.FIND_SEARCH: "#65a30d",
}

NODE_SHAPES = {
    S.LOCATION: "diamond",
    S.CAMERA: "hexagon",
    S.VIDEO: "round-rectangle",
    S.AUDIO: "round-rectangle",
    S.IMAGE: "round-rectangle",
    S.PERSON: "ellipse",
    S.VEHICLE: "rectangle",
    S.BELONGING: "triangle",
    S.OBJECT: "ellipse",
    S.OBSERVATION: "round-tag",
    S.TRANSCRIPT: "rectangle",
    S.EVENT: "star",
    S.MENTION: "tag",
    S.SPEAKER: "hexagon",
    S.RECONSTRUCTION: "pentagon",
    S.EXAMINATION: "octagon",
    S.ALERT: "vee",
    S.FIND_SEARCH: "barrel",
}

EPISTEMIC_STYLES = {
    OBSERVED: {"lineStyle": "solid", "color": "#22c55e"},
    ESTIMATED: {"lineStyle": "solid", "color": "#3b82f6"},
    INFERRED: {"lineStyle": "dashed", "color": "#f59e0b"},
    HYPOTHETICAL: {"lineStyle": "dotted", "color": "#a855f7"},
}


def classify_edge_epistemic(data: Dict[str, Any]) -> str:
    """Return canonical 4-class epistemic_class; approval never promotes to OBSERVED."""
    return classify_graph_edge(data)["epistemic_class"]


def classify_node_epistemic(data: Dict[str, Any]) -> str:
    """Return canonical 4-class epistemic_class; approval never promotes to OBSERVED."""
    return classify_graph_node(data)["epistemic_class"]


def build_cytoscape_elements(
    eg,
    nodes: Iterable[str],
    *,
    highlight_nodes: Optional[Set[str]] = None,
    highlight_edges: Optional[Set[Tuple[str, str]]] = None,
    communities: Optional[Dict[str, int]] = None,
    show_thumbnails: bool = True,
    relations: Optional[Set[str]] = None,
    min_confidence: float = 0.0,
) -> Dict[str, Any]:
    G = eg.graph
    node_set = [n for n in nodes if n in G]
    node_lookup = set(node_set)
    hi_nodes = highlight_nodes or set()
    hi_edges = highlight_edges or set()

    cy_nodes = []
    for n in node_set:
        d = G.nodes[n]
        ntype = d.get("type", "Unknown")
        ep_info = classify_graph_node(d)
        ep = ep_info["epistemic_class"]
        color = NODE_COLORS.get(ntype, "#94a3b8")
        if communities and n in communities:
            color = COMMUNITY_PALETTE[communities[n] % len(COMMUNITY_PALETTE)]
        border = STATUS_BORDER.get(d.get("status") or "", "#334155")
        if ep_info["conflict_status"] == "Conflict":
            border = "#ef4444"
        if n in hi_nodes:
            border = "#ffffff"

        thumb = ""
        if show_thumbnails and d.get("evidence_path"):
            thumb = get_detection_crop_data_uri(d.get("evidence_path", ""), d.get("bbox"))

        cy_nodes.append(
            {
                "data": {
                    "id": n,
                    "label": str(d.get("label") or n)[:32],
                    "full_label": str(d.get("label") or n),
                    "type": ntype,
                    "epistemic": ep,
                    "color": color,
                    "border_color": border,
                    "border_style": STATUS_BORDER_STYLE.get(d.get("status") or "", "solid"),
                    "shape": NODE_SHAPES.get(ntype, "ellipse"),
                    "thumb": thumb,
                    "camera_id": d.get("camera_id") or "-",
                    "source_id": d.get("source_id") or "-",
                    "confidence": d.get("confidence"),
                    "status": d.get("status") or "-",
                    "time_str": _fmt_time(d),
                    "t_start": d.get("t_start"),
                    "sha256": d.get("sha256") or "",
                    "description": d.get("text") or d.get("description") or "",
                    "note": d.get("note") or "",
                }
            }
        )

    cy_edges = []
    edge_idx = 0
    for u, v, _, ed in G.edges(keys=True, data=True):
        if u not in node_lookup or v not in node_lookup:
            continue
        rel = ed.get("relation", "")
        raw_conf = ed.get("confidence")
        conf = float(raw_conf) if raw_conf is not None else None
        if relations is not None and rel not in relations:
            continue
        if conf is not None and conf < min_confidence:
            continue
        ep_info = classify_graph_edge(ed)
        ep = ep_info["epistemic_class"]
        style_info = EPISTEMIC_STYLES.get(ep, EPISTEMIC_STYLES[INFERRED])
        edge_color = "#ef4444" if ep_info["conflict_status"] == "Conflict" else style_info["color"]
        is_hi = (u, v) in hi_edges or (v, u) in hi_edges
        edge_idx += 1
        cy_edges.append(
            {
                "data": {
                    "id": f"e_{edge_idx}",
                    "source": u,
                    "target": v,
                    "relation": rel,
                    # A measured similarity is shown as its value, never as a percentage that reads like a probability.
                    "label": (f"{rel} (cos {conf:.3f})" if conf is not None and ed.get("measure")
                              else f"{rel} ({conf:.0%})" if conf is not None else f"{rel} (N/A)"),
                    "epistemic": ep,
                    "conflict_status": ep_info["conflict_status"],
                    "lineStyle": style_info["lineStyle"],
                    "color": "#fde047" if is_hi else edge_color,
                    "width": 3.2 if is_hi else 1.8,
                    "confidence": conf,
                    "origin": ed.get("origin") or "",
                    "status": ed.get("status") or "",
                    "basis": ed.get("basis") or "",
                    "reasoning": ed.get("reasoning") or "",
                    "provenance": ", ".join(str(p) for p in (ed.get("provenance") or [])),
                    "measure": ed.get("measure") or "",
                    "note": ed.get("note") or "",
                }
            }
        )

    return {"nodes": cy_nodes, "edges": cy_edges}


def render_cytoscape_graph_html(
    eg,
    nodes: Iterable[str],
    *,
    layout: str = "Force-directed",
    highlight_nodes: Optional[Set[str]] = None,
    highlight_edges: Optional[Set[Tuple[str, str]]] = None,
    communities: Optional[Dict[str, int]] = None,
    show_thumbnails: bool = True,
    show_edge_labels: bool = False,
    relations: Optional[Set[str]] = None,
    min_confidence: float = 0.0,
) -> str:
    elements = build_cytoscape_elements(
        eg,
        nodes,
        highlight_nodes=highlight_nodes,
        highlight_edges=highlight_edges,
        communities=communities,
        show_thumbnails=show_thumbnails,
        relations=relations,
        min_confidence=min_confidence,
    )
    layout_map = {
        "Force-directed": "cose",
        "Timeline (left to right)": "grid",
        "Hierarchy (top down)": "breadthfirst",
    }
    cy_layout = layout_map.get(layout, "cose")
    cy_js = CYTOSCAPE_JS_PATH.read_text(encoding="utf-8") if CYTOSCAPE_JS_PATH.is_file() else ""

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  html, body {{ margin:0; padding:0; width:100%; height:100%; background:#0b1220; color:#e2e8f0; font-family:Inter,system-ui,sans-serif; overflow:hidden; }}
  .shell {{ display:flex; flex-direction:column; width:100%; height:100%; }}
  .toolbar {{ display:flex; flex-wrap:wrap; gap:8px; align-items:center; padding:8px 12px; background:#0f172a; border-bottom:1px solid #1e293b; font-size:12px; }}
  .toolbar input, .toolbar select, .toolbar button {{
    background:#1e293b; color:#e2e8f0; border:1px solid #334155; border-radius:6px; padding:4px 8px; font-size:12px;
  }}
  .toolbar button {{ cursor:pointer; }}
  .toolbar button:hover {{ background:#334155; }}
  .main {{ display:flex; flex:1; min-height:0; }}
  #cy {{ flex:1; height:100%; background:radial-gradient(circle at top,#111b2e,#0b1220); }}
  .inspector {{ width:300px; background:#0f172a; border-left:1px solid #1e293b; padding:12px; overflow-y:auto; font-size:12px; }}
  .badge {{ display:inline-block; padding:2px 6px; border-radius:4px; font-size:10px; font-weight:700; margin-right:4px; }}
  .ep-OBSERVED {{ background:#14532d; color:#86efac; }}
  .ep-ESTIMATED {{ background:#1e3a8a; color:#93c5fd; }}
  .ep-INFERRED {{ background:#78350f; color:#fde68a; }}
  .ep-HYPOTHETICAL {{ background:#4c1d95; color:#d8b4fe; }}
  .kv {{ margin:6px 0; border-bottom:1px solid #1e293b; padding-bottom:4px; }}
  .kv .k {{ color:#94a3b8; font-size:11px; }}
  .kv .v {{ color:#f1f5f9; word-break:break-word; }}
  .legend {{ margin-left:auto; display:flex; gap:8px; font-size:11px; color:#94a3b8; }}
</style>
<script>{cy_js}</script>
</head>
<body>
<div class="shell">
  <div class="toolbar">
    <input id="cySearch" type="text" placeholder="Search node / label / ID..." style="width:180px;" />
    <select id="cyLayout">
      <option value="cose" {"selected" if cy_layout=="cose" else ""}>Force-directed (CoSE)</option>
      <option value="breadthfirst" {"selected" if cy_layout=="breadthfirst" else ""}>Hierarchy</option>
      <option value="grid" {"selected" if cy_layout=="grid" else ""}>Timeline Grid</option>
      <option value="concentric">Concentric</option>
      <option value="circle">Circle</option>
    </select>
    <button id="btnFit">Fit</button>
    <button id="btnReset">Reset View</button>
    <button id="btnHop1">1-Hop Focus</button>
    <button id="btnHop2">2-Hop Focus</button>
    <button id="btnShowAll">Show All</button>
    <div class="legend">
      <span><b style="color:#22c55e;">—</b> Observed</span>
      <span><b style="color:#3b82f6;">—</b> Estimated</span>
      <span><b style="color:#f59e0b;">--</b> Inferred</span>
      <span><b style="color:#a855f7;">··</b> Hypothetical</span>
    </div>
  </div>
  <div class="main">
    <div id="cy"></div>
    <div class="inspector" id="inspector">
      <h4 style="margin:0 0 8px 0; color:#38bdf8;">Provenance Inspector</h4>
      <div style="color:#94a3b8;">Click any node or edge in the Cytoscape.js graph to inspect its epistemic classification, provenance IDs, timing, and reasoning.</div>
    </div>
  </div>
</div>
<script>
const ELEMENTS = {_js_json(elements)};
const SHOW_EDGE_LABELS = {"true" if show_edge_labels else "false"};

const cy = cytoscape({{
  container: document.getElementById('cy'),
  elements: [...ELEMENTS.nodes, ...ELEMENTS.edges],
  style: [
    {{
      selector: 'node',
      style: {{
        'label': 'data(label)',
        'color': '#e2e8f0',
        'font-size': '10px',
        'text-valign': 'bottom',
        'text-margin-y': 4,
        'background-color': 'data(color)',
        'border-color': 'data(border_color)',
        'border-style': 'data(border_style)',
        'border-width': 3.5,
        'shape': 'data(shape)',
        'width': 28,
        'height': 28,
        'text-wrap': 'ellipsis',
        'text-max-width': '110px'
      }}
    }},
    {{
      selector: 'node[thumb != ""]',
      style: {{
        'background-image': 'data(thumb)',
        'background-fit': 'cover',
        'width': 38,
        'height': 38
      }}
    }},
    {{
      selector: 'edge',
      style: {{
        'width': 'data(width)',
        'line-color': 'data(color)',
        'target-arrow-color': 'data(color)',
        'target-arrow-shape': 'triangle',
        'curve-style': 'bezier',
        'line-style': 'data(lineStyle)',
        'label': SHOW_EDGE_LABELS ? 'data(label)' : '',
        'font-size': '9px',
        'color': '#cbd5e1',
        'text-rotation': 'autorotate',
        'text-background-color': '#0b1220',
        'text-background-opacity': 0.8
      }}
    }},
    {{
      selector: '.dimmed',
      style: {{ 'opacity': 0.16 }}
    }},
    {{
      selector: ':selected',
      style: {{ 'border-width': 4, 'border-color': '#38bdf8', 'line-color': '#38bdf8', 'target-arrow-color': '#38bdf8' }}
    }}
  ],
  layout: {{ name: document.getElementById('cyLayout').value, animate: false }}
}});

function esc(s) {{
  return String(s == null ? '' : s).replace(/[&<>"]/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}}[c]));
}}

function showNodeInspector(d) {{
  const conf = d.confidence != null ? (Math.round(d.confidence * 100) + '%') : '-';
  const img = d.thumb ? `<img src="${{d.thumb}}" alt="Detection image of ${{esc(d.full_label)}}" style="width:100%;max-height:140px;object-fit:contain;border-radius:6px;margin-bottom:8px;border:1px solid #334155;" />` : '';
  document.getElementById('inspector').innerHTML = `
    <h4 style="margin:0 0 6px 0;color:#38bdf8;">${{esc(d.full_label)}}</h4>
    <span class="badge ep-${{esc(d.epistemic)}}">${{esc(d.epistemic)}}</span>
    <span class="badge" style="background:#1e293b;color:#cbd5e1;">${{esc(d.type)}}</span>
    <div style="margin-top:8px;">${{img}}</div>
    <div class="kv"><div class="k">Node ID</div><div class="v">${{esc(d.id)}}</div></div>
    <div class="kv"><div class="k">Time</div><div class="v">${{esc(d.time_str)}}</div></div>
    <div class="kv"><div class="k">Camera / Source</div><div class="v">${{esc(d.camera_id)}} / ${{esc(d.source_id)}}</div></div>
    <div class="kv"><div class="k">Confidence / Review</div><div class="v">${{conf}} · ${{esc(d.status)}}</div></div>
    ${{d.sha256 ? `<div class="kv"><div class="k">SHA-256</div><div class="v" style="font-family:monospace;font-size:10px;">${{esc(d.sha256)}}</div></div>` : ''}}
    ${{d.description ? `<div class="kv"><div class="k">Details</div><div class="v">${{esc(d.description)}}</div></div>` : ''}}
    ${{d.note ? `<div class="kv"><div class="k">What this is not</div><div class="v">${{esc(d.note)}}</div></div>` : ''}}
  `;
}}

function showEdgeInspector(d) {{
  const conf = d.confidence != null
    ? (d.measure ? (Number(d.confidence).toFixed(3) + ' (' + d.measure + ')') : (Math.round(d.confidence * 100) + '%'))
    : '-';
  document.getElementById('inspector').innerHTML = `
    <h4 style="margin:0 0 6px 0;color:#f59e0b;">${{esc(d.relation)}}</h4>
    <span class="badge ep-${{esc(d.epistemic)}}">${{esc(d.epistemic)}}</span>
    <span class="badge" style="background:#1e293b;color:#cbd5e1;">${{esc(d.origin)}}</span>
    <div class="kv"><div class="k">From → To</div><div class="v">${{esc(d.source)}} → ${{esc(d.target)}}</div></div>
    <div class="kv"><div class="k">Confidence / Status</div><div class="v">${{esc(conf)}} · ${{esc(d.status)}}</div></div>
    <div class="kv"><div class="k">Clock Basis</div><div class="v">${{esc(d.basis || 'N/A')}}</div></div>
    <div class="kv"><div class="k">Reasoning</div><div class="v">${{esc(d.reasoning)}}</div></div>
    <div class="kv"><div class="k">Provenance IDs</div><div class="v">${{esc(d.provenance || '-')}}</div></div>
    ${{d.note ? `<div class="kv"><div class="k">What this is not</div><div class="v">${{esc(d.note)}}</div></div>` : ''}}
  `;
}}

let selectedNode = null;
cy.on('tap', 'node', evt => {{
  selectedNode = evt.target;
  showNodeInspector(selectedNode.data());
}});
cy.on('tap', 'edge', evt => {{
  selectedNode = null;
  showEdgeInspector(evt.target.data());
}});

document.getElementById('cyLayout').addEventListener('change', e => {{
  cy.layout({{ name: e.target.value, animate: true, animationDuration: 300 }}).run();
}});
document.getElementById('btnFit').addEventListener('click', () => cy.fit(undefined, 25));
document.getElementById('btnReset').addEventListener('click', () => {{
  cy.elements().removeClass('dimmed');
  document.getElementById('cySearch').value = '';
  cy.fit(undefined, 25);
}});
function applyHopFocus(hops) {{
  if (!selectedNode) return;
  let hood = selectedNode.closedNeighborhood();
  if (hops >= 2) hood = hood.closedNeighborhood();
  cy.elements().addClass('dimmed');
  hood.removeClass('dimmed');
  cy.fit(hood, 35);
}}
document.getElementById('btnHop1').addEventListener('click', () => applyHopFocus(1));
document.getElementById('btnHop2').addEventListener('click', () => applyHopFocus(2));
document.getElementById('btnShowAll').addEventListener('click', () => {{
  cy.elements().removeClass('dimmed');
  cy.fit(undefined, 25);
}});
document.getElementById('cySearch').addEventListener('input', e => {{
  const q = e.target.value.trim().toLowerCase();
  if (!q) {{
    cy.elements().removeClass('dimmed');
    return;
  }}
  const matches = cy.nodes().filter(n => {{
    const d = n.data();
    return (d.full_label || '').toLowerCase().includes(q)
      || (d.id || '').toLowerCase().includes(q)
      || (d.type || '').toLowerCase().includes(q);
  }});
  cy.elements().addClass('dimmed');
  matches.closedNeighborhood().removeClass('dimmed');
}});
</script>
</body>
</html>"""
