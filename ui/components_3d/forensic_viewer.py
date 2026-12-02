"""Forensic 3D viewer for spec-compiled GLB reconstructions (Three.js r128, offline bundle).

The GLB is the only source of geometry and motion; the viewer only plays it back with one
AnimationMixer on one timeline and reads each node's glTF extras (trace_type, trace_id,
epistemic, provenance) for inspection, layer toggles and labels.

Investigator functions: orbit / pan / zoom; Blender-authored camera viewpoints; follow
the selected entity; play / pause / seek / frame step / speed (0.25-4x); event list with
previous / next; click any element to inspect its provenance; show / hide each layer and
each evidence category; the original evidence keyframe beside the 3D view, synchronised
to the playhead; a performance readout (fps, draw calls, triangles).
"""

from __future__ import annotations

import base64
import functools
import json
from pathlib import Path
from typing import Any, Dict, Optional

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
THUMB_W = 360
MAX_THUMBS = 80


@functools.lru_cache(maxsize=1)
def _js_bundle() -> str:
    return "\n;\n".join((ASSETS_DIR / n).read_text(encoding="utf-8")
                        for n in ("three.min.js", "OrbitControls.js", "GLTFLoader.js") if (ASSETS_DIR / n).is_file())


def _thumb_b64(path: str) -> Optional[str]:
    """Small JPEG of an evidence keyframe for display (the original file is not modified)."""
    try:
        import cv2

        p = Path(path)
        raw = p.with_name(p.stem + "_raw" + p.suffix)
        target = raw if raw.is_file() else p
        img = cv2.imread(str(target))
        if img is None:
            return None
        h, w = img.shape[:2]
        img = cv2.resize(img, (THUMB_W, int(h * THUMB_W / w)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return base64.b64encode(buf.tobytes()).decode("ascii") if ok else None
    except Exception:
        return None


def viewer_payload(spec: Dict[str, Any]) -> Dict[str, Any]:
    """What the viewer needs besides the GLB: events, per-entity evidence samples, thumbnails."""
    thumbs, ev_samples = {}, {}
    for e in spec.get("entities", []):
        lst = []
        for p in e.get("samples", []):
            if p.get("obs_id"):
                lst.append({"t": p["t"], "t_source": p["t_source"], "obs_id": p["obs_id"], "conf": p.get("conf"),
                            "review": p.get("review"), "bbox": p.get("bbox"), "frame": p.get("frame")})
                if p.get("keyframe") and p["obs_id"] not in thumbs and len(thumbs) < MAX_THUMBS:
                    b = _thumb_b64(p["keyframe"])
                    if b:
                        thumbs[p["obs_id"]] = b
        ev_samples[e["entity_id"]] = {"label": e["label"], "camera_id": e.get("camera_id"), "samples": lst,
                                      "presence": e.get("presence"), "segments": [[e["samples"][a]["t"], e["samples"][b]["t"]]
                                                                                   for a, b in e.get("segments", [])],
                                      "image_size": next((c["image_size"] for c in spec.get("cameras", [])
                                                          if c["source_id"] == e.get("source_id")), None)}
    return {"recon_id": spec.get("recon_id"), "title": spec.get("title"), "duration": spec.get("duration_s", 10),
            "time_basis": spec.get("time_basis"), "environment": spec.get("environment", {}),
            "events": spec.get("events", []), "entities": ev_samples, "thumbs": thumbs,
            "provenance": spec.get("provenance", {}), "quality": spec.get("quality")}


def build_viewer_html(spec: Dict[str, Any], glb_path: str | Path, height: int = 700) -> str:
    glb = Path(glb_path)
    glb_b64 = base64.b64encode(glb.read_bytes()).decode("ascii") if glb.is_file() else ""
    data = json.dumps(viewer_payload(spec), default=str).replace("</", "<\\/")
    return (_TEMPLATE.replace("__HEIGHT__", str(int(height)))
            .replace("__BUNDLE__", _js_bundle())
            .replace("__DATA__", data)
            .replace("__GLB__", glb_b64))


def render_forensic_viewer(spec: Dict[str, Any], glb_path: str | Path, height: int = 700) -> None:
    import streamlit as st

    html = build_viewer_html(spec, glb_path, height)
    if hasattr(st, "iframe"):
        st.iframe(html, height=height + 210)
    else:                                   # Streamlit versions before st.iframe
        import streamlit.components.v1 as components

        components.html(html, height=height + 210, scrolling=False)


_TEMPLATE = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"/>
<style>
:root{--bg:#070b14;--panel:rgba(10,16,28,.92);--line:rgba(148,163,184,.25);--text:#e2e8f0;--muted:#94a3b8;
--obs:#22c55e;--est:#3b82f6;--inf:#f59e0b;--hyp:#a855f7;--accent:#38bdf8}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--text);font:12px/1.45 "Segoe UI",system-ui,sans-serif;overflow:hidden}
#app{display:grid;grid-template-columns:1fr 300px;grid-template-rows:__HEIGHT__px auto;gap:8px;padding:4px}
#stage{grid-column:1;grid-row:1;position:relative;border:1px solid var(--line);border-radius:8px;overflow:hidden;background:var(--bg)}
#side{grid-column:2;grid-row:1 / span 2;display:flex;flex-direction:column;gap:8px;min-height:0;overflow:auto}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:8px 10px}
.h{font:700 10.5px/1.2 ui-monospace,monospace;letter-spacing:.08em;text-transform:uppercase;color:var(--accent);margin-bottom:6px}
.row{display:flex;gap:5px;flex-wrap:wrap;align-items:center}
button{background:#1e293b;color:var(--text);border:1px solid var(--line);border-radius:5px;padding:3px 8px;font-size:11px;cursor:pointer}
button:hover{border-color:var(--accent)} button.on{background:rgba(56,189,248,.2);border-color:var(--accent);color:#7dd3fc}
.chip{display:inline-flex;align-items:center;gap:4px;padding:2px 7px;border-radius:999px;border:1px solid var(--line);cursor:pointer;font-size:11px;user-select:none}
.chip.off{opacity:.35} .dot{width:9px;height:9px;border-radius:50%;display:inline-block}
#hud{position:absolute;left:8px;top:8px;right:8px;display:flex;justify-content:space-between;pointer-events:none;gap:8px}
#hud .panel{pointer-events:auto;max-width:60%}
#banner{color:#fbbf24;font-size:11px;margin-top:3px}
#perf{position:absolute;right:8px;bottom:8px;font:10px ui-monospace,monospace;color:var(--muted);background:var(--panel);padding:3px 6px;border-radius:4px}
#loading{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;color:#7dd3fc;font:12px ui-monospace,monospace}
#labels{position:absolute;inset:0;pointer-events:none;overflow:hidden}
.lbl{position:absolute;transform:translate(-50%,-100%);font-size:10.5px;padding:1px 6px;border-radius:4px;background:rgba(2,6,23,.8);border-left:3px solid;white-space:nowrap}
#controls{grid-column:1;grid-row:2;display:flex;flex-direction:column;gap:6px}
#scrubwrap{position:relative;height:30px}
#scrub{position:absolute;left:0;right:0;top:12px;width:100%;accent-color:var(--accent)}
#ticks{position:absolute;left:8px;right:8px;top:0;height:10px}
.tick{position:absolute;width:2px;height:10px;cursor:pointer}
#segs{position:absolute;left:8px;right:8px;top:26px;height:4px}
.seg{position:absolute;height:4px;border-radius:2px;opacity:.75}
#time{font:12px ui-monospace,monospace;color:var(--accent);min-width:150px;text-align:right}
#insp{font-size:11.5px;word-break:break-word} #insp table{width:100%;border-collapse:collapse}
#insp td{border-top:1px solid var(--line);padding:2px 3px;vertical-align:top} #insp td:first-child{color:var(--muted);width:38%}
.badge{display:inline-block;padding:1px 6px;border-radius:4px;font:700 10px ui-monospace,monospace;border:1px solid}
#evlist{max-height:170px;overflow:auto} .ev{padding:2px 4px;border-radius:4px;cursor:pointer;display:flex;gap:6px}
.ev:hover{background:#1e293b} .ev.cur{background:rgba(56,189,248,.18)}
#evimg{width:100%;border-radius:4px;border:1px solid var(--line);display:block}
#evwrap{position:relative} #evbox{position:absolute;border:2px solid var(--obs);pointer-events:none}
.muted{color:var(--muted)}
</style></head><body>
<div id="app">
 <div id="stage">
  <div id="loading">Loading compiled reconstruction…</div>
  <div id="labels"></div>
  <div id="hud">
   <div class="panel"><div class="h" id="title">3D reconstruction</div>
    <div class="row" id="cats"></div><div id="banner"></div></div>
   <div class="panel"><div class="h">Views</div><div class="row" id="views"></div></div>
  </div>
  <div id="perf"></div>
 </div>
 <div id="side">
  <div class="panel"><div class="h">Inspector</div><div id="insp" class="muted">Click an avatar, marker, path, camera or object to see where it comes from.</div></div>
  <div class="panel"><div class="h">Original evidence at playhead</div><div id="evwrap"><img id="evimg" alt=""/><div id="evbox"></div></div>
   <div id="evcap" class="muted">Select an entity to see its nearest evidence frame.</div></div>
  <div class="panel"><div class="h">Layers</div><div class="row" id="layers"></div></div>
  <div class="panel"><div class="h">Events</div><div id="evlist"></div></div>
 </div>
 <div id="controls" class="panel">
  <div class="row">
   <button id="play">▶ Play</button><button id="prevEv">⏮ Event</button><button id="stepB">−1f</button>
   <button id="stepF">+1f</button><button id="nextEv">Event ⏭</button>
   <span class="muted">Speed</span><span id="speeds" class="row"></span>
   <span style="flex:1"></span><span id="time">0.00 s</span>
  </div>
  <div id="scrubwrap"><div id="ticks"></div><input id="scrub" type="range" min="0" step="0.01" value="0"/><div id="segs"></div></div>
 </div>
</div>
<script>__BUNDLE__</script>
<script>
const D = __DATA__;
const GLB = "__GLB__";
const CAT = {OBSERVED:"#22c55e",ESTIMATED:"#3b82f6",INFERRED:"#f59e0b",HYPOTHETICAL:"#a855f7"};
const LAYERS = {entity:"Avatars",uncertainty:"Uncertainty",trajectory:"Paths",evidence:"Evidence markers",
  scene_object:"Detected objects",link:"Inferred links",fov:"Camera FOV",camera:"Cameras",zone:"Floors",
  zone_border:"Floor edges",environment:"Preset environment"};
const $ = id => document.getElementById(id);
// Keyboard access (WCAG 2.1.1): a clickable chip or list row also works with Tab, then Enter or Space.
function kb(el, label){ el.tabIndex = 0; el.setAttribute("role", "button"); if(label) el.setAttribute("aria-label", label);
  el.addEventListener("keydown", ev => { if(ev.key === "Enter" || ev.key === " "){ ev.preventDefault(); el.click(); } });
  return el; }
let T = 0, playing = false, speed = 1, dur = Math.max(1, +D.duration || 10), mixer = null, selected = null, follow = false;
const catOn = {OBSERVED:true,ESTIMATED:true,INFERRED:true,HYPOTHETICAL:true}, layerOn = {};
const nodes = [], pickables = [], entities = {};
$("title").textContent = (D.title || "3D reconstruction") + "  ·  " + (D.recon_id || "");
$("banner").textContent = [D.time_basis, (D.environment||{}).note].filter(Boolean).join("  —  ");

// ---------- renderer ----------
const stage = $("stage");
const renderer = new THREE.WebGLRenderer({antialias:true, preserveDrawingBuffer:true});
renderer.setPixelRatio(Math.min(window.devicePixelRatio||1, 2));
renderer.outputEncoding = THREE.sRGBEncoding;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.shadowMap.enabled = true;
stage.appendChild(renderer.domElement);
const scene = new THREE.Scene(); scene.background = new THREE.Color(0x070b14);
const camera = new THREE.PerspectiveCamera(45, 1, 0.05, 400);
const controls = new THREE.OrbitControls(camera, renderer.domElement);
// The canvas can take keyboard focus: arrow keys then pan the view. The view buttons, the Events list and the
// Inspector give the same information without a mouse.
renderer.domElement.tabIndex = 0;
renderer.domElement.setAttribute("role", "img");
renderer.domElement.setAttribute("aria-label", "3D reconstruction. When focused, arrow keys pan the view. Use the view "
  + "buttons for viewpoints and the Events list and Inspector for the same information as text.");
controls.listenToKeyEvents(renderer.domElement);
controls.enableDamping = true; controls.screenSpacePanning = true;
controls.addEventListener("start", () => { follow = false; markView(null); });
scene.add(new THREE.HemisphereLight(0xdbe4f0, 0x1e293b, 0.75));
const sun = new THREE.DirectionalLight(0xffffff, 1.1); sun.position.set(8, 16, 10); sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048); sun.shadow.bias = -0.0008; sun.shadow.normalBias = 0.03; scene.add(sun);
function resize(){ const w = stage.clientWidth, h = stage.clientHeight; renderer.setSize(w, h); camera.aspect = w / h; camera.updateProjectionMatrix(); }
window.addEventListener("resize", resize); resize();

// ---------- helpers ----------
function info(o){ while(o){ if(o.userData && o.userData.trace_type) return o; o = o.parent; } return null; }
function parse(v){ if(typeof v !== "string") return v; const s = v.trim(); if(s[0]==="{"||s[0]==="["){ try{return JSON.parse(s);}catch(e){} } return v; }
function fmt(t){ return (+t).toFixed(2) + " s"; }
function esc(s){ return String(s).replace(/[&<>]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;"}[c])); }
function badge(cat){ const c = CAT[cat] || "#94a3b8"; return `<span class="badge" style="color:${c};border-color:${c}">${cat||"—"}</span>`; }

// ---------- category chips, layers, speeds ----------
Object.keys(CAT).forEach(k => { const s = document.createElement("span"); s.className = "chip";
  s.innerHTML = `<i class="dot" style="background:${CAT[k]}"></i>${k}`; s.title = {
   OBSERVED:"Detected in a camera at that time", ESTIMATED:"Computed from a detection (position, path, uncertainty)",
   INFERRED:"Reasoned link; route not observed", HYPOTHETICAL:"Narrative or illustrative, not evidence"}[k];
  s.onclick = () => { catOn[k] = !catOn[k]; s.classList.toggle("off", !catOn[k]); s.setAttribute("aria-pressed", String(catOn[k])); applyVis(); };
  kb(s, k + " elements: show or hide"); s.setAttribute("aria-pressed", "true"); $("cats").appendChild(s); });
[0.25, 0.5, 1, 2, 4].forEach(v => { const b = document.createElement("button"); b.textContent = v + "×"; if(v===1) b.classList.add("on");
  b.onclick = () => { speed = v; document.querySelectorAll("#speeds button").forEach(x => x.classList.remove("on")); b.classList.add("on"); };
  $("speeds").appendChild(b); });

// ---------- events ----------
const EV = (D.events || []).slice().sort((a,b) => a.t - b.t);
function buildEvents(){
  const list = $("evlist"); list.innerHTML = "";
  EV.forEach((e, i) => { const d = document.createElement("div"); d.className = "ev"; d.dataset.i = i;
    d.innerHTML = `<span style="color:${CAT[e.epistemic]||"#94a3b8"}">●</span><span class="muted">${fmt(e.t)}</span><span>${esc(e.label)}</span>`;
    d.onclick = () => { seek(e.t); const n = entities[e.entity_id]; if(n) select(n); };
    kb(d, "Go to " + fmt(e.t) + ": " + e.label); list.appendChild(d);
    const tk = document.createElement("div"); tk.className = "tick"; tk.style.left = (100 * e.t / dur) + "%";
    tk.style.background = CAT[e.epistemic] || "#94a3b8"; tk.title = fmt(e.t) + " " + e.label; tk.onclick = () => seek(e.t);
    $("ticks").appendChild(tk); });
}
$("prevEv").onclick = () => { const e = [...EV].reverse().find(e => e.t < T - 0.02); if(e) seek(e.t); };
$("nextEv").onclick = () => { const e = EV.find(e => e.t > T + 0.02); if(e) seek(e.t); };
$("stepB").onclick = () => { playing = false; upPlay(); seek(T - 1/24); };
$("stepF").onclick = () => { playing = false; upPlay(); seek(T + 1/24); };
$("play").onclick = () => { playing = !playing; upPlay(); };
function upPlay(){ $("play").textContent = playing ? "⏸ Pause" : "▶ Play"; }
$("scrub").oninput = e => { playing = false; upPlay(); seek(+e.target.value); };

function seek(t){
  T = Math.max(0, Math.min(dur, t));
  if(mixer) mixer.setTime(T);
  $("scrub").value = T; $("time").textContent = fmt(T) + " / " + fmt(dur);
  let cur = -1; EV.forEach((e, i) => { if(e.t <= T + 1e-3) cur = i; });
  document.querySelectorAll(".ev").forEach(d => d.classList.toggle("cur", +d.dataset.i === cur));
  updateEvidence();
}

// ---------- views ----------
const views = [];
function markView(b){ document.querySelectorAll("#views button").forEach(x => x.classList.toggle("on", x === b)); }
function addView(name, fn){ const b = document.createElement("button"); b.textContent = name; b.onclick = () => { fn(); markView(b); };
  $("views").appendChild(b); return b; }
function frameBox(box, dir){
  const c = box.getCenter(new THREE.Vector3()), s = box.getSize(new THREE.Vector3()).length();
  controls.target.copy(c); camera.position.copy(c.clone().add(dir.clone().normalize().multiplyScalar(s * 0.9))); controls.update();
}

// ---------- visibility ----------
function applyVis(){
  nodes.forEach(o => { const u = o.userData; const cat = u.epistemic || ""; const lay = u.trace_type;
    let v = (layerOn[lay] !== false) && (!cat || catOn[cat] !== false);
    o.visible = v; });
}

// ---------- inspector ----------
function select(o){
  selected = o; const u = o.userData;
  const rows = Object.keys(u).filter(k => !["trace_type","epistemic","label"].includes(k)).map(k => {
    let v = parse(u[k]); if(typeof v === "object") v = `<code>${esc(JSON.stringify(v))}</code>`; else v = esc(v);
    return `<tr><td>${esc(k)}</td><td>${v}</td></tr>`; }).join("");
  $("insp").innerHTML = `<div style="margin-bottom:4px">${badge(u.epistemic)} <b>${esc(u.label || u.trace_id)}</b></div>
    <div class="muted" style="margin-bottom:4px">${esc(u.trace_type)}</div><table>${rows}</table>
    ${u.trace_type === "entity" ? '<div class="row" style="margin-top:6px"><button id="fol">Follow</button></div>' : ""}`;
  const f = $("fol"); if(f) f.onclick = () => { follow = true; markView(null); };
  if(u.t !== undefined && u.trace_type === "evidence") seek(+u.t);
  updateEvidence();
}
const ray = new THREE.Raycaster(), ptr = new THREE.Vector2(); let downAt = null;
renderer.domElement.addEventListener("pointerdown", e => { downAt = [e.clientX, e.clientY]; });
renderer.domElement.addEventListener("pointerup", e => {
  if(!downAt || Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) > 4) return;
  const r = renderer.domElement.getBoundingClientRect();
  ptr.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
  ray.setFromCamera(ptr, camera);
  const hit = ray.intersectObjects(pickables, true).find(h => { let o = h.object; while(o){ if(!o.visible) return false; o = o.parent; }
    const s = new THREE.Vector3(); h.object.getWorldScale(s); return s.x > 0.01; });
  if(hit){ const o = info(hit.object); if(o) select(o); }
});

// ---------- original evidence at playhead ----------
function updateEvidence(){
  const img = $("evimg"), cap = $("evcap"), box = $("evbox");
  let eid = null;
  if(selected){ const u = selected.userData; eid = u.trace_type === "entity" ? u.trace_id : (u.entity_id || null); }
  const E = eid && D.entities[eid];
  if(!E || !E.samples.length){ img.style.display = "none"; box.style.display = "none";
    cap.textContent = selected ? "No evidence record for this element." : "Select an entity to see its nearest evidence frame."; return; }
  let best = E.samples[0]; E.samples.forEach(s => { if(Math.abs(s.t - T) < Math.abs(best.t - T)) best = s; });
  const visible = E.segments.some(g => T >= g[0] - 0.05 && T <= g[1] + 0.05);
  const b64 = D.thumbs[best.obs_id];
  if(b64){ img.src = "data:image/jpeg;base64," + b64; img.alt = "Original evidence frame nearest the playhead, at "
    + fmt(best.t) + " (" + best.obs_id + ")"; img.style.display = "block"; } else img.style.display = "none";
  if(b64 && best.bbox && E.image_size){ const sx = 100 / E.image_size[0], sy = 100 / E.image_size[1];
    Object.assign(box.style, {display:"block", left: best.bbox[0]*sx + "%", top: best.bbox[1]*sy + "%",
      width: (best.bbox[2]-best.bbox[0])*sx + "%", height: (best.bbox[3]-best.bbox[1])*sy + "%"}); } else box.style.display = "none";
  const dt = T - best.t;
  cap.innerHTML = `${badge("OBSERVED")} ${esc(E.label)} · ${esc(E.camera_id||"")} · recording ${fmt(best.t_source)}
   · conf ${best.conf != null ? (best.conf*100).toFixed(0)+"%" : "—"} · review ${esc(best.review||"Pending")}<br>
   <span class="muted">Observation ${esc(best.obs_id)} — ${Math.abs(dt) < 0.06 ? "at the playhead" : (Math.abs(dt).toFixed(2) + " s " + (dt > 0 ? "before" : "after") + " the playhead")}${visible ? "" : " · entity NOT observed at the playhead"}</span>`;
}

// ---------- labels ----------
const labelEls = new Map();
function updateLabels(){
  const host = $("labels"); const w = stage.clientWidth, h = stage.clientHeight;
  Object.values(entities).forEach(o => {
    let el = labelEls.get(o); if(!el){ el = document.createElement("div"); el.className = "lbl"; host.appendChild(el); labelEls.set(o, el);
      el.style.borderColor = CAT[o.userData.epistemic] || "#94a3b8"; el.textContent = o.userData.label || o.userData.trace_id; }
    const s = new THREE.Vector3(); o.getWorldScale(s);
    const p = new THREE.Vector3(); o.getWorldPosition(p); p.y += 1.95; p.project(camera);
    const show = o.visible && s.x > 0.01 && p.z < 1 && layerOn.entity !== false;
    el.style.display = show ? "block" : "none";
    if(show){ el.style.left = ((p.x + 1) / 2 * w) + "px"; el.style.top = ((1 - p.y) / 2 * h) + "px"; }
  });
}

// ---------- load ----------
function b64buf(b){ const s = atob(b), a = new Uint8Array(s.length); for(let i = 0; i < s.length; i++) a[i] = s.charCodeAt(i); return a.buffer; }
const perf = {frames:0, last:performance.now(), fps:0};
function boot(){
  if(!GLB){ $("loading").textContent = "Compiled GLB not found — generate the reconstruction first."; return; }
  const t0 = performance.now();
  new THREE.GLTFLoader().parse(b64buf(GLB), "", gltf => {
    const root = gltf.scene; scene.add(root);
    const types = new Set();
    root.traverse(o => {
      if(o.isMesh){ o.castShadow = true; o.receiveShadow = true; if(o.material){ o.material.side = THREE.DoubleSide; } }
      if(o.userData && o.userData.trace_type){ nodes.push(o); types.add(o.userData.trace_type);
        if(["entity","evidence","scene_object","camera","link","trajectory","fov","zone","uncertainty"].includes(o.userData.trace_type)) pickables.push(o);
        if(o.userData.trace_type === "entity") entities[o.userData.trace_id] = o; }
    });
    Object.keys(LAYERS).filter(k => types.has(k)).forEach(k => { layerOn[k] = true; const s = document.createElement("span");
      s.className = "chip"; s.textContent = LAYERS[k]; s.onclick = () => { layerOn[k] = !layerOn[k]; s.classList.toggle("off", !layerOn[k]); s.setAttribute("aria-pressed", String(layerOn[k])); applyVis(); };
      kb(s, LAYERS[k] + " layer: show or hide"); s.setAttribute("aria-pressed", "true");
      $("layers").appendChild(s); });
    mixer = new THREE.AnimationMixer(root);
    (gltf.animations || []).forEach(c => { const a = mixer.clipAction(c); a.setLoop(THREE.LoopOnce, 1); a.clampWhenFinished = true; a.play();
      dur = Math.max(dur, c.duration); });
    $("scrub").max = dur.toFixed(2);
    const box = new THREE.Box3().setFromObject(root);
    addView("Orbit", () => { follow = false; frameBox(box, new THREE.Vector3(0.0, 0.9, 1.0)); });
    addView("Top", () => { follow = false; frameBox(box, new THREE.Vector3(0.0001, 1, 0.0001)); });
    root.traverse(o => { if(o.isCamera && o.name.startsWith("VIEW_") && o.name !== "VIEW_Overview"){
      addView(o.name.replace("VIEW_", "📷 "), () => { follow = false; const p = new THREE.Vector3(), d = new THREE.Vector3();
        o.getWorldPosition(p); o.getWorldDirection(d); camera.position.copy(p.clone().add(d.clone().multiplyScalar(0.5)));
        controls.target.copy(p.clone().add(d.multiplyScalar(4))); controls.update(); }); } });
    document.querySelector("#views button").click();
    buildEvents();
    // observed intervals per entity under the scrubber
    Object.entries(D.entities).forEach(([id, E]) => E.segments.forEach(g => { const s = document.createElement("div"); s.className = "seg";
      s.style.left = (100 * g[0] / dur) + "%"; s.style.width = Math.max(0.3, 100 * (g[1] - g[0]) / dur) + "%";
      s.style.background = CAT[E.presence] || CAT.OBSERVED; s.title = E.label + " observed " + fmt(g[0]) + "–" + fmt(g[1]); $("segs").appendChild(s); }));
    applyVis(); seek(0);
    const q = new URLSearchParams((location.hash || "").slice(1));     // e.g. #t=3.6&view=2&select=<entity id>
    if(q.get("view")) window.__trace.setView(+q.get("view"));
    if(q.get("select")) window.__trace.select(q.get("select"));
    if(q.get("t")) seek(+q.get("t"));
    if(q.get("play")) window.__trace.play();
    $("loading").style.display = "none";
    window.__TRACE_LOAD_MS = performance.now() - t0; window.__TRACE_READY = true;
  }, err => { $("loading").textContent = "Failed to load GLB: " + err; });
}
let last = performance.now();
function loop(now){
  requestAnimationFrame(loop);
  const dt = Math.min(0.1, (now - last) / 1000); last = now;
  if(playing){ let n = T + dt * speed; if(n > dur){ n = dur; playing = false; upPlay(); } seek(n); }
  if(follow && selected){ const p = new THREE.Vector3(); selected.getWorldPosition(p); p.y += 1.0;
    const off = camera.position.clone().sub(controls.target); controls.target.lerp(p, 0.15); camera.position.copy(controls.target.clone().add(off)); }
  controls.update(); renderer.render(scene, camera); updateLabels();
  perf.frames++; if(now - perf.last > 1000){ perf.fps = perf.frames * 1000 / (now - perf.last); perf.frames = 0; perf.last = now;
    const i = renderer.info; $("perf").textContent = `${perf.fps.toFixed(0)} fps · ${i.render.calls} draws · ${(i.render.triangles/1000).toFixed(0)}k tris`;
    window.__TRACE_PERF = {fps: perf.fps, calls: i.render.calls, triangles: i.render.triangles}; }
}
window.__trace = {seek, select: id => { const n = entities[id]; if(n) select(n); }, setView: i => document.querySelectorAll("#views button")[i].click(),
  play: () => { playing = true; upPlay(); }};
boot(); requestAnimationFrame(loop);
</script></body></html>
"""
