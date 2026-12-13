"""Pure Three.js Runtime Viewer & Playback Controller for Blender-Compiled GLB Scenes.

Architecture:
- BLENDER (Animation & Asset Authority):
  All human characters, skeletal rigs, world-space root movement, turning, skeletal
  clips (Idle, Walk, Run, Turn, LookAround, PickUp, Drop, Carry, Sit, StandUp, OpenDoor),
  environments, furniture, vehicles, backpacks, and door swings are authored in Blender
  and exported into outputs/blender_scenes/<recon_id>.glb.
- THREE.JS (Runtime Viewer & Playback Controller ONLY):
  Loads the compiled Blender GLB, drives a single THREE.AnimationMixer(gltf.scene) via
  mixer.setTime(t), manages Play/Pause/Reset/Speed/Scrubber, camera presets, and
  synchronized forensic event markers & inspector HUD. Zero JS procedural character or
  environment geometry or movement overrides.
"""

from __future__ import annotations

import base64
import functools
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit.components.v1 as components

ASSETS_DIR = Path(__file__).resolve().parent / "assets"


@functools.lru_cache(maxsize=1)
def _load_local_js_bundle() -> str:
    """Read local Three.js r128 scripts once and cache in memory."""
    scripts = []
    for name in ("three.min.js", "OrbitControls.js", "GLTFLoader.js"):
        p = ASSETS_DIR / name
        if p.is_file():
            scripts.append(p.read_text(encoding="utf-8"))
    return "\n;\n".join(scripts)


def _read_glb_base64(glb_path: Path | str | None) -> str:
    if not glb_path:
        return ""
    p = Path(glb_path)
    if not p.is_file():
        return ""
    return base64.b64encode(p.read_bytes()).decode("ascii")


def render_detroit_3d_viewer(
    scene_config: Dict[str, Any],
    events: List[Dict[str, Any]],
    selected_event_id: Optional[str] = None,
    compiled_glb_path: Optional[str] = None,
    height: int = 680,
) -> None:
    """Embed pure Three.js GLB viewer playing a Blender-compiled scene."""
    js_bundle = _load_local_js_bundle()
    scene_b64 = _read_glb_base64(compiled_glb_path)

    # Safe inside <script>: event text typed by an investigator cannot close the script block.
    payload = json.dumps({
        "scene": scene_config,
        "events": events,
        "selected_event_id": selected_event_id or "",
    }, default=str).replace("</", "<\\/").replace("<!--", "<\\!--")

    html_code = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: #050913;
    color: #e2e8f0;
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    overflow: hidden;
    user-select: none;
  }}
  #wrap {{
    position: relative;
    width: 100%;
    height: {height}px;
    border: 1px solid rgba(56, 189, 248, 0.35);
    border-radius: 10px;
    overflow: hidden;
    background: #050913;
  }}
  canvas {{ display: block; width: 100%; height: 100%; }}
  .hud-top {{
    position: absolute; top: 12px; left: 12px; right: 12px;
    display: flex; justify-content: space-between; align-items: flex-start;
    pointer-events: none; gap: 10px;
  }}
  .hud-panel {{
    pointer-events: auto;
    background: rgba(8, 15, 30, 0.86);
    backdrop-filter: blur(10px);
    border: 1px solid rgba(56, 189, 248, 0.3);
    border-radius: 8px;
    padding: 8px 12px;
    font-size: 12px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.45);
  }}
  .hud-title {{
    font-family: monospace; font-size: 11px; font-weight: 700;
    letter-spacing: 0.08em; color: #38bdf8; text-transform: uppercase;
  }}
  .legend {{
    display: flex; gap: 10px; margin-top: 5px; font-size: 11px; flex-wrap: wrap;
  }}
  .dot {{ display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 4px; }}
  .btn-row {{ display: flex; gap: 5px; flex-wrap: wrap; margin-top: 5px; }}
  button {{
    background: rgba(30, 41, 59, 0.9);
    color: #e2e8f0;
    border: 1px solid rgba(148, 163, 184, 0.3);
    border-radius: 5px;
    padding: 4px 8px;
    font-size: 11px;
    cursor: pointer;
    font-weight: 600;
    transition: all 0.15s;
  }}
  button:hover {{ border-color: #38bdf8; color: #38bdf8; }}
  button.active {{ background: rgba(56, 189, 248, 0.24); border-color: #38bdf8; color: #7dd3fc; }}
  #event-inspector {{
    position: absolute; top: 94px; right: 12px; width: 290px;
    background: rgba(8, 15, 30, 0.9);
    backdrop-filter: blur(10px);
    border: 1px solid rgba(56, 189, 248, 0.35);
    border-left: 4px solid #38bdf8;
    border-radius: 8px; padding: 10px 12px;
    font-size: 11.5px; line-height: 1.45;
    pointer-events: auto;
    box-shadow: 0 8px 24px rgba(0,0,0,0.45);
  }}
  #cctv-overlay {{
    position: absolute; top: 94px; left: 12px;
    display: none;
    background: rgba(15, 23, 42, 0.8);
    border: 1px solid rgba(239, 68, 68, 0.6);
    border-radius: 6px; padding: 5px 10px;
    font-family: monospace; font-size: 11px; color: #fca5a5;
  }}
  .hud-bottom {{
    position: absolute; bottom: 12px; left: 12px; right: 12px;
    background: rgba(8, 15, 30, 0.9);
    backdrop-filter: blur(10px);
    border: 1px solid rgba(56, 189, 248, 0.35);
    border-radius: 8px; padding: 10px 14px;
    display: flex; flex-direction: column; gap: 6px;
  }}
  .controls-bar {{
    display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
  }}
  input[type="range"] {{
    flex: 1; min-width: 180px; accent-color: #38bdf8; cursor: pointer;
  }}
  .badge {{
    display: inline-block; padding: 1px 6px; border-radius: 4px;
    font-family: monospace; font-size: 10px; font-weight: 700;
  }}
  .approx-banner {{
    margin-top: 4px; font-size: 10px; color: #fbbf24;
  }}
  #loading-badge {{
    position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%);
    background: rgba(8, 15, 30, 0.94); border: 1px solid #38bdf8;
    padding: 14px 22px; border-radius: 8px; font-family: monospace; font-size: 12px;
    color: #7dd3fc; z-index: 20; max-width: 80%; text-align: center;
  }}
</style>
</head>
<body>
<div id="wrap">
  <div id="loading-badge">Loading Blender-Authored GLB Scene...</div>
  <div id="canvas-host" style="width:100%;height:100%;"></div>

  <div class="hud-top">
    <div class="hud-panel">
      <div class="hud-title">TRACE-AI // BLENDER-DRIVEN 3D VIEWER (PURE GLB PLAYBACK)</div>
      <div class="legend">
        <span><i class="dot" style="background:#38bdf8;"></i>OBSERVED</span>
        <span><i class="dot" style="background:#3b82f6;"></i>ESTIMATED</span>
        <span><i class="dot" style="background:#f59e0b;"></i>INFERRED</span>
        <span><i class="dot" style="background:#a855f7;"></i>HYPOTHETICAL</span>
        <span><i class="dot" style="background:#ef4444;"></i>CONFLICT</span>
      </div>
      <div class="approx-banner" id="approx-note"></div>
    </div>

    <div class="hud-panel">
      <div class="hud-title">CAMERA &amp; OVERLAYS</div>
      <div class="btn-row">
        <button class="cam-btn active" onclick="setCamPreset('overview', this)">Overview</button>
        <button class="cam-btn" onclick="setCamPreset('top', this)">Top-Down</button>
        <button class="cam-btn" onclick="setCamPreset('third', this)">3rd-Person</button>
        <button class="cam-btn" onclick="setCamPreset('cctv', this)">CCTV POV</button>
        <button class="cam-btn" onclick="setCamPreset('closeup', this)">Close-Up</button>
        <button class="active" onclick="toggleLayer('paths', this)">Paths</button>
        <button class="active" onclick="toggleLayer('markers', this)">Markers</button>
      </div>
    </div>
  </div>

  <div id="cctv-overlay">● REC // CCTV CAMERA FEED PERSPECTIVE</div>

  <div id="event-inspector">
    <div class="hud-title">ACTIVE EVENT INSPECTOR</div>
    <div id="insp-body" style="margin-top:6px; color:#cbd5e1;">
      Select a timeline moment or click an evidence marker to inspect provenance.
    </div>
  </div>

  <div class="hud-bottom">
    <div class="controls-bar">
      <button id="btn-play" onclick="togglePlay()">▶ Play</button>
      <button onclick="resetPlayback()">⏮ Reset</button>
      <span style="font-size:11px; font-family:monospace; color:#94a3b8;">SPEED:</span>
      <button class="spd-btn" onclick="setSpeed(0.5, this)">0.5x</button>
      <button class="spd-btn active" onclick="setSpeed(1, this)">1x</button>
      <button class="spd-btn" onclick="setSpeed(2, this)">2x</button>
      <button class="spd-btn" onclick="setSpeed(4, this)">4x</button>
      <input id="scrubber" type="range" min="0" max="10" step="0.02" value="0" oninput="scrubTo(this.value)" />
      <span id="time-readout" style="font-family:monospace; font-size:12px; color:#38bdf8; min-width:95px; text-align:right;">0.0s / 0.0s</span>
    </div>
  </div>
</div>

<script>
{js_bundle}
</script>
<script>
const DATA = {payload};
const SCENE_B64 = "{scene_b64}";

const sceneCfg = DATA.scene || {{}};
const events = DATA.events || [];
const initialSelectedId = DATA.selected_event_id || "";

const EPI_COLORS = {{
  OBSERVED: 0x38bdf8,
  ESTIMATED: 0x3b82f6,
  INFERRED: 0xf59e0b,
  HYPOTHETICAL: 0xa855f7,
  CONFLICT: 0xef4444
}};

const approxNote = document.getElementById("approx-note");
if (sceneCfg.is_approximate_geometry) {{
  approxNote.textContent = "⚠ APPROXIMATE GEOMETRY — Blender-compiled spatial schematic (not laser survey) · grid is schematic, not metric";
}}

let maxTime = 8.0;
if (events.length > 0) {{
  maxTime = Math.max(5.0, ...events.map(e => Number(e.end_sec || e.timestamp_sec || 0) + 1.0));
}}
const scrubber = document.getElementById("scrubber");
scrubber.max = maxTime.toFixed(2);

let currentTime = 0.0;
let isPlaying = false;
let playSpeed = 1.0;
let camMode = "overview";
let camTransition = null;
let layers = {{ paths: true, markers: true }};
let activeEventGlobal = null;

// Renderer
const host = document.getElementById("canvas-host");
const renderer = new THREE.WebGLRenderer({{ antialias: true, powerPreference: "high-performance" }});
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setSize(host.clientWidth, host.clientHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.15;
renderer.outputEncoding = THREE.sRGBEncoding;
host.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x060b16);
scene.fog = new THREE.FogExp2(0x060b16, 0.015);

const camera = new THREE.PerspectiveCamera(46, host.clientWidth / host.clientHeight, 0.1, 150);
camera.position.set(10.5, 8.5, 11.5);

const controls = new THREE.OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.07;
controls.maxPolarAngle = Math.PI / 2 - 0.03;
controls.minDistance = 1.8;
controls.maxDistance = 38;
controls.addEventListener("start", () => {{ camTransition = null; }});

// Lighting for Blender PBR materials
scene.add(new THREE.HemisphereLight(0xcbd5e1, 0x0f172a, 0.6));
const keyLight = new THREE.DirectionalLight(0xf8fafc, 1.2);
keyLight.position.set(7, 14, 9);
keyLight.castShadow = true;
keyLight.shadow.mapSize.set(1024, 1024);
keyLight.shadow.bias = -0.0005;
scene.add(keyLight);
const fillLight = new THREE.DirectionalLight(0x38bdf8, 0.4);
fillLight.position.set(-9, 6, -8);
scene.add(fillLight);

// Orientation grid only: the layout is a schematic, so the grid is NOT a metric scale
const grid = new THREE.GridHelper(24, 24, 0x1e3a5f, 0x0f2544);
grid.position.y = 0.005;
grid.material.transparent = true;
grid.material.opacity = 0.25;
scene.add(grid);

// Event path lines & clickable evidence beacons (HUD overlays only)
const pathGroup = new THREE.Group();
const markerGroup = new THREE.Group();
scene.add(pathGroup);
scene.add(markerGroup);
const markerObjects = [];

function eventColorHex(ev) {{
  if (ev.conflict_group) return EPI_COLORS.CONFLICT;
  return EPI_COLORS[ev.epistemic_display || ev.epistemic_status] || EPI_COLORS.HYPOTHETICAL;
}}

events.forEach((ev, idx) => {{
  const col = eventColorHex(ev);
  const p1 = new THREE.Vector3(Number(ev.pos_x || 0), 0.05, Number(ev.pos_z || 0));
  const p2 = new THREE.Vector3(Number(ev.dest_x || ev.pos_x || 0), 0.05, Number(ev.dest_z || ev.pos_z || 0));
  if (p1.distanceTo(p2) > 0.05) {{
    const lineGeo = new THREE.BufferGeometry().setFromPoints([p1, p2]);
    const mat = ((ev.epistemic_display || ev.epistemic_status) === "OBSERVED" && !ev.conflict_group)
      ? new THREE.LineBasicMaterial({{ color: col, transparent: true, opacity: 0.9 }})
      : new THREE.LineDashedMaterial({{ color: col, dashSize: 0.25, gapSize: 0.14, transparent: true, opacity: 0.88 }});
    const line = new THREE.Line(lineGeo, mat);
    if (line.computeLineDistances) line.computeLineDistances();
    pathGroup.add(line);
  }}
  const marker = new THREE.Mesh(
    new THREE.OctahedronGeometry(0.15, 0),
    new THREE.MeshStandardMaterial({{ color: col, emissive: col, emissiveIntensity: 0.8, roughness: 0.2 }})
  );
  marker.position.set(p2.x, 0.34, p2.z);
  marker.userData = {{ event: ev, index: idx }};
  markerGroup.add(marker);
  markerObjects.push(marker);
}});

// Single Blender AnimationMixer authority
let sceneMixer = null;
const entityExtras = {{}};   // glTF extras of entity nodes (trace_id -> kind, object_class, epistemic)
let primaryTargetNode = null;
const sceneCams = sceneCfg.cameras || [];

function b64ToArrayBuffer(b64) {{
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes.buffer;
}}

function esc(s) {{
  // Event text comes from investigators' narratives: show it as text, never as markup.
  return String(s === undefined || s === null ? "" : s).replace(/[&<>"']/g,
    c => ({{"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}}[c]));
}}

function showInspector(ev) {{
  const box = document.getElementById("insp-body");
  if (!ev) return;
  // HUD class = the class the spec / GLB carries (legacy_event_epistemic), never the raw stored value
  const cls = ev.epistemic_display || ev.epistemic_status;
  const col = ev.conflict_group ? "#ef4444" : (
    cls === "OBSERVED" ? "#38bdf8" : (cls === "ESTIMATED" ? "#3b82f6" : (cls === "INFERRED" ? "#f59e0b" : "#a855f7"))
  );
  const gx = entityExtras[ev.entity_id];
  const glbLine = gx ? `<div><b>3D entity (GLB):</b> ${{esc(gx.kind)}} · ${{esc(gx.object_class)}} · ${{esc(gx.epistemic)}}</div>` : "";
  box.innerHTML = `
    <div style="margin-bottom:4px;">
      <span class="badge" style="background:${{col}}22; color:${{col}}; border:1px solid ${{col}};">${{esc(cls)}}</span>
      ${{ev.conflict_group ? `<span class="badge" style="background:#ef444433; color:#fca5a5; margin-left:4px;">CONFLICT</span>` : ""}}
    </div>
    <div><b>Entity:</b> ${{esc(ev.entity_label)}}</div>${{glbLine}}
    <div><b>Action:</b> ${{esc(ev.action)}} ${{ev.target_object ? "(" + esc(ev.target_object) + ")" : ""}}</div>
    <div><b>Location:</b> ${{esc(ev.location)}}</div>
    <div><b>Time:</b> ${{esc(ev.time_label || ev.timestamp_sec + "s")}}</div>
    <div><b>Source:</b> ${{esc(ev.source_type)}} ${{ev.camera_id ? "(" + esc(ev.camera_id) + ")" : ""}}</div>
    <div style="margin-top:4px; color:#94a3b8; font-size:10.5px;"><b>Provenance / Uncertainty:</b> ${{esc(ev.uncertainty_reason || "None noted")}}</div>
  `;
}}

function updateTimeline(t) {{
  currentTime = Math.max(0, Math.min(maxTime, t));
  scrubber.value = currentTime;
  document.getElementById("time-readout").textContent = `${{currentTime.toFixed(1)}}s / ${{maxTime.toFixed(1)}}s`;

  // Drive ALL Blender-authored root, skeletal, backpack, and door animations strictly via AnimationMixer
  if (sceneMixer) {{
    sceneMixer.setTime(currentTime);
  }}

  // Update Active Event Inspector HUD from timeline
  let active = null;
  for (let i = 0; i < events.length; i++) {{
    const s = Number(events[i].timestamp_sec || 0);
    const e = Math.max(s + 0.5, Number(events[i].end_sec || s + 2.5));
    if (currentTime >= s && currentTime <= e) {{
      active = events[i];
      break;
    }}
  }}
  if (!active && events.length > 0) {{
    const past = events.filter(ev => Number(ev.timestamp_sec) <= currentTime);
    active = past.length > 0 ? past[past.length - 1] : events[0];
  }}
  if (active) {{
    activeEventGlobal = active;
    showInspector(active);
  }}

  if (camMode === "third" && primaryTargetNode) {{
    const wp = new THREE.Vector3();
    primaryTargetNode.getWorldPosition(wp);
    controls.target.lerp(new THREE.Vector3(wp.x, 1.0, wp.z), 0.25);
    camera.position.lerp(new THREE.Vector3(wp.x + 2.4, 2.3, wp.z + 2.8), 0.18);
  }}
}}

// Click picking for evidence markers
const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();
renderer.domElement.addEventListener("pointerdown", (e) => {{
  const rect = renderer.domElement.getBoundingClientRect();
  pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
  pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
  raycaster.setFromCamera(pointer, camera);
  const hits = raycaster.intersectObjects(markerObjects);
  if (hits.length > 0) {{
    const ev = hits[0].object.userData.event;
    isPlaying = false;
    document.getElementById("btn-play").textContent = "▶ Play";
    updateTimeline(Number(ev.timestamp_sec || 0));
    const tx = Number(ev.dest_x || ev.pos_x || 0);
    const tz = Number(ev.dest_z || ev.pos_z || 0);
    camTransition = {{
      targetLook: new THREE.Vector3(tx, 1.0, tz),
      targetPos: new THREE.Vector3(tx + 2.6, 2.2, tz + 2.8)
    }};
  }}
}});

function togglePlay() {{
  isPlaying = !isPlaying;
  document.getElementById("btn-play").textContent = isPlaying ? "⏸ Pause" : "▶ Play";
}}
function resetPlayback() {{
  isPlaying = false;
  document.getElementById("btn-play").textContent = "▶ Play";
  updateTimeline(0);
}}
function setSpeed(s, btn) {{
  playSpeed = s;
  document.querySelectorAll(".spd-btn").forEach(b => b.classList.remove("active"));
  if (btn) btn.classList.add("active");
}}
function scrubTo(val) {{
  isPlaying = false;
  document.getElementById("btn-play").textContent = "▶ Play";
  updateTimeline(Number(val));
}}
function setCamPreset(mode, btn) {{
  camMode = mode;
  document.querySelectorAll(".cam-btn").forEach(b => b.classList.remove("active"));
  if (btn) btn.classList.add("active");
  document.getElementById("cctv-overlay").style.display = (mode === "cctv") ? "block" : "none";

  if (mode === "overview") {{
    camTransition = {{ targetPos: new THREE.Vector3(10.5, 8.5, 11.5), targetLook: new THREE.Vector3(0, 0.7, 0) }};
  }} else if (mode === "top") {{
    camTransition = {{ targetPos: new THREE.Vector3(0, 18.5, 0.01), targetLook: new THREE.Vector3(0, 0, 0) }};
  }} else if (mode === "third") {{
    camTransition = null;
    if (primaryTargetNode) {{
      const p = primaryTargetNode.getWorldPosition(new THREE.Vector3());
      controls.target.set(p.x, 1.0, p.z);
      camera.position.set(p.x + 2.4, 2.3, p.z + 2.8);
      controls.update();
    }}
  }} else if (mode === "cctv" && sceneCams.length > 0) {{
    const c = sceneCams[0];
    camTransition = {{ targetPos: new THREE.Vector3(c.x, c.y, c.z), targetLook: new THREE.Vector3(c.look_x || 0, 0.6, c.look_z || 0) }};
  }} else if (mode === "closeup" && activeEventGlobal) {{
    const tx = Number(activeEventGlobal.dest_x || activeEventGlobal.pos_x || 0);
    const tz = Number(activeEventGlobal.dest_z || activeEventGlobal.pos_z || 0);
    camTransition = {{ targetPos: new THREE.Vector3(tx + 2.4, 2.0, tz + 2.6), targetLook: new THREE.Vector3(tx, 1.0, tz) }};
  }}
}}
function toggleLayer(name, btn) {{
  layers[name] = !layers[name];
  btn.classList.toggle("active", layers[name]);
  pathGroup.visible = layers.paths;
  markerGroup.visible = layers.markers;
}}

async function boot() {{
  const badge = document.getElementById("loading-badge");
  if (!SCENE_B64) {{
    badge.style.borderColor = "#ef4444";
    badge.style.color = "#fca5a5";
    badge.textContent = "❌ ERROR: Compiled Blender scene GLB not found. Click 'Generate 3D Reconstruction' to compile via Blender 5.3 (no primitive fallback active).";
    return;
  }}

  const loader = new THREE.GLTFLoader();
  loader.parse(b64ToArrayBuffer(SCENE_B64), "", (gltf) => {{
    gltf.scene.traverse((obj) => {{
      if (obj.isMesh) {{
        obj.castShadow = true;
        obj.receiveShadow = true;
      }}
      if (obj.userData && obj.userData.trace_type === "entity") {{
        entityExtras[obj.userData.trace_id] = obj.userData;
      }}
      if (!primaryTargetNode && (obj.name.startsWith("ENT_") || obj.name.startsWith("Human_") || obj.name.startsWith("Entity_") || (obj.userData && obj.userData.trace_type === "entity"))) {{
        primaryTargetNode = obj;
      }}
    }});
    scene.add(gltf.scene);

    // Single AnimationMixer playing ALL Blender-authored tracks from the compiled GLB
    sceneMixer = new THREE.AnimationMixer(gltf.scene);
    let maxAnimDur = maxTime;
    (gltf.animations || []).forEach((clip) => {{
      const act = sceneMixer.clipAction(clip);
      act.setLoop(THREE.LoopOnce, 1);
      act.clampWhenFinished = true;
      act.play();
      maxAnimDur = Math.max(maxAnimDur, clip.duration || 0);
    }});
    maxTime = Math.max(maxTime, maxAnimDur);
    scrubber.max = maxTime.toFixed(2);

    badge.style.display = "none";

    if (initialSelectedId) {{
      const found = events.find(e => e.event_id === initialSelectedId);
      updateTimeline(found ? Number(found.timestamp_sec || 0) : 0);
    }} else {{
      updateTimeline(0);
    }}
  }}, (err) => {{
    badge.style.borderColor = "#ef4444";
    badge.style.color = "#fca5a5";
    badge.textContent = "❌ ERROR: Failed to parse Blender GLB scene: " + err;
  }});
}}

let lastFrame = performance.now();
function animate(now) {{
  requestAnimationFrame(animate);
  const dt = Math.min(0.08, (now - lastFrame) / 1000.0);
  lastFrame = now;

  if (isPlaying) {{
    let nextT = currentTime + dt * playSpeed;
    if (nextT > maxTime) nextT = 0.0;
    updateTimeline(nextT);
  }}

  markerObjects.forEach((m, i) => {{
    m.rotation.y += dt * 1.4;
    m.position.y = 2.05 + Math.sin(now * 0.003 + i) * 0.06;
  }});

  if (camTransition) {{
    camera.position.lerp(camTransition.targetPos, 0.1);
    controls.target.lerp(camTransition.targetLook, 0.1);
    if (camera.position.distanceTo(camTransition.targetPos) < 0.08) {{
      camTransition = null;
    }}
  }}

  controls.update();
  renderer.render(scene, camera);
}}

boot().then(() => requestAnimationFrame(animate));

window.addEventListener("resize", () => {{
  camera.aspect = host.clientWidth / host.clientHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(host.clientWidth, host.clientHeight);
}});
</script>
</body>
</html>"""

    import streamlit as st

    if hasattr(st, "iframe"):
        st.iframe(html_code, height=height + 8)
    else:
        components.html(html_code, height=height + 8, scrolling=False)
