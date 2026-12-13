"""Build the presentation evidence folder (demo_presentation/) - idempotent, never modifies an original.

usage:  .venv\\Scripts\\python.exe tools\\presentation_cases\\build_assets.py

1. Acquire genuine sources once into demo_presentation/_sources (Mixkit clips and Wikimedia Commons photos are
   downloaded; CAVIAR and ESC-50 are copied from datasets/realworld). Their SHA-256 is pinned in
   _sources/SOURCES_LOCK.json on first acquisition and verified on every later run.
2. Copy originals into the case folders (byte-identical, verified).
3. Create controlled derivatives (documented alteration, tool and settings) - only if missing.
4. Synthesise the SYNTHETIC speech recordings and render the SYNTHETIC written statements - only if missing.
5. Write demo_presentation/manifest.json (every file, role, provenance class, SHA-256, derivation).

Nothing here touches a database.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
import wave
from datetime import datetime
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))
import scenario as SC  # noqa: E402

ROOT = REPO / "demo_presentation"
SRC = ROOT / "_sources"
UA = {"User-Agent": "TRACE-AI-presentation-asset-builder/1.0 (college demonstration)"}
TTS_PY = Path.home() / "Desktop" / "TRACE_AI_TUTORIAL_VIDEO" / "_work" / "tts_env" / "Scripts" / "python.exe"
NOW = datetime.now().astimezone().isoformat(timespec="seconds")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def log(msg: str) -> None:
    print(msg, flush=True)


# ------------------------------------------------------------------ acquisition
def _download(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    import time
    for attempt in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f)
            break
        except urllib.error.HTTPError as exc:
            if exc.code != 429 or attempt == 5:
                raise
            time.sleep(15 * (attempt + 1))
    tmp.replace(dst)


def _commons_info(title: str) -> dict:
    p = {"action": "query", "format": "json", "titles": title, "prop": "imageinfo", "iiprop": "url|extmetadata|size"}
    with urllib.request.urlopen(urllib.request.Request(
            "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(p), headers=UA), timeout=60) as r:
        d = json.load(r)
    pg = next(iter(d["query"]["pages"].values()))
    ii = pg["imageinfo"][0]
    em = ii.get("extmetadata", {})
    import re
    strip = lambda s: re.sub(r"<[^>]+>", "", s or "").strip()
    return {"url": ii["url"], "page": ii.get("descriptionurl", ""),
            "licence": em.get("LicenseShortName", {}).get("value", ""),
            "licence_url": em.get("LicenseUrl", {}).get("value", ""),
            "artist": strip(em.get("Artist", {}).get("value", ""))[:120]}


def acquire() -> dict:
    lock_p = SRC / "SOURCES_LOCK.json"
    lock = json.loads(lock_p.read_text(encoding="utf-8")) if lock_p.is_file() else {}
    scratch = Path(sys.argv[1]) if len(sys.argv) > 1 else None   # optional folder with already-downloaded clips

    def pin(key: str, path: Path, meta: dict) -> None:
        h = sha256(path)
        if key in lock and lock[key]["sha256"] != h:
            raise RuntimeError(f"source {key} changed on disk: {h} != pinned {lock[key]['sha256']}")
        lock.setdefault(key, {**meta, "file": str(path.relative_to(ROOT)).replace("\\", "/"), "sha256": h,
                              "bytes": path.stat().st_size, "acquired_at": NOW})

    for mid, (title, slug) in SC.MIXKIT.items():
        dst = SRC / "mixkit" / f"mixkit_{mid}.mp4"
        if not dst.is_file():
            cached = scratch / f"{mid}.mp4" if scratch else None
            if cached and cached.is_file():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(cached, dst)
            else:
                _download(f"https://assets.mixkit.co/videos/{mid}/{mid}-720.mp4", dst)
        pin(f"mixkit:{mid}", dst, {"kind": "GENUINE_STAGED_RECORDING", "title": title,
                                   "source": f"https://mixkit.co/free-stock-video/{slug}/",
                                   "download": f"https://assets.mixkit.co/videos/{mid}/{mid}-720.mp4",
                                   "licence": SC.MIXKIT_LICENCE,
                                   "note": "Genuine camera recording of a STAGED (acted) scene - stock footage, not a real crime."})
    for key, title in SC.COMMONS.items():
        dst = SRC / "commons" / f"commons_{key}.jpg"
        meta = lock.get(f"commons:{key}")
        if not dst.is_file():
            info = _commons_info(title)
            _download(info["url"], dst)
            meta = {"kind": "GENUINE_PHOTOGRAPH", "title": title, **info}
        pin(f"commons:{key}", dst, meta or {"kind": "GENUINE_PHOTOGRAPH", "title": title, **_commons_info(title)})
    for key, rel in SC.CAVIAR.items():
        dst = SRC / "caviar" / Path(rel).name
        if not dst.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO / rel, dst)
        pin(f"caviar:{key}", dst, {"kind": "GENUINE_CCTV_RESEARCH_RECORDING", "title": f"CAVIAR INRIA entrance lobby - {key}",
                                   "source": "http://groups.inf.ed.ac.uk/vision/CAVIAR/CAVIARDATA1/",
                                   "licence": SC.CAVIAR_LICENCE,
                                   "note": "Genuine ceiling-mounted wide-angle CCTV of acted scenarios (CAVIAR project)."})
    for key, rel in SC.ESC50.items():
        dst = SRC / "esc50" / Path(rel).name
        if not dst.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO / rel, dst)
        pin(f"esc50:{key}", dst, {"kind": "GENUINE_ENVIRONMENTAL_RECORDING", "title": f"ESC-50 '{key}' clip {Path(rel).name}",
                                  "source": "https://github.com/karolpiczak/ESC-50", "licence": SC.ESC50_LICENCE})
    lock_p.write_text(json.dumps(lock, indent=1), encoding="utf-8")
    return lock


# ------------------------------------------------------------------ helpers
def place(src: Path, dst: Path) -> Path:
    """Byte-identical copy (verified); an existing identical file is kept."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not (dst.is_file() and sha256(dst) == sha256(src)):
        shutil.copy2(src, dst)
    if sha256(dst) != sha256(src):
        raise RuntimeError(f"copy mismatch {dst}")
    return dst


def video_remove_segment(src: Path, dst: Path, t0: float, t1: float, crf: int = 18) -> dict:
    """Decode every frame, drop [t0, t1), re-encode H.264 (libx264, yuv420p) at the source frame rate."""
    import av

    if dst.is_file():
        return {}
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".part.mp4")
    inp = av.open(str(src))
    vs = inp.streams.video[0]
    rate = vs.average_rate or vs.guessed_rate or Fraction(25)
    out = av.open(str(tmp), "w")
    os_ = out.add_stream("libx264", rate=rate)
    os_.width, os_.height, os_.pix_fmt = vs.codec_context.width, vs.codec_context.height, "yuv420p"
    os_.options = {"crf": str(crf), "preset": "medium"}
    kept = dropped = 0
    n = 0
    for fr in inp.decode(vs):
        t = n / float(rate)
        n += 1
        if t0 <= t < t1:
            dropped += 1
            continue
        nf = fr.reformat(format="yuv420p")
        nf.pts = kept
        nf.time_base = Fraction(1, 1) / rate
        for pkt in os_.encode(nf):
            out.mux(pkt)
        kept += 1
    for pkt in os_.encode():
        out.mux(pkt)
    out.close()
    inp.close()
    tmp.replace(dst)
    return {"frames_in": n, "frames_dropped": dropped, "frames_out": kept, "fps": float(rate)}


def still(src: Path, t: float, dst: Path) -> None:
    import cv2

    if dst.is_file():
        return
    cap = cv2.VideoCapture(str(src))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * (cap.get(cv2.CAP_PROP_FPS) or 25))))
    ok, fr = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"no frame at {t}s in {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), fr)


def _jpeg_exif_dto_offset(data: bytes) -> int:
    """Absolute byte offset of the EXIF DateTimeOriginal (0x9003) ASCII value in a JPEG, or -1."""
    import struct

    i = 2
    while i < len(data) - 4 and data[i] == 0xFF:
        marker, seglen = data[i + 1], struct.unpack(">H", data[i + 2:i + 4])[0]
        if marker == 0xE1 and data[i + 4:i + 10] == b"Exif\x00\x00":
            t = i + 10
            e = "<" if data[t:t + 2] == b"II" else ">"
            u16 = lambda o: struct.unpack(e + "H", data[t + o:t + o + 2])[0]
            u32 = lambda o: struct.unpack(e + "I", data[t + o:t + o + 4])[0]

            def find(ifd: int, tag: int):
                for k in range(u16(ifd)):
                    ent = ifd + 2 + 12 * k
                    if u16(ent) == tag:
                        return ent
                return None
            ent = find(u32(4), 0x8769)
            if ent is None:
                return -1
            ent2 = find(u32(ent + 8), 0x9003)
            return -1 if ent2 is None else t + u32(ent2 + 8)
        i += 2 + seglen
    return -1


def exif_patch_dto(src: Path, dst: Path, new_value: str) -> dict:
    """Change ONLY the DateTimeOriginal bytes in place (same length); pixel data and every other byte unchanged."""
    data = bytearray(src.read_bytes())
    off = _jpeg_exif_dto_offset(bytes(data))
    if off < 0:
        raise RuntimeError(f"no DateTimeOriginal in {src}")
    old = bytes(data[off:off + 19]).decode("ascii")
    assert len(new_value) == 19
    if not dst.is_file():
        data[off:off + 19] = new_value.encode("ascii")
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(bytes(data))
    return {"byte_offset": off, "old_DateTimeOriginal": old, "new_DateTimeOriginal": new_value}


def image_region_clone(src: Path, dst: Path, quality: int = 90) -> dict:
    """Copy-move forgery: copy one region onto another place in the same image, re-save as JPEG, keep the EXIF."""
    from PIL import Image

    im = Image.open(src)
    exif = im.info.get("exif", b"")
    w, h = im.size
    box_w, box_h = int(w * 0.26), int(h * 0.16)
    sx, sy = int(w * 0.33), int(h * 0.57)           # source patch: the pendant bar
    tx, ty = int(w * 0.62), int(h * 0.78)           # target: plain background below the chain (copy-move)
    if not dst.is_file():
        rgb = im.convert("RGB")
        patch = rgb.crop((sx, sy, sx + box_w, sy + box_h))
        rgb.paste(patch, (tx, ty))
        dst.parent.mkdir(parents=True, exist_ok=True)
        rgb.save(dst, "JPEG", quality=quality, exif=exif)
    return {"source_box": [sx, sy, sx + box_w, sy + box_h], "target_box": [tx, ty, tx + box_w, ty + box_h],
            "jpeg_quality": quality, "exif_preserved": bool(exif)}


def _read_wav(p: Path):
    with wave.open(str(p)) as w:
        sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).reshape(-1, ch)
    return x, sr


def _write_wav(p: Path, x: np.ndarray, sr: int) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(p), "wb") as w:
        w.setnchannels(x.shape[1] if x.ndim == 2 else 1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(np.ascontiguousarray(x.astype(np.int16)).tobytes())


def mp3_to_wav(mp3: Path, wav: Path, sr: int = 44100) -> None:
    import av

    inp = av.open(str(mp3))
    res = av.AudioResampler(format="s16", layout="mono", rate=sr)
    chunks = []
    for fr in inp.decode(audio=0):
        for r in res.resample(fr):
            chunks.append(r.to_ndarray().reshape(-1))
    for r in res.resample(None):
        chunks.append(r.to_ndarray().reshape(-1))
    inp.close()
    x = np.concatenate(chunks)
    pad = np.zeros(int(0.6 * sr), dtype=np.int16)        # 0.6 s lead-in / tail of digital silence
    _write_wav(wav, np.concatenate([pad, x, pad]).reshape(-1, 1), sr)


def synth(key: str, out_dir: Path) -> tuple[Path, list]:
    spec = SC.TTS[key]
    mp3, words, wav = out_dir / f"{key}.mp3", out_dir / f"{key}.words.json", out_dir / f"{key}.wav"
    if not wav.is_file():
        out_dir.mkdir(parents=True, exist_ok=True)
        tf = out_dir / f"{key}.txt"
        tf.write_text(spec["text"], encoding="utf-8")
        subprocess.run([str(TTS_PY), str(HERE / "tts_synth.py"), spec["voice"], str(tf), str(mp3), str(words)], check=True)
        mp3_to_wav(mp3, wav)
    return wav, json.loads(words.read_text(encoding="utf-8"))


def _span(words: list, phrase: str, lead: float = 0.6) -> tuple[float, float]:
    toks = [w["word"].strip(".,").lower() for w in words]
    target = [t.strip(".,").lower() for t in phrase.split()]
    for i in range(len(toks) - len(target) + 1):
        if toks[i:i + len(target)] == target:
            return words[i]["start"] + lead, words[i + len(target) - 1]["end"] + lead
    raise ValueError(f"phrase not found: {phrase}")


def audio_remove(src: Path, dst: Path, t0: float, t1: float) -> dict:
    x, sr = _read_wav(src)
    a, b = int(t0 * sr), int(t1 * sr)
    if not dst.is_file():
        _write_wav(dst, np.concatenate([x[:a], x[b:]]), sr)
    return {"removed_from_s": round(t0, 3), "removed_to_s": round(t1, 3), "samples_removed": b - a, "sample_rate": sr,
            "join": "hard cut, no crossfade"}


def audio_duplicate(src: Path, dst: Path, s0: float, s1: float, insert_at: float) -> dict:
    x, sr = _read_wav(src)
    a, b, c = int(s0 * sr), int(s1 * sr), int(insert_at * sr)
    if not dst.is_file():
        _write_wav(dst, np.concatenate([x[:c], x[a:b], x[c:]]), sr)
    return {"copied_from_s": [round(s0, 3), round(s1, 3)], "inserted_at_s": round(insert_at, 3),
            "samples_inserted": b - a, "sample_rate": sr, "join": "hard cut, sample-identical copy"}


def render_document(title: str, paras: list, dst: Path) -> None:
    """Render a SYNTHETIC written statement as a page image (PNG) for Document Forensics."""
    if dst.is_file():
        return
    import textwrap
    from PIL import Image, ImageDraw, ImageFont

    W, H = 1240, 1754
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    fdir = Path("C:/Windows/Fonts")
    f_b = ImageFont.truetype(str(fdir / "arialbd.ttf"), 34)
    f_t = ImageFont.truetype(str(fdir / "arial.ttf"), 28)
    f_s = ImageFont.truetype(str(fdir / "arial.ttf"), 22)
    d.rectangle([0, 0, W, 70], fill=(235, 235, 235))
    d.text((60, 20), "FICTIONAL DEMONSTRATION DOCUMENT - SYNTHETIC - NOT REAL EVIDENCE", font=f_s, fill=(160, 0, 0))
    y = 120
    d.text((80, y), title, font=f_b, fill="black")
    y += 80
    for p in paras:
        for line in (textwrap.wrap(p, 78) or [""]):
            d.text((80, y), line, font=f_t, fill="black")
            y += 42
        y += 18
    dst.parent.mkdir(parents=True, exist_ok=True)
    im.save(dst)


# ------------------------------------------------------------------ build
def build() -> None:
    lock = acquire()
    S = lambda key: ROOT / lock[key]["file"]
    entries = []

    def add(path: Path, **kw) -> Path:
        entries.append({"file": str(path.relative_to(ROOT)).replace("\\", "/"), "sha256": sha256(path),
                        "bytes": path.stat().st_size, **kw})
        return path

    # ---------------- FIND: Missing Keys / Missing Wallet ----------------
    mk = ROOT / SC.FIND_CASES["MK"]["folder"]
    add(place(S("mixkit:12877"), mk / "MK_footage_key_handover_mixkit12877.mp4"), case="Missing Keys", role="FIND_FOOTAGE",
        modality="CCTV", provenance="GENUINE_STAGED_RECORDING", source_key="mixkit:12877",
        description="House keys handed from one person to another, then a handshake (close-up, handheld stock footage; "
                    "not a fixed CCTV view).")
    add(place(S("commons:keys"), mk / "MK_reference_photo_keys.jpg"), case="Missing Keys", role="FIND_REFERENCE_PHOTO",
        modality="Photo", provenance="GENUINE_PHOTOGRAPH", source_key="commons:keys",
        description="Reference photograph of a bunch of keys (stand-in for the owner's photo of the missing keys).")
    mw = ROOT / SC.FIND_CASES["MW"]["folder"]
    add(place(S("mixkit:22026"), mw / "MW_footage_wallet_on_train_mixkit22026.mp4"), case="Missing Wallet",
        role="FIND_FOOTAGE", modality="CCTV", provenance="GENUINE_STAGED_RECORDING", source_key="mixkit:22026",
        description="A man on a train takes out a brown wallet, checks it and puts it away (stock footage, not CCTV).")
    add(place(S("commons:wallet"), mw / "MW_reference_photo_wallet.jpg"), case="Missing Wallet",
        role="FIND_REFERENCE_PHOTO", modality="Photo", provenance="GENUINE_PHOTOGRAPH", source_key="commons:wallet",
        description="Reference photograph of a leather bi-fold wallet (stand-in for the owner's photo).")

    # ---------------- INVESTIGATE: Jewellery Shop Theft ----------------
    j = ROOT / SC.CASES["JST"]["folder"]
    jc = add(place(S("caviar:LeftBag_PickedUp"), j / "01_CCTV" / "JST_CAM01_lobby_counter_ORIGINAL.mpg"),
             case="Jewellery Shop Theft", role="CCTV_ORIGINAL", modality="CCTV", key="JST_CAM01_lobby",
             provenance="GENUINE_CCTV_RESEARCH_RECORDING", source_key="caviar:LeftBag_PickedUp",
             description="Ceiling camera over the lobby: a person sets a black bag down at the leaflet counter "
                         "(about 18-20 s); a person picks it up (about 39-41 s) and walks out (42-45 s).")
    add(place(S("caviar:Browse1"), j / "01_CCTV" / "JST_CAM01_lobby_earlier_recording_ORIGINAL.mpg"),
        case="Jewellery Shop Theft", role="CCTV_ADDITIONAL", modality="CCTV", key="JST_CAM01_earlier",
        provenance="GENUINE_CCTV_RESEARCH_RECORDING", source_key="caviar:Browse1",
        description="Same lobby camera, a different recording session: people walk through and browse leaflets. "
                    "Its timing relative to the theft is assigned by the fictional scenario.")
    info = video_remove_segment(jc, j / "02_ALTERED" / "JST_CAM01_lobby_counter_ALTERED_segment_removed.mp4", 38.5, 42.5)
    add(j / "02_ALTERED" / "JST_CAM01_lobby_counter_ALTERED_segment_removed.mp4", case="Jewellery Shop Theft",
        role="CCTV_ALTERED", modality="CCTV", key="JST_CAM01_altered", provenance="CONTROLLED_DERIVATIVE",
        derived_from="01_CCTV/JST_CAM01_lobby_counter_ORIGINAL.mpg", derived_from_sha256=sha256(jc),
        alteration="Segment removal: every frame from 38.5 s to 42.5 s (100 frames at 25 fps) removed - the moment "
                   "the bag is picked up - then the remainder re-encoded to H.264 MP4.",
        tool="PyAV 18.1 (libx264, CRF 18, preset medium, yuv420p, source frame rate) via build_assets.video_remove_segment",
        tool_details=info, purpose="Show that a shortened 'copy' hides the pickup and that the forensic examination "
                                   "and original-recording comparison (Option C Mode 3) report the discontinuity.",
        expected_differences="4.0 s shorter; the bag is visible at the counter and then absent with no pickup shown; "
                             "the person jumps position at the cut; container/codec differ (MPEG-1 PS -> H.264 MP4).")
    still(jc, 19.5, j / "03_PHOTOS" / "JST_PHOTO01_still_bag_at_counter_t19s.png")
    add(j / "03_PHOTOS" / "JST_PHOTO01_still_bag_at_counter_t19s.png", case="Jewellery Shop Theft", role="SCENE_STILL",
        modality="Photo", provenance="DERIVED_STILL", derived_from="01_CCTV/JST_CAM01_lobby_counter_ORIGINAL.mpg",
        derived_from_sha256=sha256(jc), description="Still frame at 19.5 s of the original lobby recording (bag at counter).")
    still(jc, 40.0, j / "03_PHOTOS" / "JST_PHOTO02_still_bag_pickup_t40s.png")
    add(j / "03_PHOTOS" / "JST_PHOTO02_still_bag_pickup_t40s.png", case="Jewellery Shop Theft", role="SCENE_STILL",
        modality="Photo", provenance="DERIVED_STILL", derived_from="01_CCTV/JST_CAM01_lobby_counter_ORIGINAL.mpg",
        derived_from_sha256=sha256(jc), description="Still frame at 40.0 s of the original lobby recording (pickup).")
    nk = add(place(S("commons:necklace"), j / "03_PHOTOS" / "JST_PHOTO03_catalogue_silver_necklace_ORIGINAL.jpg"),
             case="Jewellery Shop Theft", role="OBJECT_PHOTO", modality="Photo", provenance="GENUINE_PHOTOGRAPH",
             source_key="commons:necklace",
             description="Catalogue-style photograph of a silver necklace (stand-in for the shop's photo of the stolen "
                         "stock; camera EXIF intact).")
    rinfo = image_region_clone(nk, j / "03_PHOTOS" / "JST_PHOTO03_catalogue_silver_necklace_ALTERED_region_edit.jpg")
    add(j / "03_PHOTOS" / "JST_PHOTO03_catalogue_silver_necklace_ALTERED_region_edit.jpg", case="Jewellery Shop Theft",
        role="OBJECT_PHOTO_ALTERED", modality="Photo", provenance="CONTROLLED_DERIVATIVE",
        derived_from="03_PHOTOS/JST_PHOTO03_catalogue_silver_necklace_ORIGINAL.jpg", derived_from_sha256=sha256(nk),
        alteration="Copy-move region edit: the pendant bar region copied and pasted onto the plain background below "
                   "the chain (a second pendant appears), then saved as JPEG quality 90 with the original EXIF re-attached.",
        tool="Pillow 13 via build_assets.image_region_clone", tool_details=rinfo,
        purpose="Exercise Error Level Analysis / noise screening on a locally edited, re-compressed photograph.",
        expected_differences="A second, duplicated pendant region with a hard rectangular boundary; whole image "
                             "re-compressed; EXIF camera fields unchanged (so EXIF alone does not reveal the edit).")
    jw, jwords = synth("JST_owner_call", ROOT / "_work" / "tts")
    ja = add(place(jw, j / "04_AUDIO" / "JST_AUD01_owner_phone_report_SYNTHETIC_ORIGINAL.wav"),
             case="Jewellery Shop Theft", role="AUDIO_ORIGINAL", modality="Audio", provenance="SYNTHETIC",
             description="SYNTHETIC speech (Microsoft Edge neural TTS voice en-IN-NeerjaNeural via edge-tts 7.4.2): the "
                         "fictional shop manager's phone report. 44.1 kHz mono 16-bit WAV.",
             transcript=SC.TTS["JST_owner_call"]["text"])
    s0, s1 = _span(jwords, "When he turned back, the bag was gone.")
    ainfo = audio_duplicate(ja, j / "04_AUDIO" / "JST_AUD01_owner_phone_report_SYNTHETIC_ALTERED_duplicated_phrase.wav",
                            s0 - 0.05, s1 + 0.12, _span(jwords, "Please send someone to collect the recording.")[0] - 0.08)
    add(j / "04_AUDIO" / "JST_AUD01_owner_phone_report_SYNTHETIC_ALTERED_duplicated_phrase.wav",
        case="Jewellery Shop Theft", role="AUDIO_ALTERED", modality="Audio", provenance="CONTROLLED_DERIVATIVE",
        derived_from="04_AUDIO/JST_AUD01_owner_phone_report_SYNTHETIC_ORIGINAL.wav", derived_from_sha256=sha256(ja),
        alteration="Duplication splice: the sentence 'When he turned back, the bag was gone.' copied sample-for-sample "
                   "and inserted again just before 'Please send someone...', hard cuts at both joins.",
        tool="NumPy sample copy via build_assets.audio_duplicate (word timings from edge-tts WordBoundary events)",
        tool_details=ainfo, purpose="Exercise duplicate-segment and discontinuity checks of the audio examination.",
        expected_differences="Longer by the copied sentence; one sentence heard twice; sample-identical repeated "
                             "segment; abrupt joins.")
    add(place(S("esc50:footsteps"), j / "04_AUDIO" / "JST_AUD02_lobby_footsteps_ESC50.wav"), case="Jewellery Shop Theft",
        role="AUDIO_ENVIRONMENTAL", modality="Audio", provenance="GENUINE_ENVIRONMENTAL_RECORDING",
        source_key="esc50:footsteps", description="Genuine 5 s recording of footsteps (ESC-50 class 'footsteps'), used "
                                                  "as a stand-in for a lobby microphone recording.")
    for k in ("JST_DOC01_incident_narrative", "JST_DOC02_witness_statement"):
        title, paras = SC.WRITTEN[k]
        (j / "05_WRITTEN").mkdir(parents=True, exist_ok=True)
        (j / "05_WRITTEN" / f"{k}_SYNTHETIC.txt").write_text(title + "\n\n" + "\n".join(paras) + "\n", encoding="utf-8")
        render_document(title, paras, j / "05_WRITTEN" / f"{k}_SYNTHETIC.png")
        add(j / "05_WRITTEN" / f"{k}_SYNTHETIC.txt", case="Jewellery Shop Theft", role="WRITTEN_TEXT", modality="Text",
            provenance="SYNTHETIC", description=title)
        add(j / "05_WRITTEN" / f"{k}_SYNTHETIC.png", case="Jewellery Shop Theft", role="WRITTEN_DOCUMENT_IMAGE",
            modality="Photo", provenance="SYNTHETIC", description=title + " (rendered page image for Document Forensics)",
            transcript="\n".join(paras))

    # ---------------- INVESTIGATE: Residential Burglary ----------------
    r = ROOT / SC.CASES["RB"]["folder"]
    rc = add(place(S("mixkit:31372"), r / "01_CCTV" / "RB_CAM12_living_room_ORIGINAL.mp4"), case="Residential Burglary",
             role="CCTV_ORIGINAL", modality="CCTV", key="RB_CAM12_living", provenance="GENUINE_STAGED_RECORDING",
             source_key="mixkit:31372",
             description="Fixed security camera 'CAM 12' (burned-in clock 02:32:30-02:32:51): two people with face "
                         "coverings enter the living room, fill a black backpack from the table and take a flat object.")
    add(place(S("mixkit:31380"), r / "01_CCTV" / "RB_CAM_gate_lock_ORIGINAL.mp4"), case="Residential Burglary",
        role="CCTV_ADDITIONAL", modality="CCTV", key="RB_CAM_gate", provenance="GENUINE_STAGED_RECORDING",
        source_key="mixkit:31380", description="Close-up at night: a person with a covered face works on a gate lock "
                                               "(same stock production series; handheld, not a fixed CCTV view).")
    add(place(S("mixkit:31377"), r / "01_CCTV" / "RB_CAM_stairway_ORIGINAL.mp4"), case="Residential Burglary",
        role="CCTV_ADDITIONAL", modality="CCTV", key="RB_CAM_stairway", provenance="GENUINE_STAGED_RECORDING",
        source_key="mixkit:31377", description="Fixed view of a spiral stairway: a person with a covered face carrying "
                                               "a backpack moves down the stairs (same stock production series).")
    info = video_remove_segment(rc, r / "02_ALTERED" / "RB_CAM12_living_room_ALTERED_segment_removed.mp4", 8.0, 12.0)
    add(r / "02_ALTERED" / "RB_CAM12_living_room_ALTERED_segment_removed.mp4", case="Residential Burglary",
        role="CCTV_ALTERED", modality="CCTV", key="RB_CAM12_altered", provenance="CONTROLLED_DERIVATIVE",
        derived_from="01_CCTV/RB_CAM12_living_room_ORIGINAL.mp4", derived_from_sha256=sha256(rc),
        alteration="Segment removal: every frame from 8.0 s to 12.0 s (96 frames at 24 fps) removed, then the "
                   "remainder re-encoded to H.264 MP4.",
        tool="PyAV 18.1 (libx264, CRF 18, preset medium, yuv420p, source frame rate) via build_assets.video_remove_segment",
        tool_details=info, purpose="Show a shortened copy whose burned-in clock visibly jumps, and the forensic "
                                   "examination / original comparison of the gap.",
        expected_differences="4.0 s shorter; burned-in clock jumps from about 02:32:38 to 02:32:42; people jump "
                             "position at the cut; re-encoded (different bitrate/GOP).")
    dl = add(place(S("commons:door_lock"), r / "03_PHOTOS" / "RB_PHOTO01_forced_door_lock_ORIGINAL.jpg"),
             case="Residential Burglary", role="SCENE_PHOTO", modality="Photo", provenance="GENUINE_PHOTOGRAPH",
             source_key="commons:door_lock", description="Photograph of a door lock forced with split wood (camera EXIF "
                                                          "intact; stand-in for the scene photograph of the front door).")
    einfo = exif_patch_dto(dl, r / "03_PHOTOS" / "RB_PHOTO01_forced_door_lock_ALTERED_exif_date.jpg", "2026:12:05 03:05:00")
    add(r / "03_PHOTOS" / "RB_PHOTO01_forced_door_lock_ALTERED_exif_date.jpg", case="Residential Burglary",
        role="SCENE_PHOTO_ALTERED", modality="Photo", provenance="CONTROLLED_DERIVATIVE",
        derived_from="03_PHOTOS/RB_PHOTO01_forced_door_lock_ORIGINAL.jpg", derived_from_sha256=sha256(dl),
        alteration=f"Metadata modification: EXIF DateTimeOriginal overwritten in place from "
                   f"'{einfo['old_DateTimeOriginal']}' to '{einfo['new_DateTimeOriginal']}' (19 ASCII bytes at offset "
                   f"{einfo['byte_offset']}); image data and all other bytes unchanged.",
        tool="byte-level EXIF patch via build_assets.exif_patch_dto", tool_details=einfo,
        purpose="Exercise EXIF extraction: a capture date made to fit the incident night while the other EXIF dates "
                "and the camera model still point to the original capture.",
        expected_differences="Same pixels and dimensions; different SHA-256; DateTimeOriginal disagrees with DateTime "
                             "and DateTimeDigitized; camera model (iPhone 5) predates the claimed 2026 date by years.")
    still(rc, 1.0, r / "03_PHOTOS" / "RB_PHOTO02_still_living_room_t01s.png")
    add(r / "03_PHOTOS" / "RB_PHOTO02_still_living_room_t01s.png", case="Residential Burglary", role="SCENE_STILL",
        modality="Photo", provenance="DERIVED_STILL", derived_from="01_CCTV/RB_CAM12_living_room_ORIGINAL.mp4",
        derived_from_sha256=sha256(rc), description="Still frame at 1.0 s of CAM 12 (two people entering; phone on table).")
    still(rc, 20.0, r / "03_PHOTOS" / "RB_PHOTO03_still_laptop_taken_t20s.png")
    add(r / "03_PHOTOS" / "RB_PHOTO03_still_laptop_taken_t20s.png", case="Residential Burglary", role="SCENE_STILL",
        modality="Photo", provenance="DERIVED_STILL", derived_from="01_CCTV/RB_CAM12_living_room_ORIGINAL.mp4",
        derived_from_sha256=sha256(rc), description="Still frame at 20.0 s of CAM 12 (flat object lifted from the table).")
    add(place(S("commons:laptop"), r / "03_PHOTOS" / "RB_PHOTO04_reference_laptop_and_phone.jpg"),
        case="Residential Burglary", role="OBJECT_PHOTO", modality="Photo", provenance="GENUINE_PHOTOGRAPH",
        source_key="commons:laptop", description="Photograph of a laptop, mouse and phone on a desk (stand-in for the "
                                                 "occupants' photo of the stolen items).")
    rw, rwords = synth("RB_neighbour_note", ROOT / "_work" / "tts")
    ra = add(place(rw, r / "04_AUDIO" / "RB_AUD01_neighbour_voice_message_SYNTHETIC_ORIGINAL.wav"),
             case="Residential Burglary", role="AUDIO_ORIGINAL", modality="Audio", provenance="SYNTHETIC",
             description="SYNTHETIC speech (edge-tts voice en-IN-PrabhatNeural): the fictional neighbour's voice "
                         "message. 44.1 kHz mono 16-bit WAV.", transcript=SC.TTS["RB_neighbour_note"]["text"])
    t0, t1 = _span(rwords, "two people in dark clothes and face coverings")
    binfo = audio_remove(ra, r / "04_AUDIO" / "RB_AUD01_neighbour_voice_message_SYNTHETIC_ALTERED_words_removed.wav",
                         t0 - 0.04, t1 + 0.06)
    add(r / "04_AUDIO" / "RB_AUD01_neighbour_voice_message_SYNTHETIC_ALTERED_words_removed.wav",
        case="Residential Burglary", role="AUDIO_ALTERED", modality="Audio", provenance="CONTROLLED_DERIVATIVE",
        derived_from="04_AUDIO/RB_AUD01_neighbour_voice_message_SYNTHETIC_ORIGINAL.wav", derived_from_sha256=sha256(ra),
        alteration="Segment removal: the words 'two people in dark clothes and face coverings' cut out, hard join.",
        tool="NumPy slice via build_assets.audio_remove (word timings from edge-tts WordBoundary events)",
        tool_details=binfo, purpose="Exercise discontinuity / splice indicators and show how removing a phrase "
                                    "changes the meaning of a statement (transcript comparison).",
        expected_differences="About 2.5 s shorter; the transcript no longer says how many people were seen; abrupt "
                             "join inside a sentence.")
    add(place(S("esc50:dog"), r / "04_AUDIO" / "RB_AUD02_dog_barking_ESC50.wav"), case="Residential Burglary",
        role="AUDIO_ENVIRONMENTAL", modality="Audio", provenance="GENUINE_ENVIRONMENTAL_RECORDING",
        source_key="esc50:dog", description="Genuine 5 s recording of a dog barking (ESC-50 class 'dog'), stand-in for "
                                            "the neighbour's phone recording of the barking dog.")
    for k in ("RB_DOC01_incident_narrative", "RB_DOC02_witness_statement"):
        title, paras = SC.WRITTEN[k]
        (r / "05_WRITTEN").mkdir(parents=True, exist_ok=True)
        (r / "05_WRITTEN" / f"{k}_SYNTHETIC.txt").write_text(title + "\n\n" + "\n".join(paras) + "\n", encoding="utf-8")
        render_document(title, paras, r / "05_WRITTEN" / f"{k}_SYNTHETIC.png")
        add(r / "05_WRITTEN" / f"{k}_SYNTHETIC.txt", case="Residential Burglary", role="WRITTEN_TEXT", modality="Text",
            provenance="SYNTHETIC", description=title)
        add(r / "05_WRITTEN" / f"{k}_SYNTHETIC.png", case="Residential Burglary", role="WRITTEN_DOCUMENT_IMAGE",
            modality="Photo", provenance="SYNTHETIC", description=title + " (rendered page image for Document Forensics)",
            transcript="\n".join(paras))

    man = {"generated_at": NOW, "generator": "tools/presentation_cases/build_assets.py",
           "notice": "Fictional demonstration cases. Genuine recordings are stock or research footage of STAGED scenes "
                     "or unrelated real sounds/photos used as stand-ins; SYNTHETIC items were generated for these "
                     "cases. No person is identified and no guilt is asserted.",
           "cases": {**{k: v for k, v in SC.CASES.items()}, **{k: v for k, v in SC.FIND_CASES.items()}},
           "recorded_start": SC.RECORDED_START, "sources": lock, "files": entries}
    (ROOT / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    log(f"built {len(entries)} files under {ROOT}")


if __name__ == "__main__":
    build()
