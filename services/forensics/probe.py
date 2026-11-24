"""Container and packet probe (Tests 2 and 5 inputs).

A single demux pass, with no decoding, collects:
* container/stream metadata as reported by the file;
* every video and audio packet's PTS, DTS, duration, size and keyframe flag.

Important for timestamp analysis: packets arrive in *decode* order. With B-frames
(almost every H.264 phone/CCTV file) presentation timestamps are not monotonic in
that order, which is normal. Presentation continuity must be judged on PTS
*sorted*, and decode continuity on DTS in packet order.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import av
import numpy as np


@dataclass
class StreamPackets:
    kind: str                      # video | audio
    codec: str
    time_base: float
    pts: np.ndarray                # seconds, packet (decode) order; NaN when missing
    dts: np.ndarray                # seconds, packet order; NaN when missing
    size: np.ndarray               # bytes
    keyframe: np.ndarray           # bool
    start_time: Optional[float]
    declared_duration: Optional[float]
    info: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ProbeResult:
    ok: bool
    error: str
    file: Dict[str, Any]
    container: Dict[str, Any]
    video: Optional[StreamPackets]
    audio: Optional[StreamPackets]


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts).isoformat(sep=" ", timespec="seconds")


def probe(path: str | Path, max_packets: int = 2_000_000) -> ProbeResult:
    p = Path(path)
    stat = p.stat()
    file_info = {
        "file_name": p.name, "size_bytes": stat.st_size, "extension": p.suffix.lower(),
        # Filesystem times describe this copy of the file, not when the video was recorded.
        "fs_modified": _iso(stat.st_mtime), "fs_created_or_changed": _iso(stat.st_ctime),
    }
    try:
        container = av.open(str(p))
    except Exception as exc:  # unsupported or corrupt container
        return ProbeResult(False, f"Container could not be opened: {exc}", file_info, {}, None, None)

    try:
        meta = {k: str(v) for k, v in (container.metadata or {}).items()}
        cinfo = {
            "format": container.format.name, "format_long": container.format.long_name,
            "container_duration_s": (container.duration / 1_000_000) if container.duration else None,
            "bit_rate": container.bit_rate, "metadata": meta,
            "streams": [{"index": s.index, "type": s.type,
                         "codec": s.codec_context.name if s.codec_context else None,
                         "metadata": {k: str(v) for k, v in (s.metadata or {}).items()}} for s in container.streams],
        }
        vstream = container.streams.video[0] if container.streams.video else None
        astream = container.streams.audio[0] if container.streams.audio else None
        if vstream is None:
            return ProbeResult(False, "No video stream in file.", file_info, cinfo, None, None)

        buckets: Dict[int, Dict[str, list]] = {}
        wanted = [s for s in (vstream, astream) if s is not None]
        for s in wanted:
            buckets[s.index] = {"pts": [], "dts": [], "size": [], "key": []}
        n = 0
        for pkt in container.demux(wanted):
            if pkt.size == 0 and pkt.pts is None:
                continue  # flush packet
            b = buckets[pkt.stream.index]
            tb = float(pkt.time_base) if pkt.time_base else float(pkt.stream.time_base)
            b["pts"].append(pkt.pts * tb if pkt.pts is not None else np.nan)
            b["dts"].append(pkt.dts * tb if pkt.dts is not None else np.nan)
            b["size"].append(pkt.size)
            b["key"].append(bool(pkt.is_keyframe))
            n += 1
            if n >= max_packets:
                break

        def build(s, kind) -> Optional[StreamPackets]:
            if s is None:
                return None
            b = buckets[s.index]
            tb = float(s.time_base) if s.time_base else 0.0
            cc = s.codec_context
            info: Dict[str, Any] = {"codec_long": getattr(cc.codec, "long_name", "") if cc else ""}
            if kind == "video":
                info.update(width=s.width, height=s.height, pix_fmt=getattr(cc, "pix_fmt", None),
                            average_rate=float(s.average_rate) if s.average_rate else None,
                            guessed_rate=float(s.guessed_rate) if s.guessed_rate else None,
                            declared_frames=s.frames or None, profile=getattr(cc, "profile", None),
                            bit_rate=cc.bit_rate if cc else None)
            else:
                info.update(sample_rate=getattr(cc, "sample_rate", None), channels=getattr(cc, "channels", None),
                            layout=str(getattr(cc, "layout", "") and cc.layout.name), bit_rate=cc.bit_rate if cc else None)
            return StreamPackets(
                kind=kind, codec=cc.name if cc else "unknown", time_base=tb,
                pts=np.asarray(b["pts"], dtype=float), dts=np.asarray(b["dts"], dtype=float),
                size=np.asarray(b["size"], dtype=float), keyframe=np.asarray(b["key"], dtype=bool),
                start_time=(s.start_time * tb) if s.start_time is not None else None,
                declared_duration=(s.duration * tb) if s.duration else None, info=info,
            )

        return ProbeResult(True, "", file_info, cinfo, build(vstream, "video"), build(astream, "audio"))
    except Exception as exc:
        return ProbeResult(False, f"Packet read failed: {exc}", file_info, {}, None, None)
    finally:
        container.close()


def presentation_intervals(sp: StreamPackets) -> np.ndarray:
    """Sorted presentation timestamps (NaN removed)."""
    pts = sp.pts[~np.isnan(sp.pts)]
    return np.sort(pts)
