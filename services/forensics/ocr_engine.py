"""Optional offline OCR adapter (OCR preparation; nothing is installed by this module).

RapidOCR (onnxruntime, Apache-2.0) is the selected engine (TRACE_AI_MODEL_EVALUATION.md section 8.4). Its
installation is waiting for the owner's approval. Until it is installed, `available()` is False and callers keep
their current behaviour (investigator transcription or a layout summary), saying that no OCR ran.

When it is installed, `recognise(path)` returns the text with, for every recognised line, its box (pixel
coordinates of the original image), confidence as reported by the model, and the method and version, so each
string stays traceable to document, region and method. OCR success says nothing about a document's authenticity.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

ENGINE = "RapidOCR (onnxruntime)"
NOTE = ("OCR output is machine-read text: errors are possible, the confidence is the model's own score (not "
        "calibrated), and recognising text says nothing about whether the document is authentic.")


def available() -> bool:
    import importlib.util

    return importlib.util.find_spec("rapidocr_onnxruntime") is not None


def status() -> Dict[str, str]:
    if available():
        return {"available": "yes", "engine": ENGINE, "version": _version()}
    return {"available": "no", "engine": ENGINE,
            "reason": "Not installed: installation is waiting for the owner's approval (4 packages: pyclipper, "
                      "rapidocr-onnxruntime, shapely, six)."}


def _version() -> str:
    try:
        from importlib.metadata import version

        return version("rapidocr_onnxruntime")
    except Exception:
        return "unknown"


@lru_cache(maxsize=1)
def _engine():
    from rapidocr_onnxruntime import RapidOCR   # imported only when installed

    return RapidOCR()


def recognise(path: str) -> Dict[str, Any]:
    """OCR one image (read-only). Raises RuntimeError when the engine is not installed."""
    if not available():
        raise RuntimeError(status()["reason"])
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(path)
    result, _ = _engine()(str(p))
    lines: List[Dict[str, Any]] = []
    for box, text, score in result or []:
        lines.append({"text": str(text), "box": [[round(float(x), 1), round(float(y), 1)] for x, y in box],
                      "model_confidence": round(float(score), 4)})
    lines.sort(key=lambda ln: (min(pt[1] for pt in ln["box"]), min(pt[0] for pt in ln["box"])))
    return {"text": "\n".join(ln["text"] for ln in lines), "lines": lines, "method": ENGINE, "version": _version(),
            "note": NOTE}
