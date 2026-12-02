"""find_v2 EVALUATION-ONLY backends: CLIP ViT-B/32 (OpenAI weights) and SigLIP ViT-B/16 (WebLI weights).

Runs ONLY in the separate CLIP evaluation venv, offline, with weights already cached:
  set HF_HOME=%USERPROFILE%/trace-ai-tools/clip-eval-models  and  HF_HUB_OFFLINE=1, then from the repo root
  %USERPROFILE%/trace-ai-tools/clip-eval-venv/Scripts/python.exe -m evaluation.find_benchmark.v2.backend_clip

Nothing here is integrated into FIND; this process never imports a TRACE-AI project module (checked at start
and end) and never downloads anything (refuses to start unless HF_HUB_OFFLINE=1).

T1 (text -> image, coco128 + degraded copies): prompt "a photo of a {query text}" for every query (class names,
FIND phrasings verbatim, negative controls); every gallery image is ranked by cosine similarity (zero-shot;
CLIP/SigLIP do not localise, so they have no T2). T3 (Market-1501): image embeddings, cosine similarity.

SigLIP text needs its Hugging Face tokenizer (``transformers`` + tokenizer files); if it cannot be created
offline the SigLIP T1 entry is written as NOT EXECUTED with the exact error, and SigLIP is used for T3 only.
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from evaluation.find_benchmark.v2 import BENCHMARK_STATUS
from evaluation.find_benchmark.v2 import common as C
from evaluation.find_benchmark.v2 import metrics as M
from evaluation.find_benchmark.v2.backend_reid_project import market_split

RESULTS_NAME = "results_clip_eval.json"
MODELS = {
    "clip_vit_b32": ("ViT-B-32-quickgelu", "openai"),
    "siglip_vit_b16": ("ViT-B-16-SigLIP", "webli"),
}
PROMPT = "a photo of a {}"
MIN_FREE_MB = 1200


def _guard() -> None:
    C.forbid_project_imports()
    if os.environ.get("HF_HUB_OFFLINE") != "1" or not os.environ.get("HF_HOME"):
        raise SystemExit("Refusing to run: set HF_HUB_OFFLINE=1 and HF_HOME to the cached clip-eval-models folder.")
    if (C.ROOT / ".venv").resolve() == Path(sys.prefix).resolve():
        raise SystemExit("Refusing to run CLIP/SigLIP in the project .venv; use the separate clip-eval venv.")


def _device():
    import torch

    if not torch.cuda.is_available():
        return "cpu", "CPU (no CUDA)"
    free, total = torch.cuda.mem_get_info()
    if free / 2 ** 20 < MIN_FREE_MB:
        return "cpu", f"CPU (only {free / 2 ** 20:.0f} MB GPU memory free)"
    return "cuda", f"NVIDIA GPU ({torch.cuda.get_device_name(0)}), {free / 2 ** 20:.0f} MB free at start"


def encode_images(model, preprocess, paths: List[Path], device: str, batch: int = 64):
    import torch
    from PIL import Image

    feats, prep_s, fwd_s = [], 0.0, 0.0
    with torch.no_grad():
        for s in range(0, len(paths), batch):
            t0 = time.perf_counter()
            x = torch.stack([preprocess(Image.open(p).convert("RGB")) for p in paths[s:s + batch]]).to(device)
            prep_s += time.perf_counter() - t0
            t0 = time.perf_counter()
            f = model.encode_image(x)
            f = torch.nn.functional.normalize(f.float(), dim=-1)
            if device == "cuda":
                torch.cuda.synchronize()
            fwd_s += time.perf_counter() - t0
            feats.append(f.cpu().numpy())
    return np.concatenate(feats).astype(np.float32), prep_s, fwd_s


def run(data_dir: Path = C.DATA_DIR, subset_queries: int = 0, skip_t3: bool = False) -> Dict[str, Any]:
    import open_clip
    import torch

    _guard()
    manifest = C.load_manifest(data_dir)
    queries = C.read_json(data_dir / "queries.json")["queries"]
    problems = C.verify_files(manifest["coco128"]["files"] + [manifest["queries"]])
    if problems:
        raise SystemExit("manifest checksum problems: " + "; ".join(problems[:5]))
    device, device_desc = _device()
    q_files, g_files = market_split(manifest, subset_queries)
    rng = np.random.default_rng(C.SEED)
    sample = [(q_files + g_files)[i] for i in rng.choice(len(q_files) + len(g_files), 500, replace=False)]
    problems = C.verify_files(sample)
    if problems:
        raise SystemExit("Market-1501 checksum problems: " + "; ".join(problems[:5]))
    g_ids = np.array([f["person_id"] for f in g_files])

    out: Dict[str, Any] = {"backend_group": "clip_eval", "tasks": ["T1", "T3"], "status": BENCHMARK_STATUS,
                           "created_at": C.now_iso(), "device": device_desc, "prompt_template": PROMPT,
                           "backends": {}}
    for name, (arch, pretrained) in MODELS.items():
        rec: Dict[str, Any] = {"open_clip_model": arch, "pretrained": pretrained, "precision": "fp32"}
        if device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        model, _, preprocess = open_clip.create_model_and_transforms(arch, pretrained=pretrained, device=device)
        model.eval()
        rec["load_seconds"] = round(time.perf_counter() - t0, 2)
        try:
            tokenizer = open_clip.get_tokenizer(arch)
            tok_error = None
        except Exception as exc:                       # SigLIP: needs transformers + tokenizer files
            tokenizer, tok_error = None, f"{type(exc).__name__}: {exc}"

        # ---- T1 ----------------------------------------------------------------------------------
        if tokenizer is None:
            rec["T1"] = {"status": "NOT EXECUTED", "reason": f"text tokenizer unavailable offline ({tok_error}); "
                         "installing transformers / downloading tokenizer files needs owner approval"}
        else:
            with torch.no_grad():                       # warm-up
                model.encode_text(tokenizer([PROMPT.format("dog")]).to(device))
            rankings: Dict[str, Dict[str, List[List[Any]]]] = {}
            idx_ms, fwd_ms, q_ms = [], [], []
            prompts = {q["query_id"]: PROMPT.format(q["text"]) for q in queries}
            for cond in C.CONDITIONS:
                ents = C.image_entries(manifest, cond)
                ids = [e["image_id"] for e in ents]
                feats, prep_s, fwd_s = encode_images(model, preprocess, [C.abspath(e["path"]) for e in ents], device)
                idx_ms.append(1000 * (prep_s + fwd_s) / len(ents))
                fwd_ms.append(1000 * fwd_s / len(ents))
                rankings[cond] = {}
                for q in queries:
                    t0 = time.perf_counter()
                    with torch.no_grad():
                        tf = model.encode_text(tokenizer([prompts[q["query_id"]]]).to(device))
                        tf = torch.nn.functional.normalize(tf.float(), dim=-1).cpu().numpy()[0]
                    s = feats @ tf
                    order = sorted(range(len(ids)), key=lambda i: (-float(s[i]), ids[i]))
                    rankings[cond][q["query_id"]] = [[ids[i], round(float(s[i]), 5)] for i in order]
                    q_ms.append(1000 * (time.perf_counter() - t0))
            rec["T1"] = {"status": "EXECUTED", "prompts": prompts, "rankings": rankings,
                         "latency": {"index_ms_per_image_mean": round(float(np.mean(idx_ms)), 3),
                                     "index_forward_only_ms_per_image_mean": round(float(np.mean(fwd_ms)), 3),
                                     "query_ms_mean": round(float(np.mean(q_ms)), 3),
                                     "note": "index = image decode + preprocess + encode (batch 64); query = "
                                             "tokenise + text encode + similarity + sort over the gallery"}}
        # ---- T3 ----------------------------------------------------------------------------------
        if not skip_t3:
            t0 = time.perf_counter()
            qe, qp, qf = encode_images(model, preprocess, [C.abspath(f["path"]) for f in q_files], device)
            ge, gp, gf = encode_images(model, preprocess, [C.abspath(f["path"]) for f in g_files], device)
            n_all = len(q_files) + len(g_files)
            entries, q_ms = [], []
            for i in range(len(q_files)):
                t1 = time.perf_counter()
                entries.append(M.reid_ranked_entry(ge @ qe[i], g_ids, q_files[i]["person_id"]))
                q_ms.append(1000 * (time.perf_counter() - t1))
            rec["T3"] = {"status": "EXECUTED", "queries": entries,
                         "latency": {"index_ms_per_image": round(1000 * (qp + qf + gp + gf) / n_all, 3),
                                     "index_forward_only_ms_per_image": round(1000 * (qf + gf) / n_all, 3),
                                     "query_ms_mean": round(float(np.mean(q_ms)), 3)}}
            del qe, ge
        if device == "cuda":
            rec["vram"] = {"peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1),
                           "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 2 ** 20, 1)}
        else:
            rec["vram"] = {"peak_allocated_mb": None, "note": "ran on CPU"}
        rec["resources_after"] = C.resource_snapshot()
        out["backends"][name] = rec
        del model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    out.update({"environment": C.environment({"open_clip": open_clip.__version__,
                                              "hf_home": os.environ.get("HF_HOME"),
                                              "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE")}),
                "query_files": [Path(f["path"]).name for f in q_files],
                "gallery_files": [Path(f["path"]).name for f in g_files],
                "subset_queries": subset_queries or None,
                "manifest_fingerprint": manifest["content_fingerprint_sha256"],
                "checksums_verified": "all coco128 files; 500-file seeded Market-1501 sample"})
    C.forbid_project_imports()
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="find_v2 evaluation-only CLIP / SigLIP backends (separate venv).")
    ap.add_argument("--subset-queries", type=int, default=0)
    ap.add_argument("--skip-t3", action="store_true")
    args = ap.parse_args(argv)
    res = run(subset_queries=args.subset_queries, skip_t3=args.skip_t3)
    path = C.write_json_atomic(C.DATA_DIR / RESULTS_NAME, res)
    print(f"{BENCHMARK_STATUS}: wrote {path}; device {res['device']}")
    for name, b in res["backends"].items():
        print(name, "T1", b.get("T1", {}).get("status"), b.get("T1", {}).get("latency"), "T3",
              b.get("T3", {}).get("latency"), b["vram"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
