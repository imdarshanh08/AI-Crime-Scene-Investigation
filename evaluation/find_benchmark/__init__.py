"""SYNTHETIC FIND benchmark (find_v1): generated CCTV-like clips with exact ground truth.

This package must stay importable without touching any TRACE-AI database or case folder:
it imports no project module at import time. ``generate`` writes clips and ground truth to
``outputs/benchmarks/find_v1`` (or a caller-supplied directory outside the case folders);
``evaluate`` scores FIND-style appearance lists against that ground truth, and its ``--run``
mode executes the current FIND search under a throwaway database.

Status of any number produced here: "BENCHMARKED on synthetic data - not real-world validated".
"""

DATASET_VERSION = "find_v1"
BENCHMARK_STATUS = "BENCHMARKED on synthetic data — not real-world validated"
