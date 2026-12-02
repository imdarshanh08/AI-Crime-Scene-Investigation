"""FIND benchmark find_v2: REAL images (coco128, Market-1501) plus deterministic degraded copies.

Importable from the project venv AND from the separate CLIP evaluation venv: no module in this
package imports a TRACE-AI project module at import time. Backends that need FIND code
(``backend_find``, ``backend_reid_project``) isolate every TRACE_AI_* path in a temporary folder
BEFORE importing it and refuse to run against the project case database.

Status of every number: "BENCHMARKED (coco128 / Market-1501 / degraded copies)" - never
"real-world validated". Nothing here is case evidence and nothing is registered in any database.
"""

DATASET_VERSION = "find_v2"
BENCHMARK_STATUS = "BENCHMARKED (coco128 / Market-1501 / degraded copies)"
