"""M3: a real PyTorch CUDA out-of-memory error is recognised and the job is repeated on the CPU.

Finding (2026-11-28, RTX 3050 Laptop 4 GB, driver 621.40): asking CUDA for twice the card's memory
did NOT fail. The Windows driver spills oversized allocations into shared system memory, so on this
machine a true out-of-memory error may never be raised; the free-memory threshold is the effective
guard. To still exercise the real exception path, this test caps PyTorch's allocator for this
process (set_per_process_memory_fraction), which makes PyTorch itself raise torch.OutOfMemoryError
before any memory is taken. The cap is removed and the cache emptied afterwards, so later tests
see the GPU as before. Skipped without a CUDA GPU.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from services import gpu_coordinator as GC  # noqa: E402

CAP = 0.02            # 2 % of the card (about 80 MB on 4 GB)
REQUEST = 512 * 1024 ** 2


@unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA GPU")
class RealCudaOomTests(unittest.TestCase):
    def setUp(self):
        torch.cuda.empty_cache()
        self.addCleanup(torch.cuda.empty_cache)
        self.addCleanup(torch.cuda.set_per_process_memory_fraction, 1.0)

    def test_real_out_of_memory_is_recognised_and_the_job_is_repeated_on_the_cpu(self):
        free_before = torch.cuda.mem_get_info()[0]
        attempts = []

        def job():
            device, description = GC.choose_device()
            attempts.append((device, description))
            if device != "cpu":
                torch.cuda.set_per_process_memory_fraction(CAP)
                torch.empty(REQUEST, dtype=torch.uint8, device="cuda")   # above the cap: PyTorch raises OOM
            return "finished"

        self.assertEqual(GC.run_with_cpu_retry("real OOM probe", job), "finished")
        self.assertNotEqual(attempts[0][0], "cpu", f"control: the first attempt used the GPU ({attempts[0][1]})")
        self.assertEqual([a[0] for a in attempts[1:]], ["cpu"])
        fallback = [e for e in GC.recent_events() if e.get("owner") == "real OOM probe"
                    and e.get("event") == "cpu_fallback"]
        self.assertTrue(fallback and "out of memory" in fallback[-1]["detail"].lower(), GC.recent_events()[-3:])
        torch.cuda.set_per_process_memory_fraction(1.0)
        torch.cuda.empty_cache()
        self.assertGreater(torch.cuda.mem_get_info()[0], free_before - 64 * 1024 ** 2, "no GPU memory left held")

    def test_the_real_exception_type_is_classified_as_out_of_memory(self):
        torch.cuda.set_per_process_memory_fraction(CAP)
        with self.assertRaises(torch.cuda.OutOfMemoryError) as caught:
            torch.empty(REQUEST, dtype=torch.uint8, device="cuda")
        self.assertTrue(GC.is_cuda_oom(caught.exception))


if __name__ == "__main__":
    unittest.main()
