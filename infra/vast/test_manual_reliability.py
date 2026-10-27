"""Control-plane regressions observed in the manual session; no network/model."""
import pathlib
import tempfile
import unittest
from unittest.mock import patch
import controller
import watchdog


class ManualReliability(unittest.TestCase):
    def test_single_watchdog_across_worktrees(self):
        with tempfile.TemporaryDirectory() as d:
            path = str(pathlib.Path(d) / "program.lock")
            first = watchdog.acquire_watchdog_lock(path)
            try:
                with self.assertRaises(SystemExit):
                    watchdog.acquire_watchdog_lock(path)
            finally:
                first.close()
            watchdog.acquire_watchdog_lock(path).close()

    def test_retry_gpu_and_total_cost(self):
        offers = [dict(id=1, gpu_name="L40S", dph_total=.6, inet_down_cost=.04),
                  dict(id=2, gpu_name="RTX PRO 5000", dph_total=.5, inet_down_cost=0),
                  dict(id=3, gpu_name="L40S", dph_total=.8, inet_down_cost=0)]
        man = dict(gpu_query="gpu_ram>=40", disk=80, expected_gpu="L40S",
                   estimated_billed_h=1, estimated_download_gb=32)
        with patch.object(controller, "vast", return_value=offers), patch.object(controller, "wedged_machines", return_value=set()):
            self.assertEqual([o["id"] for o in controller.search_offers(man)], [3, 1])


if __name__ == "__main__":
    unittest.main()
