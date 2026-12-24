from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import profile_ram  # noqa: E402


def test_evaluate_snapshots_budget_pass_and_fail() -> None:
    p1 = profile_ram.ProcessSample(
        pid=101, name="python", rss_mb=1500.0, cmdline="python main.py"
    )
    p2 = profile_ram.ProcessSample(
        pid=202, name="llama-server", rss_mb=3100.0, cmdline="llama-server"
    )
    snap_ok = profile_ram.RamSnapshot(timestamp=1.0, total_rss_mb=4600.0, processes=[p2, p1])

    res_ok = profile_ram.evaluate_snapshots([snap_ok], budget_mb=5200.0)
    assert res_ok.within_budget is True
    assert res_ok.peak_total_rss_mb == 4600.0
    assert res_ok.headroom_mb == 600.0

    snap_over = profile_ram.RamSnapshot(timestamp=2.0, total_rss_mb=5450.0, processes=[p2, p1])
    res_over = profile_ram.evaluate_snapshots([snap_ok, snap_over], budget_mb=5200.0)
    assert res_over.within_budget is False
    assert res_over.peak_total_rss_mb == 5450.0
    assert res_over.headroom_mb == -250.0


def test_profile_ram_cli_run_pass_and_exceed() -> None:
    # Under realistic 5200 MB ceiling, a short python one-liner must pass (exit code 0)
    exit_ok = profile_ram.main(
        [
            "--budget-mb",
            "5200",
            "--no-llama",
            "--run",
            "--",
            sys.executable,
            "-c",
            "print('ok')",
        ]
    )
    assert exit_ok == 0

    # Under an artificially tiny 1 MB ceiling, Python RSS exceeds budget -> exit code 1
    exit_fail = profile_ram.main(
        [
            "--budget-mb",
            "1",
            "--no-llama",
            "--run",
            "--",
            sys.executable,
            "-c",
            "import time; time.sleep(0.05)",
        ]
    )
    assert exit_fail == 1
