#!/usr/bin/env python3
"""RAM profiler enforcing the 8 GB target device budget (<= 5.2 GB / 5200 MB combined RSS).

Monitors combined RSS of the Python application (and its child processes) plus any
running `llama-server` process. Exits with code 1 if peak RSS exceeds the configured budget.

Usage examples:
    uv run python scripts/profile_ram.py --budget-mb 5200
    uv run python scripts/profile_ram.py --watch 0.5 --duration 10
    uv run python scripts/profile_ram.py --budget-mb 5200 --run -- uv run pytest
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import psutil

from config import load_config

DEFAULT_BUDGET_MB = 5200.0
DEFAULT_PROCESS_PATTERNS = ("llama-server",)


@dataclass(slots=True)
class ProcessSample:
    pid: int
    name: str
    rss_mb: float
    cmdline: str


@dataclass(slots=True)
class RamSnapshot:
    timestamp: float
    total_rss_mb: float
    processes: list[ProcessSample] = field(default_factory=list)


@dataclass(slots=True)
class RamProfileResult:
    budget_mb: float
    peak_total_rss_mb: float
    peak_processes: list[ProcessSample]
    samples_count: int
    within_budget: bool
    child_exit_code: int | None = None

    @property
    def headroom_mb(self) -> float:
        return self.budget_mb - self.peak_total_rss_mb


def _collect_process_tree(root_pid: int) -> list[psutil.Process]:
    try:
        root = psutil.Process(root_pid)
        return [root, *root.children(recursive=True)]
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return []


def collect_target_processes(
    *,
    pids: list[int] | None = None,
    name_patterns: tuple[str, ...] = DEFAULT_PROCESS_PATTERNS,
    include_self: bool = False,
) -> list[ProcessSample]:
    """Return deduplicated RSS samples for explicitly given PIDs (+children) and name patterns."""
    seen: dict[int, ProcessSample] = {}
    self_pid = psutil.Process().pid

    candidates: list[psutil.Process] = []
    if include_self:
        candidates.append(psutil.Process(self_pid))

    for pid in pids or []:
        candidates.extend(_collect_process_tree(pid))

    lowered_patterns = tuple(p.lower() for p in name_patterns if p)
    if lowered_patterns:
        for proc in psutil.process_iter(attrs=["pid", "name", "cmdline"]):
            try:
                if proc.pid == self_pid and not include_self:
                    continue
                name = (proc.info.get("name") or "").lower()
                cmdline_parts = proc.info.get("cmdline") or []
                cmdline = " ".join(cmdline_parts).lower()
                if any(pat in name or pat in cmdline for pat in lowered_patterns):
                    candidates.append(proc)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue

    for proc in candidates:
        if proc.pid in seen:
            continue
        try:
            mem = proc.memory_info()
            cmdline_str = " ".join(proc.cmdline())[:160]
            seen[proc.pid] = ProcessSample(
                pid=proc.pid,
                name=proc.name(),
                rss_mb=mem.rss / (1024 * 1024),
                cmdline=cmdline_str,
            )
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    return sorted(seen.values(), key=lambda s: s.rss_mb, reverse=True)


def take_snapshot(
    *,
    pids: list[int] | None = None,
    name_patterns: tuple[str, ...] = DEFAULT_PROCESS_PATTERNS,
    include_self: bool = False,
) -> RamSnapshot:
    samples = collect_target_processes(
        pids=pids,
        name_patterns=name_patterns,
        include_self=include_self,
    )
    return RamSnapshot(
        timestamp=time.time(),
        total_rss_mb=sum(s.rss_mb for s in samples),
        processes=samples,
    )


def evaluate_snapshots(
    snapshots: list[RamSnapshot],
    budget_mb: float = DEFAULT_BUDGET_MB,
    child_exit_code: int | None = None,
) -> RamProfileResult:
    if not snapshots:
        return RamProfileResult(
            budget_mb=budget_mb,
            peak_total_rss_mb=0.0,
            peak_processes=[],
            samples_count=0,
            within_budget=True,
            child_exit_code=child_exit_code,
        )

    peak = max(snapshots, key=lambda s: s.total_rss_mb)
    return RamProfileResult(
        budget_mb=budget_mb,
        peak_total_rss_mb=peak.total_rss_mb,
        peak_processes=peak.processes,
        samples_count=len(snapshots),
        within_budget=peak.total_rss_mb <= budget_mb,
        child_exit_code=child_exit_code,
    )


def profile_command(
    command: list[str],
    *,
    budget_mb: float = DEFAULT_BUDGET_MB,
    interval_sec: float = 0.25,
    extra_pids: list[int] | None = None,
    name_patterns: tuple[str, ...] = DEFAULT_PROCESS_PATTERNS,
) -> RamProfileResult:
    """Spawn `command`, continuously sample its tree + matching daemons, and check budget."""
    proc = subprocess.Popen(command)
    snapshots: list[RamSnapshot] = []
    tracked_pids = [proc.pid, *(extra_pids or [])]

    try:
        while True:
            snapshots.append(
                take_snapshot(
                    pids=tracked_pids,
                    name_patterns=name_patterns,
                    include_self=False,
                )
            )
            ret = proc.poll()
            if ret is not None:
                break
            time.sleep(interval_sec)
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=5)

    return evaluate_snapshots(snapshots, budget_mb=budget_mb, child_exit_code=proc.returncode)


def resolve_budget_mb(budget_mb: float | None, config_path: Path | None) -> float:
    if budget_mb is not None:
        return budget_mb
    if config_path is not None and config_path.exists():
        return float(load_config(config_path).app.ram_budget_mb)
    for candidate in (Path("config.yaml"), Path("config.example.yaml")):
        if candidate.exists():
            return float(load_config(candidate).app.ram_budget_mb)
    return DEFAULT_BUDGET_MB


def format_report(result: RamProfileResult) -> str:
    status = "OK (WITHIN BUDGET)" if result.within_budget else "EXCEEDED RAM BUDGET!"
    peak_gb = result.peak_total_rss_mb / 1024
    budget_gb = result.budget_mb / 1024
    lines = [
        f"RAM Profile Result: {status}",
        f"  Peak Combined RSS : {result.peak_total_rss_mb:.1f} MB ({peak_gb:.2f} GB)",
        f"  Target Budget     : {result.budget_mb:.1f} MB ({budget_gb:.2f} GB)",
        f"  Headroom          : {result.headroom_mb:+.1f} MB",
        f"  Samples Collected : {result.samples_count}",
    ]
    if result.child_exit_code is not None:
        lines.append(f"  Command Exit Code : {result.child_exit_code}")
    if result.peak_processes:
        lines.append("  Processes at Peak :")
        for p in result.peak_processes:
            lines.append(f"    - PID {p.pid:>6} | {p.rss_mb:7.1f} MB | {p.name} ({p.cmdline})")
    else:
        lines.append("  Processes at Peak : (none matched)")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Monitor combined RSS (Python app + llama-server) against 5.2 GB budget."
    )
    parser.add_argument(
        "--budget-mb",
        type=float,
        default=None,
        help="Max allowed combined RSS in MB (defaults to app.ram_budget_mb in config or 5200).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional path to config.yaml to read app.ram_budget_mb.",
    )
    parser.add_argument(
        "--pid",
        type=int,
        action="append",
        default=[],
        help="Additional PID(s) to monitor (including child processes).",
    )
    parser.add_argument(
        "--process-name",
        action="append",
        default=[],
        help=(
            "Process name/cmdline substring(s) to include "
            "(llama-server is always included unless --no-llama)."
        ),
    )
    parser.add_argument(
        "--no-llama",
        action="store_true",
        help="Do not automatically include running llama-server processes.",
    )
    parser.add_argument(
        "--include-self",
        action="store_true",
        help="Include this profiler process in snapshot/watch mode.",
    )
    parser.add_argument(
        "--watch",
        type=float,
        default=0.0,
        help=(
            "Polling interval in seconds for watch mode "
            "(0 = single snapshot unless --run is used)."
        ),
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=5.0,
        help="Duration in seconds for --watch mode (default: 5.0).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON output.",
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="Launch the command passed after `--run` (or after `--`) and profile its RSS.",
    )

    raw_argv = list(sys.argv[1:] if argv is None else argv)
    run_cmd: list[str] | None = None
    if "--run" in raw_argv:
        idx = raw_argv.index("--run")
        rest = raw_argv[idx + 1 :]
        if rest and rest[0] == "--":
            rest = rest[1:]
        run_cmd = rest
        raw_argv = raw_argv[: idx + 1]

    args = parser.parse_args(raw_argv)
    args.run_cmd = run_cmd
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    budget_mb = resolve_budget_mb(args.budget_mb, args.config)

    patterns: list[str] = []
    if not args.no_llama:
        patterns.extend(DEFAULT_PROCESS_PATTERNS)
    patterns.extend(args.process_name)
    pattern_tuple = tuple(patterns)

    if args.run:
        cmd = list(args.run_cmd or [])
        if not cmd:
            print("Error: --run requires a command to execute.", file=sys.stderr)
            return 2
        interval = args.watch if args.watch > 0 else 0.25
        result = profile_command(
            cmd,
            budget_mb=budget_mb,
            interval_sec=interval,
            extra_pids=args.pid,
            name_patterns=pattern_tuple,
        )
    elif args.watch > 0:
        snapshots: list[RamSnapshot] = []
        deadline = time.monotonic() + max(args.duration, args.watch)
        while True:
            snapshots.append(
                take_snapshot(
                    pids=args.pid,
                    name_patterns=pattern_tuple,
                    include_self=args.include_self,
                )
            )
            if time.monotonic() >= deadline:
                break
            time.sleep(args.watch)
        result = evaluate_snapshots(snapshots, budget_mb=budget_mb)
    else:
        snap = take_snapshot(
            pids=args.pid,
            name_patterns=pattern_tuple,
            include_self=args.include_self or not (args.pid or args.process_name),
        )
        result = evaluate_snapshots([snap], budget_mb=budget_mb)

    if args.as_json:
        payload = asdict(result)
        payload["headroom_mb"] = result.headroom_mb
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(format_report(result))

    if not result.within_budget:
        print(
            f"WARNING: Peak RSS ({result.peak_total_rss_mb:.1f} MB) exceeded "
            f"8 GB target ceiling ({result.budget_mb:.1f} MB)!",
            file=sys.stderr,
        )
        return 1

    if result.child_exit_code not in (None, 0):
        return int(result.child_exit_code)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
