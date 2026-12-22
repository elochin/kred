#!/usr/bin/env python3
"""Parallel, resumable simulation campaign runner for Kohonen-RED (KRED) on ns-3.48.

Tailored for multi-core Linux servers (optional physical-core pinning via ``taskset``)
using stdlib only.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import datetime as dt
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


@dataclass(frozen=True)
class JobSpec:
    stage: str
    job_id: str
    kind: str  # "train" or "sim"
    args: List[str]
    seed: int
    run: int
    meta: Dict[str, str] = field(default_factory=dict)


def detect_git_commit(cwd: Path) -> str:
    try:
        r = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if r.returncode == 0:
            return r.stdout.strip()
    except Exception:
        pass
    return "unknown"


def detect_ns3_version(ns3_dir: Path) -> str:
    vf = ns3_dir / "VERSION"
    if vf.is_file():
        return vf.read_text(encoding="utf-8").strip()
    return "unknown"


def find_binary(ns3_dir: Path, name: str, profile: str = "optimized") -> Path:
    ver = detect_ns3_version(ns3_dir)
    candidates = [
        ns3_dir / "build" / "contrib" / "kred" / "examples" / f"ns{ver}-{name}-{profile}",
        ns3_dir / "build" / "contrib" / "kred" / "examples" / f"ns3.48-{name}-{profile}",
        ns3_dir / "build" / "contrib" / "kred" / "examples" / f"{name}-{profile}",
        ns3_dir / "build" / "contrib" / "kred" / "examples" / name,
    ]
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return c
    return candidates[0]


def is_valid_csv(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with path.open("r", encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        return len(lines) >= 2
    except Exception:
        return False


def is_valid_weight_file(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with path.open("r", encoding="utf-8") as f:
            first = f.readline().strip()
        return first == "KRED_SOM_V1"
    except Exception:
        return False


def build_jobs(
    out_dir: Path,
    runs: int,
    quick: bool,
    seed: int = 1,
) -> tuple[List[JobSpec], List[JobSpec]]:
    weights_dir = out_dir / "results" / "weights"
    traces_dir = out_dir / "results" / "traces"
    runs_dir = out_dir / "results" / "runs"

    train_dur = 60.0 if quick else 600.0
    train_steps = 2000 if quick else 40000
    sim_dur = 80.0 if quick else 300.0
    sim_warmup = 40.0 if quick else 50.0
    sample_iv = 0.25 if quick else 0.1

    def wpath(tag: str) -> Path:
        return weights_dir / f"som_{tag}.txt"

    # Stage A: Training runs (parallel)
    train_configs = [
        ("25x25_fixed_r1", False, 25, 25, 1),
        ("25x25_fixed_r2", False, 25, 25, 2),
        ("25x25_fixed_r3", False, 25, 25, 3),
        ("25x25_legacy_r1", True, 25, 25, 1),
        ("10x10_fixed_r1", False, 10, 10, 1),
        ("40x40_fixed_r1", False, 40, 40, 1),
    ]
    train_jobs: List[JobSpec] = []
    for tag, legacy, rows, cols, trun in train_configs:
        wf = wpath(tag)
        tf = traces_dir / f"train_{tag}.csv"
        train_jobs.append(
            JobSpec(
                stage="A_train",
                job_id=f"train_{tag}",
                kind="train",
                seed=seed,
                run=trun,
                args=[
                    f"--legacy={'true' if legacy else 'false'}",
                    "--nFlows=20",
                    f"--duration={train_dur}",
                    "--bottleneckRate=5Mbps",
                    "--accessRate=10Mbps",
                    "--delay=50ms",
                    "--queueSize=200",
                    "--minTh=100",
                    "--maxTh=150",
                    "--qW=0.00008",
                    "--lInterm=10",
                    f"--trainSteps={train_steps}",
                    f"--somRows={rows}",
                    f"--somCols={cols}",
                    f"--seed={seed}",
                    f"--run={trun}",
                    f"--sampleInterval={0.5 if not quick else 1.0}",
                    f"--weightFile={wf}",
                    f"--traceCsv={tf}",
                ],
                meta={"tag": tag, "weight_file": str(wf)},
            )
        )

    sim_jobs: List[JobSpec] = []

    def add_sim(
        stage: str,
        group: str,
        aqm: str,
        scenario: str,
        delay: str,
        run_idx: int,
        weight_tag: Optional[str] = None,
        som_rows: int = 25,
        som_cols: int = 25,
        q_w: float = 0.00008,
        min_th: float = -1.0,
        save_trace: bool = False,
        extra_meta: Optional[Dict[str, str]] = None,
    ) -> None:
        job_id = f"{stage}_{group}_{aqm}_{scenario}_{delay}_r{run_idx}"
        csv_path = runs_dir / f"{job_id}.csv"
        args = [
            f"--aqm={aqm}",
            f"--scenario={scenario}",
            f"--delay={delay}",
            "--bottleneckRate=5Mbps",
            "--accessRate=10Mbps",
            "--queueSize=200",
            f"--minTh={min_th}",
            "--maxTh=150",
            f"--qW={q_w}",
            "--lInterm=10",
            f"--somRows={som_rows}",
            f"--somCols={som_cols}",
            f"--seed={seed}",
            f"--run={run_idx}",
            f"--duration={sim_dur}",
            f"--warmup={sim_warmup}",
            f"--sampleInterval={sample_iv}",
            f"--summaryCsv={csv_path}",
        ]
        if weight_tag is not None:
            args.append(f"--weightFile={wpath(weight_tag)}")
        if save_trace:
            args.append(f"--traceCsv={traces_dir / (job_id + '.csv')}")
        meta = {
            "stage": stage,
            "group": group,
            "aqm": aqm,
            "scenario": scenario,
            "delay": delay,
            "weight_tag": weight_tag or "",
            "q_w": str(q_w),
            "min_th_cfg": str(min_th),
            "som_size": f"{som_rows}x{som_cols}",
            "csv_path": str(csv_path),
        }
        if extra_meta:
            meta.update(extra_meta)
        sim_jobs.append(
            JobSpec(
                stage=stage,
                job_id=job_id,
                kind="sim",
                args=args,
                seed=seed,
                run=run_idx,
                meta=meta,
            )
        )

    all_aqms = ["kred", "kred-legacy", "red", "ared", "droptail"]
    sweep_aqms = ["kred", "kred-legacy", "ared"]

    def wtag_for(aqm: str) -> Optional[str]:
        if aqm == "kred":
            return "25x25_fixed_r1"
        if aqm == "kred-legacy":
            return "25x25_legacy_r1"
        return None

    # Stage B: Scenario 1 (grad: linear ramp 50->250 flows)
    for delay in ["30ms", "1ms", "10ms", "50ms", "70ms", "100ms"]:
        aqms = all_aqms if delay == "30ms" else sweep_aqms
        for aqm in aqms:
            for r in range(1, runs + 1):
                add_sim(
                    "B_grad",
                    "main",
                    aqm,
                    "grad",
                    delay,
                    r,
                    weight_tag=wtag_for(aqm),
                    save_trace=(r == 1),
                )

    # Stage C: Scenario 2 (step: 50/25/100/50/25/100)
    for delay in ["30ms", "1ms", "10ms", "50ms", "70ms", "100ms"]:
        aqms = all_aqms if delay == "30ms" else sweep_aqms
        for aqm in aqms:
            for r in range(1, runs + 1):
                add_sim(
                    "C_step",
                    "main",
                    aqm,
                    "step",
                    delay,
                    r,
                    weight_tag=wtag_for(aqm),
                    save_trace=(r == 1),
                )

    # Stage D: Scenario 2 variable RTT (step-rttvar)
    for delay in ["50ms", "1ms", "100ms"]:
        aqms = all_aqms if delay == "50ms" else sweep_aqms
        for aqm in aqms:
            for r in range(1, runs + 1):
                add_sim(
                    "D_rttvar",
                    "main",
                    aqm,
                    "step-rttvar",
                    delay,
                    r,
                    weight_tag=wtag_for(aqm),
                    save_trace=(r == 1),
                )

    # Stage E: Sensitivity (step, delay=30ms)
    sens_cases = [
        ("som_10x10", "kred", "10x10_fixed_r1", 10, 10, 0.00008, 100.0),
        ("som_40x40", "kred", "40x40_fixed_r1", 40, 40, 0.00008, 100.0),
        ("train_r2", "kred", "25x25_fixed_r2", 25, 25, 0.00008, 100.0),
        ("train_r3", "kred", "25x25_fixed_r3", 25, 25, 0.00008, 100.0),
        ("qw_4e-5", "kred", "25x25_fixed_r1", 25, 25, 0.00004, 100.0),
        ("qw_2e-4", "kred", "25x25_fixed_r1", 25, 25, 0.0002, 100.0),
        ("minth_50", "kred", "25x25_fixed_r1", 25, 25, 0.00008, 50.0),
    ]
    for grp, aqm, wt, sr, sc, qw, mth in sens_cases:
        for r in range(1, runs + 1):
            add_sim(
                "E_sens",
                grp,
                aqm,
                "step",
                "30ms",
                r,
                weight_tag=wt,
                som_rows=sr,
                som_cols=sc,
                q_w=qw,
                min_th=mth,
                save_trace=(r == 1),
            )

    return train_jobs, sim_jobs


def get_physical_core_list(max_jobs: int) -> List[int]:
    """Return physical core IDs on large dual-socket hosts (40C/80T) or fallback."""
    if shutil.which("taskset") is None:
        return []
    cpu_count = os.cpu_count() or 1
    if cpu_count >= 80:
        # Typical dual-socket 40C/80T layout: physical cores 0-39, SMT siblings 40-79
        phys = list(range(40))
        return phys[: min(max_jobs, len(phys))]
    return []


def run_job_batch(
    label: str,
    jobs: List[JobSpec],
    bin_path: Path,
    jobs_count: int,
    core_list: List[int],
    journal_path: Path,
    repo_commit: str,
    ns3_ver: str,
) -> tuple[int, int, int]:
    total = len(jobs)
    skipped = 0
    to_run: List[JobSpec] = []

    for j in jobs:
        if j.kind == "train":
            if is_valid_weight_file(Path(j.meta["weight_file"])):
                skipped += 1
                continue
        else:
            if is_valid_csv(Path(j.meta["csv_path"])):
                skipped += 1
                continue
        to_run.append(j)

    print(f"[{label}] total={total}, skipped(resumed)={skipped}, to_run={len(to_run)}", flush=True)
    if not to_run:
        return skipped, 0, 0

    lock = threading.Lock()
    core_queue: List[Optional[int]] = (
        [core_list[i % len(core_list)] for i in range(jobs_count)] if core_list else [None] * jobs_count
    )
    free_slots = list(range(jobs_count))
    t0 = time.monotonic()
    done = 0
    failed = 0
    hostname = platform.node()

    def execute(spec: JobSpec) -> tuple[JobSpec, int, float]:
        with lock:
            slot = free_slots.pop()
            core = core_queue[slot]

        cmd: List[str] = []
        if core is not None:
            cmd.extend(["taskset", "-c", str(core)])
        cmd.append(str(bin_path))

        tmp_csv: Optional[Path] = None
        final_csv: Optional[Path] = None
        run_args = list(spec.args)
        if spec.kind == "sim":
            final_csv = Path(spec.meta["csv_path"])
            tmp_csv = final_csv.with_suffix(".csv.tmp")
            if tmp_csv.exists():
                tmp_csv.unlink()
            run_args = [
                f"--summaryCsv={tmp_csv}" if a.startswith("--summaryCsv=") else a
                for a in run_args
            ]
        cmd.extend(run_args)

        start_iso = dt.datetime.now(dt.timezone.utc).isoformat()
        ts = time.monotonic()
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True)
            rc = proc.returncode
            if rc == 0 and spec.kind == "sim" and tmp_csv and final_csv:
                if is_valid_csv(tmp_csv):
                    tmp_csv.replace(final_csv)
                else:
                    rc = 2
            elif rc != 0 and tmp_csv and tmp_csv.exists():
                tmp_csv.unlink()
        except Exception:
            rc = 99
            proc = None
        elapsed = time.monotonic() - ts
        end_iso = dt.datetime.now(dt.timezone.utc).isoformat()

        entry = {
            "stage": spec.stage,
            "job_id": spec.job_id,
            "kind": spec.kind,
            "seed": spec.seed,
            "run": spec.run,
            "core": core,
            "cmd": cmd,
            "returncode": rc,
            "wall_s": round(elapsed, 3),
            "start_utc": start_iso,
            "end_utc": end_iso,
            "hostname": hostname,
            "git_commit": repo_commit,
            "ns3_version": ns3_ver,
        }
        if rc != 0 and proc is not None:
            entry["stderr_tail"] = (proc.stderr or "")[-500:]
            entry["stdout_tail"] = (proc.stdout or "")[-500:]

        with lock:
            with journal_path.open("a", encoding="utf-8") as jf:
                jf.write(json.dumps(entry) + "\n")
            free_slots.append(slot)

        return spec, rc, elapsed

    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs_count) as ex:
        futs = [ex.submit(execute, spec) for spec in to_run]
        for fut in concurrent.futures.as_completed(futs):
            spec, rc, _ = fut.result()
            done += 1
            if rc != 0:
                failed += 1
                print(f"  [FAIL] {spec.job_id} (rc={rc})", flush=True)
            if done == len(to_run) or done % max(1, len(to_run) // 10) == 0 or done <= 3:
                wall = time.monotonic() - t0
                rate = done / wall if wall > 0 else 0.0
                eta = (len(to_run) - done) / rate if rate > 0 else 0.0
                print(
                    f"  [{label}] {done}/{len(to_run)} done (failed={failed}) | "
                    f"elapsed={wall:.1f}s | ETA={eta:.1f}s",
                    flush=True,
                )

    return skipped, done - failed, failed


def merge_summary(sim_jobs: List[JobSpec], out_csv: Path) -> int:
    rows: List[Dict[str, str]] = []
    fieldnames: List[str] = []
    extra_cols = ["stage", "group", "weight_tag", "q_w_cfg", "min_th_cfg", "som_size", "job_id"]

    for spec in sim_jobs:
        p = Path(spec.meta["csv_path"])
        if not is_valid_csv(p):
            continue
        with p.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames and not fieldnames:
                fieldnames = extra_cols + list(reader.fieldnames)
            for row in reader:
                merged = {
                    "stage": spec.stage,
                    "group": spec.meta["group"],
                    "weight_tag": spec.meta["weight_tag"],
                    "q_w_cfg": spec.meta["q_w"],
                    "min_th_cfg": spec.meta["min_th_cfg"],
                    "som_size": spec.meta["som_size"],
                    "job_id": spec.job_id,
                }
                merged.update(row)
                rows.append(merged)

    if not rows:
        return 0
    tmp = out_csv.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(out_csv)
    return len(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run parallel KRED ns-3 simulation campaign.")
    parser.add_argument("--ns3-dir", required=True, type=Path, help="Path to ns-3.48 root")
    parser.add_argument("--out-dir", required=True, type=Path, help="Output directory")
    parser.add_argument("--profile", default="optimized", help="ns-3 build profile (default: optimized)")
    parser.add_argument("--jobs", type=int, default=36, help="Max concurrent workers (default: 36)")
    parser.add_argument("--runs", type=int, default=10, help="RngRun repetitions per point (default: 10)")
    parser.add_argument("--seed", type=int, default=1, help="ns-3 RNG seed (default: 1)")
    parser.add_argument("--pin-physical-cores", action="store_true", help="Pin workers to physical cores via taskset")
    parser.add_argument("--quick", action="store_true", help="Shortened smoke campaign")
    parser.add_argument("--dry-run", action="store_true", help="List job counts without running")
    args = parser.parse_args()

    ns3_dir = args.ns3_dir.resolve()
    out_dir = args.out_dir.resolve()
    cpu_count = os.cpu_count() or 1
    jobs_count = max(1, min(args.jobs, cpu_count))
    runs = max(1, args.runs)

    train_jobs, sim_jobs = build_jobs(out_dir, runs=runs, quick=args.quick, seed=args.seed)

    stage_counts: Dict[str, int] = {}
    for j in train_jobs + sim_jobs:
        stage_counts[j.stage] = stage_counts.get(j.stage, 0) + 1

    print(f"Host: {platform.node()} | CPUs={cpu_count} | workers={jobs_count} | runs={runs} | quick={args.quick}")
    print(f"Total jobs: {len(train_jobs) + len(sim_jobs)} (train={len(train_jobs)}, sim={len(sim_jobs)})")
    for st in sorted(stage_counts):
        print(f"  {st}: {stage_counts[st]} jobs")

    if args.dry_run:
        print("Dry run complete.")
        return 0

    train_bin = find_binary(ns3_dir, "kred-train", args.profile)
    sim_bin = find_binary(ns3_dir, "kred-sim", args.profile)
    if not train_bin.is_file() or not sim_bin.is_file():
        print(f"ERROR: missing binaries: {train_bin} or {sim_bin}", file=sys.stderr)
        return 1

    for sub in ["results/weights", "results/traces", "results/runs"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    journal_path = out_dir / "results" / "journal.jsonl"
    repo_commit = detect_git_commit(Path(__file__).resolve().parent.parent)
    ns3_ver = detect_ns3_version(ns3_dir)
    core_list = get_physical_core_list(jobs_count) if args.pin_physical_cores else []
    if core_list:
        print(f"CPU pinning enabled across physical cores: {core_list[0]}..{core_list[-1]} ({len(core_list)} cores)")

    _, _, train_fail = run_job_batch(
        "A_train",
        train_jobs,
        train_bin,
        min(jobs_count, len(train_jobs)),
        core_list,
        journal_path,
        repo_commit,
        ns3_ver,
    )
    if train_fail > 0:
        print(f"ERROR: {train_fail} training job(s) failed; aborting simulation stages.", file=sys.stderr)
        return 1

    _, _, sim_fail = run_job_batch(
        "B-E_sim",
        sim_jobs,
        sim_bin,
        jobs_count,
        core_list,
        journal_path,
        repo_commit,
        ns3_ver,
    )

    summary_csv = out_dir / "results" / "campaign_summary.csv"
    n_rows = merge_summary(sim_jobs, summary_csv)
    print(f"Merged {n_rows} rows into {summary_csv} (failed={sim_fail})", flush=True)
    return 0 if sim_fail == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
