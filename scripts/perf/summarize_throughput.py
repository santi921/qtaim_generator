"""Throughput of full-runner-parsl-alcf runs, one result tree per jobs-per-node x threads mix.

usage: summarize_throughput.py TREE [TREE ...]   (each TREE holds a throughput.json from
throughput_*.slurm, the job folders, and rss.log from the memory sampler)

Per tree: folders completed, wall time of the run, jobs per hour over the run and over its
steady state (the 10th to 90th percentile of completion times, which leaves out the start-up
and the tail of the last long jobs), the median and p90 seconds per job, core-seconds per job
(seconds x threads per job), and peak memory: the largest worker RSS, with the processes it
started (orca_2mkl, Multiwfn) counted to it, and the largest sum over the node, from rss.log.
Only completions logged during this run count (gbw_analysis.log is appended to by every run).
Also the mean seconds per job of each timings.json entry of 1 s or more; and for a GPU-route
run (throughput_nersc_gpu.slurm): the mean utilisation of the GPUs over the steady state and
the largest memory in use on one GPU, from gpu.log, the device memory per process, from
gpu_apps.log, and the jobs in which a device call fell back to the numba route for lack of
device memory (provenance.json).
"""

import json
import os
import re
import sys
from datetime import datetime

import numpy as np

DONE = re.compile(r"^(\S+ \S+) - INFO - Completed folder (.+) in ([0-9.]+) s$")


def rss_peaks(path):
    """Peak worker and node RSS from rss.log: lines "epoch pid ppid kB command" (or the older
    "epoch pid kB" of python processes only). Each process counts to its nearest python
    ancestor, itself if it is one, so a worker includes the programs it runs."""
    snaps = {}
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) == 3:
                snaps.setdefault(p[0], []).append((p[1], None, int(p[2]), "python"))
            elif len(p) >= 5:
                snaps.setdefault(p[0], []).append((p[1], p[2], int(p[3]), p[4]))
    worker, node = {}, 0
    for procs in snaps.values():
        parent = {pid: ppid for pid, ppid, _, _ in procs}
        is_py = {pid for pid, _, _, comm in procs if "python" in comm}
        totals = {}
        for pid, _, kb, _ in procs:
            owner, seen = pid, set()
            while owner is not None and owner not in is_py and owner not in seen:
                seen.add(owner)
                owner = parent.get(owner)
            if owner in is_py:
                totals[owner] = totals.get(owner, 0) + kb
        for pid, kb in totals.items():
            worker[pid] = max(worker.get(pid, 0), kb)
        node = max(node, sum(kb for _, _, kb, _ in procs))
    if not worker:
        return {}
    return {"max_worker_rss_gb": round(max(worker.values()) / 2**20, 2), "max_node_rss_gb": round(node / 2**20, 1)}


def gpu_stats(path, lo, hi):
    """From gpu.log (lines "epoch index percent MiB"): utilisation averaged over the GPUs and
    the samples between lo and hi, and the largest memory in use on one GPU over the run."""
    util, mem = [], 0.0
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) != 4:
                continue
            mem = max(mem, float(p[3]))
            if lo <= float(p[0]) <= hi:
                util.append(float(p[2]))
    return {"gpu_util_steady_pct": round(float(np.mean(util)), 1) if util else None,
            "gpu_mem_peak_gb": round(mem / 1024, 2)}


def gpu_process_stats(path, lo, hi):
    """From gpu_apps.log (lines "epoch pid MiB"): the device memory one process holds, as the
    mean over the processes and samples between lo and hi and the largest over the run."""
    held, peak = [], 0.0
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) != 3:
                continue
            peak = max(peak, float(p[2]))
            if lo <= float(p[0]) <= hi:
                held.append(float(p[2]))
    return {"gpu_process_mem_mean_gb": round(float(np.mean(held)) / 1024, 2) if held else None,
            "gpu_process_mem_peak_gb": round(peak / 1024, 2)}


def job_stats(folders):
    """Mean seconds per job of every timings.json entry (those of 1 s or more), and the jobs
    in which a device call of an engine fell back to the numba route (provenance.json,
    engines.<engine>.device.out_of_memory; the QTAIM engine's record is in qtaim.json,
    _meta.qtaim_engine.device). The results sit in the job folder or, after --move_results,
    in its generator/ folder."""
    sums, n, fell_back, calls = {}, 0, 0, {}
    for dp in folders:
        for base in (os.path.join(dp, "generator"), dp):
            if os.path.exists(os.path.join(base, "timings.json")):
                break
        try:
            with open(os.path.join(base, "timings.json")) as f:
                timings = json.load(f)
        except (OSError, ValueError):
            continue
        n += 1
        for k, v in timings.items():
            if isinstance(v, (int, float)):
                sums[k] = sums.get(k, 0.0) + v
        devices = []
        try:
            with open(os.path.join(base, "provenance.json")) as f:
                engines = json.load(f).get("engines") or {}
            devices += [e.get("device") for e in engines.values() if isinstance(e, dict)]
        except (OSError, ValueError, AttributeError):
            pass
        try:
            with open(os.path.join(base, "qtaim.json")) as f:
                meta = json.load(f).get("_meta") or {}
            devices.append((meta.get("qtaim_engine") or {}).get("device"))
        except (OSError, ValueError, AttributeError):
            pass
        names = {c for d in devices for c in (d or {}).get("out_of_memory") or []}
        fell_back += bool(names)
        for c in names:
            calls[c] = calls.get(c, 0) + 1
    out = {f"mean_s_{k}": round(v / n, 1) for k, v in sorted(sums.items(), key=lambda kv: -kv[1]) if v / n >= 1.0}
    if fell_back:
        out["jobs_with_device_fallback"] = fell_back
        out["fallback_calls"] = ",".join(f"{c}:{k}" for c, k in sorted(calls.items()))
    return out


def tree_stats(tree):
    with open(os.path.join(tree, "throughput.json")) as f:
        run = json.load(f)
    ends, elapsed, folders = [], [], []
    for dp, _, files in os.walk(tree):
        if "gbw_analysis.log" not in files:
            continue
        folders.append(dp)
        with open(os.path.join(dp, "gbw_analysis.log"), errors="replace") as f:
            for line in f:
                m = DONE.match(line.strip())
                if m:
                    t = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S,%f").timestamp()
                    if run["start"] - 1 <= t <= run["end"] + 1:
                        ends.append(t)
                        elapsed.append(float(m.group(3)))
    out = {"tree": os.path.basename(os.path.normpath(tree)), "workers": run["n_par"], "threads": run["threads"],
           "listed": run["listed"], "done": len(ends), "wall_s": round(run["end"] - run["start"], 1)}
    if ends:
        ends = np.sort(np.array(ends))
        el = np.array(elapsed)
        lo, hi = np.percentile(ends, [10, 90])
        steady = ((ends >= lo) & (ends <= hi)).sum()
        out.update({
            "jobs_per_hour": round(3600 * len(ends) / max(run["end"] - run["start"], 1e-9), 1),
            "jobs_per_hour_steady": round(3600 * steady / max(hi - lo, 1e-9), 1) if hi > lo else None,
            "median_s": round(float(np.median(el)), 1), "p90_s": round(float(np.percentile(el, 90)), 1),
            "core_s_per_job_median": round(float(np.median(el)) * run["threads"], 1),
            "core_s_per_job_mean": round(float(el.mean()) * run["threads"], 1),
        })
    rss = os.path.join(tree, "rss.log")
    if os.path.exists(rss):
        out.update(rss_peaks(rss))
    gpu = os.path.join(tree, "gpu.log")
    if os.path.exists(gpu):
        window = (lo, hi) if len(ends) else (run["start"], run["end"])
        out.update(gpu_stats(gpu, *window))
        apps = os.path.join(tree, "gpu_apps.log")
        if os.path.exists(apps) and os.path.getsize(apps):
            out.update(gpu_process_stats(apps, *window))
    out.update(job_stats(folders))
    return out


if __name__ == "__main__":
    rows = [tree_stats(t) for t in sys.argv[1:]]
    keys = list(dict.fromkeys(k for r in rows for k in r))
    print(" | ".join(keys))
    print(" | ".join("---" for _ in keys))
    for r in rows:
        print(" | ".join(str(r.get(k, "")) for k in keys))
