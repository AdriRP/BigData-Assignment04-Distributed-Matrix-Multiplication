"""Benchmark driver. Every JVM runs in its own Docker container on one machine.

Single-process methods (one container, Bench, as in Assignment 3):
  basic        the i-j-k triple loop of Assignment 1 (sizes in "basic_sizes")
  seq          the sequential blocked baseline of Assignments 2 and 3
  par, p       the parallel blocked method of Assignment 3 with p threads
The container may use p virtual CPUs (one per virtual core: 0, 2, ...).

Distributed method (Hazelcast): for each (workers w, kernel threads t per
worker) in "distributed_configs", a fresh cluster of w worker containers is
started for every size n (worker i uses the virtual CPUs of
common.worker_cpus(i, t)); then the driver container (DistDriver, virtual CPUs
"driver_cpus") runs the warm-up and measured repetitions; then the cluster is
removed.

Every process prints its timings, then "DONE", and waits (--hold) while this
script reads its peak memory (VmHWM of the Java process and memory.peak of the
container). A sample that produces no result within time_budget_per_run_s is
stopped and recorded as a timeout; larger sizes of the same configuration are
then recorded as not attempted.

Outputs (results/): times.csv (one row per timed sample), worker_steps.csv
(one row per worker and sample), runs.csv (one row per configuration and
size), memory.csv (one row per container), benchmark_log.txt (console).
"""
import argparse
import csv
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

from common import CONFIG, OUTPUTS, RESULTS, batch, container_inputs, docker_run, worker_cpus

LOAD_SLACK_S = 60      # extra time before the first result (JVM start, reading inputs, pre-warm)
STARTUP_LIMIT_S = 240  # cluster start-up limit
TIMES_HEADER = ["method", "workers", "threads_per_worker", "cores", "n", "batch", "kind", "rep", "time_ns",
                "time_per_mult_s", "distribute_ns", "compute_ns", "collect_ns", "checksum", "driver_tx_bytes",
                "driver_rx_bytes"]
STEPS_HEADER = ["workers", "threads_per_worker", "n", "kind", "rep", "worker", "read_A_ns", "read_B_ns", "kernel_ns",
                "write_C_ns", "rx_bytes", "tx_bytes"]
RUNS_HEADER = ["method", "workers", "threads_per_worker", "cores", "n", "cpus", "status", "warmups", "measured_runs",
               "cluster_startup_s", "result_sha256", "wall_s"]
MEM_HEADER = ["method", "workers", "threads_per_worker", "n", "role", "index", "process", "vmhwm_bytes",
              "cgroup_peak_bytes", "jvm_live_threads", "prewarm_ms", "join_ms"]


def log(*a):
    print(*a, flush=True)


def docker(*args):
    return subprocess.run(["docker", *args], capture_output=True, text=True, encoding="utf-8", errors="replace")


def memory(name):
    """(process name, VmHWM bytes of PID 1, cgroup memory.peak bytes) of a running container."""
    out = docker("exec", name, "sh", "-c", "grep -E '^(Name|VmHWM)' /proc/1/status; cat /sys/fs/cgroup/memory.peak")
    lines = out.stdout.split("\n")
    proc = hwm = peak = ""
    for line in lines:
        if line.startswith("Name:"):
            proc = line.split()[1]
        elif line.startswith("VmHWM:"):
            hwm = int(line.split()[1]) * 1024
        elif line.strip().isdigit():
            peak = int(line.strip())
    return proc, hwm, peak


def reader(stream, q):
    for line in stream:
        q.put(line.rstrip("\n"))
    q.put(None)


def run_held(cmd, name, budget):
    """Run a container that ends with DONE and --hold. Returns (T lines, P lines, info, memory, status, wall_s)."""
    docker("rm", "-f", name)
    start = time.perf_counter()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace", bufsize=1)
    q = queue.Queue()
    threading.Thread(target=reader, args=(proc.stdout, q), daemon=True).start()
    tl, pl, info, mem, status, first = [], [], {}, None, "ok", True
    while True:
        try:
            line = q.get(timeout=budget + (LOAD_SLACK_S if first else 0))
        except queue.Empty:
            status = f"timeout (> {budget} s per sample)"
            break
        if line is None:
            status = f"crashed (exit {proc.wait()})"
            break
        if line == "DONE":
            mem = memory(name)
            proc.stdin.write("\n")
            proc.stdin.flush()
            break
        parts = line.split(",")
        if parts[0] == "T":
            first = False
            tl.append(parts)
            log(f"    {'warmup' if parts[2] == 'W' else 'measured':8s} #{parts[3]}: {int(parts[4]) / 1e9:10.4f} s"
                + (f"  (distribute {int(parts[5]) / 1e9:.3f}, compute {int(parts[6]) / 1e9:.3f}, "
                   f"collect {int(parts[7]) / 1e9:.3f})" if parts[1] == "dist" else ""))
        elif parts[0] == "P":
            pl.append(parts)
        elif parts[0] == "I":
            info[parts[1]] = parts[2]
        elif not line.startswith(("WARNING", "Dec ", "Jan ", "Nov ", " --add", "java.")) and line.strip():
            log("     |", line)
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
    docker("rm", "-f", name)
    return tl, pl, info, mem, status, time.perf_counter() - start


def start_cluster(w, t):
    """Start w worker containers and wait until all print READY. Returns (status, startup_s, per-worker info)."""
    names = [f"w{i}" for i in range(w)]
    hosts = ",".join(names)
    docker("rm", "-f", *[f"w{i}" for i in range(16)])
    start = time.perf_counter()
    flags = CONFIG["worker_jvm_flags"] + CONFIG["hazelcast_jvm_flags"]
    for i, name in enumerate(names):
        cmd = docker_run(name, worker_cpus(i, t), CONFIG["worker_memory_limit"], flags, "DistMember",
                         [i, w, hosts, t, CONFIG["block_size"]], detach=True, hostname=name)
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            return f"worker start failed: {r.stderr.strip()}", None, {}
    infos = {}
    while time.perf_counter() - start < STARTUP_LIMIT_S:
        for name in names:
            if name not in infos:
                logs = docker("logs", name).stdout
                if "\nREADY" in "\n" + logs:
                    infos[name] = dict(l.split(",", 2)[1:] for l in logs.splitlines() if l.startswith("I,"))
        if len(infos) == w:
            return "ok", time.perf_counter() - start, infos
        time.sleep(0.2)
    return f"cluster start-up > {STARTUP_LIMIT_S} s", None, infos


def stop_cluster(w):
    docker("rm", "-f", *[f"w{i}" for i in range(w)])


def configurations():
    """(method, workers, threads_per_worker, n) in execution order."""
    for n in CONFIG["sizes"]:
        if n in CONFIG["basic_sizes"]:
            yield "basic", 1, 1, n
        yield "seq", 1, 1, n
        for p in CONFIG["parallel_threads"]:
            yield "par", 1, p, n
        seen = set()
        for series in CONFIG["distributed_configs"].values():
            for w, t in series:
                if (w, t) not in seen:
                    seen.add((w, t))
                    yield "dist", w, t, n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", nargs="*", type=int, help="override the sizes (quick checks only)")
    parser.add_argument("--warmups", type=int, default=CONFIG["warmups"])
    parser.add_argument("--reps", type=int, default=CONFIG["repetitions"])
    parser.add_argument("--out-dir", default=str(RESULTS), help="where to write the CSV files")
    args = parser.parse_args()
    if args.sizes:
        CONFIG["sizes"] = args.sizes
    out_dir = Path(args.out_dir)
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    docker("network", "create", CONFIG["network"])
    budget, wu, reps, bs = CONFIG["time_budget_per_run_s"], args.warmups, args.reps, CONFIG["block_size"]
    stopped = set()
    files = {k: open(out_dir / f"{k}.csv", "w", newline="", encoding="utf-8")
             for k in ["times", "worker_steps", "runs", "memory"]}
    wr = {k: csv.writer(f) for k, f in files.items()}
    wr["times"].writerow(TIMES_HEADER)
    wr["worker_steps"].writerow(STEPS_HEADER)
    wr["runs"].writerow(RUNS_HEADER)
    wr["memory"].writerow(MEM_HEADER)
    for method, w, t, n in configurations():
        cores = w * t
        key = (method, w, t)
        pa, pb = container_inputs(n)
        label = f"{method} w={w} t={t} n={n}"
        if key in stopped:
            wr["runs"].writerow([method, w, t, cores, n, "", "not attempted (smaller size timed out)", wu, 0, "", "",
                                 ""])
            continue
        startup, winfo = "", {}
        if method == "dist":
            cpus = " | ".join(" ".join(map(str, worker_cpus(i, t))) for i in range(w))
            log(f"{label}: starting {w} worker(s)")
            status, startup, winfo = start_cluster(w, t)
            if status != "ok":
                log("  ->", status)
                wr["runs"].writerow([method, w, t, cores, n, cpus, status, wu, 0, "", "", ""])
                stopped.add(key)
                stop_cluster(w)
                continue
            log(f"  cluster ready in {startup:.1f} s")
            out = f"/out/C_dist_{n}.bin" if (w, t) == (16, 1) else "-"
            cmd = docker_run("driver", CONFIG["driver_cpus"], CONFIG["driver_memory_limit"],
                             CONFIG["driver_jvm_flags"] + CONFIG["hazelcast_jvm_flags"], "DistDriver",
                             [n, pa, pb, bs, CONFIG["chunk_rows"], wu, reps, w, ",".join(f"w{i}" for i in range(w)),
                              out, "--hold"], interactive=True)
            tl, pl, info, mem, status, wall = run_held(cmd, "driver", budget)
            for i in range(w):
                m = memory(f"w{i}") if status == "ok" else ("", "", "")
                wi = winfo.get(f"w{i}", {})
                wr["memory"].writerow([method, w, t, n, "worker", i, m[0], m[1], m[2], wi.get("jvm_live_threads", ""),
                                       wi.get("prewarm_ms", ""), wi.get("join_ms", "")])
            stop_cluster(w)
            role = "driver"
        else:
            cpus_list = [0] if method in ("basic", "seq") else worker_cpus(0, t)
            cpus = " ".join(map(str, cpus_list))
            log(f"{label}: cpus {cpus}")
            mode = [method] if method != "par" else ["par", t]
            out = f"/out/C_seq_{n}.bin" if method == "seq" else "-"
            cmd = docker_run("bench", cpus_list, CONFIG["single_process_memory_limit"],
                             CONFIG["single_process_jvm_flags"], "Bench",
                             [*mode, n, pa, pb, bs, wu, reps, batch(n), out, "--hold"], interactive=True)
            tl, pl, info, mem, status, wall = run_held(cmd, "bench", budget)
            role = "process"
        if mem:
            wr["memory"].writerow([method, w, t, n, role, 0, mem[0], mem[1], mem[2],
                                   info.get("driver_jvm_live_threads", info.get("jvm_live_threads", "")), "", ""])
        b = batch(n) if method != "dist" else 1
        for p in tl:
            kind = "warmup" if p[2] == "W" else "measured"
            if p[1] == "dist":
                wr["times"].writerow([method, w, t, cores, n, b, kind, p[3], p[4], f"{int(p[4]) / 1e9:.9f}", p[5],
                                      p[6], p[7], p[8], p[9], p[10]])
            else:
                wr["times"].writerow([method, w, t, cores, n, b, kind, p[3], p[4], f"{int(p[4]) / 1e9 / b:.9f}",
                                      "", "", "", p[5], "", ""])
        for p in pl:
            wr["worker_steps"].writerow([w, t, n, "warmup" if p[1] == "W" else "measured", *p[2:]])
        measured = sum(p[2] == "M" for p in tl)
        wr["runs"].writerow([method, w, t, cores, n, cpus, status, wu, measured,
                             f"{startup:.2f}" if startup else "", info.get("result_sha256", ""), f"{wall:.2f}"])
        for f in files.values():
            f.flush()
        if status != "ok":
            log("  ->", status)
            stopped.add(key)
    for f in files.values():
        f.close()


if __name__ == "__main__":
    sys.exit(main())
