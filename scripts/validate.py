"""Correctness checks. Writes results/validation.csv.

1. The Java self-test, run in a container of the study image: known products,
   identity, zero, sizes that are not a multiple of the block size or of the
   thread count, a reused pool, and the distributed layout without the cluster
   (every band computed from its band of A alone, chunks assembled; every row
   exactly once and bit-identical to the basic triple loop).
2. The outputs of the sequential baseline and of the distributed method with
   16 workers, at every size, against NumPy's matrix product with the
   rounding-error tolerance of Assignments 1 to 3:
   |C - C_ref| <= 2 gamma_n (|A||B|),  gamma_n = n u / (1 - n u),  u = 2^-53.
3. Every configuration produced a result bit-identical to the sequential
   baseline at the same size (same SHA-256 of the raw bits of C).
4. Identical checksum in every timed sample of a configuration.
5. Distributed runs: one step record per worker in every sample, and the
   driver sent at least the 16 n^2 bytes of A and B in the distribute phase
   and received at least the 8 n^2 bytes of C in the collect phase (the data
   did cross the containers' network interfaces).
"""
import csv
import subprocess
from collections import defaultdict

import numpy as np

from common import CLASSPATH, CONFIG, OUTPUTS, RESULTS, input_paths, mounts, output_path

U = 2.0 ** -53


def load(path, n):
    return np.fromfile(path, dtype="<f8").reshape(n, n)


def main():
    rows = []

    def add(check, config, detail, ok):
        rows.append({"check": check, "configuration": config, "detail": detail, "result": "PASS" if ok else "FAIL"})
        print(f"{'PASS' if ok else 'FAIL'}  {check}  {config}  {detail}")

    p = subprocess.run(["docker", "run", "--rm", *mounts(), CONFIG["image"], "java", "-cp", CLASSPATH, "Bench",
                        "--selftest"], capture_output=True, text=True)
    lines = [l for l in p.stdout.splitlines() if l.startswith(("PASS", "FAIL"))]
    add("Java self-test (container)", "all", f"{sum(l.startswith('PASS') for l in lines)}/{len(lines)} cases",
        p.returncode == 0 and "SELFTEST OK" in p.stdout)

    for n in CONFIG["sizes"]:
        pa, pb = input_paths(n)
        a, b = load(pa, n), load(pb, n)
        gamma = n * U / (1 - n * U)
        bound = 2 * gamma * (np.abs(a) @ np.abs(b))
        ref = a @ b
        for label, path in (("seq", output_path(n)), ("dist w=16 t=1", OUTPUTS / f"C_dist_{n}.bin")):
            if not path.exists():
                add("vs NumPy within rounding tolerance", f"{label} n={n}", "output missing", False)
                continue
            err = np.abs(load(path, n) - ref)
            add("vs NumPy within rounding tolerance", f"{label} n={n}",
                f"max|err|={err.max():.3e}, max err/tol={(err / bound).max():.3e}", bool((err <= bound).all()))

    with open(RESULTS / "runs.csv", encoding="utf-8") as f:
        runs = [r for r in csv.DictReader(f) if r["status"] == "ok"]
    ref = {r["n"]: r["result_sha256"] for r in runs if r["method"] == "seq"}
    for r in runs:
        if r["method"] != "seq":
            add("bit-identical to the sequential baseline",
                f"{r['method']} w={r['workers']} t={r['threads_per_worker']} n={r['n']}", "same SHA-256 of C",
                r["result_sha256"] == ref.get(r["n"]))

    checksums = defaultdict(set)
    samples = defaultdict(list)
    with open(RESULTS / "times.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = (r["method"], int(r["workers"]), int(r["threads_per_worker"]), int(r["n"]))
            checksums[key].add(r["checksum"])
            if r["method"] == "dist":
                samples[key].append(r)
    for key in sorted(checksums):
        add("identical checksum in every sample", f"{key[0]} w={key[1]} t={key[2]} n={key[3]}", "",
            len(checksums[key]) == 1)

    steps = defaultdict(int)
    with open(RESULTS / "worker_steps.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            steps[(int(r["workers"]), int(r["threads_per_worker"]), int(r["n"]), r["kind"], r["rep"])] += 1
    for key in sorted(samples):
        _, w, t, n = key
        complete = all(steps[(w, t, n, s["kind"], s["rep"])] == w for s in samples[key])
        sent = min(int(s["driver_tx_bytes"]) for s in samples[key])
        recv = min(int(s["driver_rx_bytes"]) for s in samples[key])
        add("one step record per worker and sample", f"dist w={w} t={t} n={n}", "", complete)
        add("driver traffic covers the matrices", f"dist w={w} t={t} n={n}",
            f"min sent {sent / (16 * n * n):.3f} x 16n^2, min received {recv / (8 * n * n):.3f} x 8n^2 bytes",
            sent >= 16 * n * n and recv >= 8 * n * n)

    with open(RESULTS / "validation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} checks, {sum(r['result'] != 'PASS' for r in rows)} failed")


if __name__ == "__main__":
    main()
