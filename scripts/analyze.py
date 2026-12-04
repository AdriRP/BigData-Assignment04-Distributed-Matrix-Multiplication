"""Summary tables and figures.

Reads results/times.csv, worker_steps.csv, runs.csv and memory.csv (measured
samples only) and writes results/summary.csv, results/summary.md and the
figures in figures/.

Times are per multiplication. The central value of every configuration is the
median of its measured samples, its spread the interquartile range (IQR).
Speedup S = T_seq / T and efficiency E = S / cores use medians, where T_seq is
the sequential blocked baseline (in a container) of the same size and cores is
the number of virtual cores the configuration may use (p for the parallel
method, workers x threads per worker for the distributed one; the driver's
virtual CPUs are not counted).
"""
import matplotlib.pyplot as plt
import pandas as pd

from common import CONFIG, FIGURES, RESULTS

SIZE_COLORS = ["#86b6ef", "#5598e7", "#2a78d6", "#104281"]   # ordinal blue ramp, one step per size
SIZE_MARKERS = ["o", "s", "^", "D"]
PHASE_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # categorical slots 1-4, fixed order
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
KEYS = ["method", "workers", "threads_per_worker", "cores", "n"]
SERIES = CONFIG["distributed_configs"]


def style(ax):
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c3c2b7")
    ax.tick_params(colors=MUTED, which="both")


def log2_axis(ax, values, label):
    ax.set_xscale("log", base=2)
    ax.set_xticks(values, [str(v) for v in values], fontsize=8)
    ax.minorticks_off()
    ax.set_xlabel(label)


def summarise(times):
    meas = times[times.kind == "measured"].copy()
    for c in ("distribute", "compute", "collect"):
        meas[f"{c}_s"] = meas[f"{c}_ns"] / 1e9
    g = meas.groupby(KEYS)
    s = pd.DataFrame({"samples": g.size(), "median_s": g.time_per_mult_s.median(),
                      "q1_s": g.time_per_mult_s.quantile(0.25), "q3_s": g.time_per_mult_s.quantile(0.75),
                      "min_s": g.time_per_mult_s.min(), "max_s": g.time_per_mult_s.max(),
                      "distribute_s": g.distribute_s.median(), "compute_s": g.compute_s.median(),
                      "collect_s": g.collect_s.median(), "driver_tx_bytes": g.driver_tx_bytes.median(),
                      "driver_rx_bytes": g.driver_rx_bytes.median()}).reset_index()
    s["iqr_s"] = s.q3_s - s.q1_s
    s["rel_iqr_pct"] = 100 * s.iqr_s / s.median_s
    seq = s[s.method == "seq"].set_index("n").median_s
    s["t_seq_s"] = s.n.map(seq)
    s["speedup"] = s.t_seq_s / s.median_s
    s["efficiency"] = s.speedup / s.cores
    return s


def critical_steps(steps):
    """Per configuration: medians over samples of the steps of the slowest worker of each sample."""
    m = steps[steps.kind == "measured"].copy()
    cols = ["read_A_ns", "read_B_ns", "kernel_ns", "write_C_ns"]
    m["total_ns"] = m[cols].sum(axis=1)
    idx = m.groupby(["workers", "threads_per_worker", "n", "rep"]).total_ns.idxmax()
    crit = m.loc[idx]
    out = crit.groupby(["workers", "threads_per_worker", "n"])[cols + ["total_ns"]].median() / 1e9
    out.columns = [c.replace("_ns", "_s") for c in out.columns]
    k = m.groupby(["workers", "threads_per_worker", "n", "rep"]).kernel_ns
    imb = (k.max() / k.min()).groupby(["workers", "threads_per_worker", "n"]).median()
    out["kernel_max_over_min"] = imb
    rx = m.groupby(["workers", "threads_per_worker", "n", "rep"]).rx_bytes.sum()
    out["workers_rx_bytes_sum"] = rx.groupby(["workers", "threads_per_worker", "n"]).median()
    return out.reset_index()


def memory_table(mem):
    rows = []
    for (method, w, t, n), d in mem.groupby(["method", "workers", "threads_per_worker", "n"]):
        wk, dr = d[d.role == "worker"], d[d.role != "worker"]
        row = {"method": method, "workers": w, "threads_per_worker": t, "n": n,
               "process_or_driver_mb": dr.vmhwm_bytes.max() / 1e6}
        if method == "dist":
            row |= {"worker_max_mb": wk.vmhwm_bytes.max() / 1e6, "worker_min_mb": wk.vmhwm_bytes.min() / 1e6,
                    "workers_sum_mb": wk.vmhwm_bytes.sum() / 1e6,
                    "total_mb": (wk.vmhwm_bytes.sum() + dr.vmhwm_bytes.sum()) / 1e6,
                    "worker_jvm_threads": int(wk.jvm_live_threads.max()),
                    "join_ms_max": wk.join_ms.max(), "prewarm_ms_max": wk.prewarm_ms.max()}
        else:
            row["total_mb"] = row["process_or_driver_mb"]
        rows.append(row)
    return pd.DataFrame(rows)


def dist_series(s, name):
    pairs = SERIES[name]
    d = s[s.method == "dist"]
    return pd.concat([d[(d.workers == w) & (d.threads_per_worker == t)] for w, t in pairs])


def fig_strong_scaling(s):
    """Speedup and efficiency against cores: distributed (1 core per worker) vs parallel (one process)."""
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 4.4))
    dist = dist_series(s, "one_core_per_worker")
    par = s[s.method == "par"]
    cores = sorted(par.cores.unique())
    for n, color, marker in zip(CONFIG["sizes"], SIZE_COLORS, SIZE_MARKERS):
        for d, ls, face, label in ((dist, "-", color, f"n = {n:,}, distributed"),
                                   (par, "--", "white", f"n = {n:,}, parallel (one process)")):
            x = d[d.n == n].sort_values("cores")
            ax[0].plot(x.cores, x.speedup, color=color, marker=marker, linestyle=ls, markerfacecolor=face,
                       linewidth=2, markersize=6, label=label)
            ax[1].plot(x.cores, x.efficiency, color=color, marker=marker, linestyle=ls, markerfacecolor=face,
                       linewidth=2, markersize=6)
    ax[0].plot(cores, cores, color=MUTED, linestyle=":", linewidth=1.2, label="ideal S = cores")
    ax[0].set_yscale("log", base=2)
    ax[0].set_yticks([0.125, 0.25, 0.5, 1, 2, 4, 8, 16], ["1/8", "1/4", "1/2", "1", "2", "4", "8", "16"])
    ax[0].set_ylabel("Speedup S = T_seq / T (medians)")
    ax[1].axhline(1, color=MUTED, linestyle=":", linewidth=1.2)
    ax[1].set_ylim(0, 1.15)
    ax[1].set_ylabel("Efficiency E = S / cores")
    for x in ax:
        log2_axis(x, cores, "Cores (distributed: workers with 1 core each; parallel: threads)")
        style(x)
    handles, labels = ax[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8.5, loc="lower center", ncol=3, handlelength=3.5)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    fig.savefig(FIGURES / "strong_scaling.png", dpi=200)
    plt.close(fig)


def stacked(ax, x, parts, colors, labels, width=0.62):
    bottom = None
    for col, color, label in zip(parts, colors, labels):
        vals = col.values
        ax.bar(x, vals, width, bottom=bottom, color=color, label=label, edgecolor="white", linewidth=1)
        bottom = vals if bottom is None else bottom + vals


def fig_phases(s, crit):
    """End-to-end phases and the steps of the slowest worker, 1 core per worker, largest size."""
    n = max(CONFIG["sizes"])
    pairs = SERIES["one_core_per_worker"]
    d = dist_series(s, "one_core_per_worker").set_index("workers").loc[[w for w, _ in pairs]]
    d = d[d.n == n]
    c = crit[(crit.n == n) & (crit.threads_per_worker == 1)].set_index("workers").loc[d.index]
    x = range(len(d))
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 4.3))
    stacked(ax[0], x, [d.distribute_s, d.compute_s, d.collect_s], PHASE_COLORS[:3],
            ["distribute A and B", "compute (all workers)", "collect C"])
    ax[0].set_ylabel(f"Time (s), median, n = {n:,}")
    ax[0].set_title("Driver: end-to-end time by phase", fontsize=10, color=INK, loc="left")
    stacked(ax[1], x, [c.read_A_s, c.read_B_s, c.kernel_s, c.write_C_s], PHASE_COLORS,
            ["read band of A", "read all of B", "kernel", "write band of C"])
    ax[1].set_title("Compute phase: slowest worker by step", fontsize=10, color=INK, loc="left")
    ax[1].set_ylabel(f"Time (s), median, n = {n:,}")
    for a in ax:
        a.set_xticks(list(x), [str(w) for w in d.index])
        a.set_xlabel("Workers (1 core each)")
        a.legend(frameon=False, fontsize=8.5, loc="upper right")
        style(a)
    fig.tight_layout()
    fig.savefig(FIGURES / "phases.png", dpi=200)
    plt.close(fig)


def fig_sixteen(s):
    """Sixteen cores split into w workers of 16/w threads, against the parallel method with 16 threads."""
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    d = dist_series(s, "sixteen_cores")
    workers = [w for w, _ in SERIES["sixteen_cores"]]
    for n, color, marker in zip(CONFIG["sizes"], SIZE_COLORS, SIZE_MARKERS):
        x = d[d.n == n].sort_values("workers")
        ax.errorbar(x.workers, x.median_s, yerr=[x.median_s - x.q1_s, x.q3_s - x.median_s], color=color,
                    marker=marker, linewidth=2, markersize=6, capsize=3, label=f"n = {n:,}")
        p16 = s[(s.method == "par") & (s.cores == 16) & (s.n == n)].median_s.iloc[0]
        ax.axhline(p16, color=color, linestyle=":", linewidth=1.2)
    ax.set_yscale("log")
    ax.set_ylabel("Time per multiplication (s), median (bars: IQR)")
    log2_axis(ax, workers, "Workers (16 cores in total: 16 / workers threads each)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4,
              title="solid: distributed; dotted: parallel method, one process, 16 threads", title_fontsize=8)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIGURES / "sixteen_cores.png", dpi=200)
    plt.close(fig)


def fig_memory(memt):
    """Peak resident memory (VmHWM) per worker and in total, 1 core per worker."""
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 4.2))
    pairs = SERIES["one_core_per_worker"]
    workers = [w for w, _ in pairs]
    d = memt[(memt.method == "dist") & (memt.threads_per_worker == 1)]
    for n, color, marker in zip(CONFIG["sizes"], SIZE_COLORS, SIZE_MARKERS):
        x = d[d.n == n].sort_values("workers")
        ax[0].plot(x.workers, x.worker_max_mb, color=color, marker=marker, linewidth=2, markersize=6,
                   label=f"n = {n:,}")
        ax[1].plot(x.workers, x.total_mb, color=color, marker=marker, linewidth=2, markersize=6, label=f"n = {n:,}")
        seq = memt[(memt.method == "seq") & (memt.n == n)].total_mb.iloc[0]
        ax[1].axhline(seq, color=color, linestyle=":", linewidth=1.2)
    ax[0].set_ylabel("Largest worker peak resident memory (MB)")
    ax[1].set_ylabel("Workers + driver, peak resident memory (MB)")
    ax[1].text(0.02, 0.97, "dotted: sequential baseline (one process)", transform=ax[1].transAxes, fontsize=8,
               color=MUTED, va="top")
    ticks = [50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000]
    for a in ax:
        a.set_yscale("log")
        lo, hi = a.get_ylim()
        shown = [t for t in ticks if lo <= t <= hi]
        a.set_yticks(shown, [f"{t:,}" for t in shown])
        a.minorticks_off()
        log2_axis(a, workers, "Workers (1 core each)")
        style(a)
    ax[0].legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGURES / "memory.png", dpi=200)
    plt.close(fig)


def md_table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(str(x) for x in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def fmt(x, nd=4):
    return f"{x:.{nd}g}"


def main():
    FIGURES.mkdir(exist_ok=True)
    times = pd.read_csv(RESULTS / "times.csv")
    steps = pd.read_csv(RESULTS / "worker_steps.csv")
    runs = pd.read_csv(RESULTS / "runs.csv")
    mem = pd.read_csv(RESULTS / "memory.csv")

    s = summarise(times)
    s = s.merge(runs[KEYS + ["status", "cluster_startup_s"]], on=KEYS, how="left")
    crit = critical_steps(steps)
    memt = memory_table(mem)
    s.to_csv(RESULTS / "summary.csv", index=False)
    crit.to_csv(RESULTS / "worker_steps_summary.csv", index=False)
    memt.to_csv(RESULTS / "memory_summary.csv", index=False)

    fig_strong_scaling(s)
    fig_phases(s, crit)
    fig_sixteen(s)
    fig_memory(memt)

    out = ["# Assignment 4 summary", "",
           "Median of the measured samples (s per multiplication); S = T_seq / T, E = S / cores.", ""]
    out += ["## Single-process methods (one container)", ""]
    rows = []
    for n in CONFIG["sizes"]:
        row = {"n": n}
        b = s[(s.method == "basic") & (s.n == n)]
        row["basic (s)"] = fmt(b.median_s.iloc[0]) if not b.empty else "-"
        row["seq (s)"] = fmt(s[(s.method == "seq") & (s.n == n)].median_s.iloc[0])
        for p in CONFIG["parallel_threads"]:
            d = s[(s.method == "par") & (s.cores == p) & (s.n == n)].iloc[0]
            row[f"par p={p}"] = f"{fmt(d.median_s)} (S={d.speedup:.2f})"
        rows.append(row)
    out += [md_table(pd.DataFrame(rows)), ""]
    for name in SERIES:
        out += [f"## Distributed, series {name}", ""]
        d = dist_series(s, name)
        rows = []
        for r in d.sort_values(["n", "workers"]).itertuples():
            c = crit[(crit.workers == r.workers) & (crit.threads_per_worker == r.threads_per_worker)
                     & (crit.n == r.n)].iloc[0]
            rows.append({"n": r.n, "w x t": f"{r.workers} x {r.threads_per_worker}", "total (s)": fmt(r.median_s),
                         "IQR %": f"{r.rel_iqr_pct:.1f}", "S": f"{r.speedup:.2f}", "E": f"{r.efficiency:.2f}",
                         "distribute": fmt(r.distribute_s, 3), "compute": fmt(r.compute_s, 3),
                         "collect": fmt(r.collect_s, 3), "slowest: read A": fmt(c.read_A_s, 3),
                         "read B": fmt(c.read_B_s, 3), "kernel": fmt(c.kernel_s, 3), "write C": fmt(c.write_C_s, 3),
                         "kernel max/min": f"{c.kernel_max_over_min:.2f}",
                         "startup (s)": f"{r.cluster_startup_s:.1f}"})
        out += [md_table(pd.DataFrame(rows)), ""]
    out += ["## Network bytes per multiplication (median), relative to the model", "",
            "distribute: driver sent / 16n^2; collect: driver received / 8n^2; compute: sum of the workers' "
            "received bytes / ((w - 1) 8n^2), the part of B each worker reads from the others.", ""]
    rows = []
    d = s[s.method == "dist"].merge(crit, on=["workers", "threads_per_worker", "n"])
    for r in d.sort_values(["n", "threads_per_worker", "workers"]).itertuples():
        n2 = r.n * r.n
        rows.append({"n": r.n, "w x t": f"{r.workers} x {r.threads_per_worker}",
                     "driver sent (MB)": f"{r.driver_tx_bytes / 1e6:.1f}",
                     "/16n^2": f"{r.driver_tx_bytes / (16 * n2):.3f}",
                     "driver received (MB)": f"{r.driver_rx_bytes / 1e6:.1f}",
                     "/8n^2": f"{r.driver_rx_bytes / (8 * n2):.3f}",
                     "workers received in compute (MB)": f"{r.workers_rx_bytes_sum / 1e6:.1f}",
                     "/(w-1)8n^2": (f"{r.workers_rx_bytes_sum / ((r.workers - 1) * 8 * n2):.3f}"
                                    if r.workers > 1 else "-")})
    out += [md_table(pd.DataFrame(rows)), ""]
    out += ["## Peak resident memory (VmHWM, MB)", ""]
    mm = memt.copy()
    for c in mm.columns:
        if c.endswith("_mb"):
            mm[c] = mm[c].round(0)
    out += [md_table(mm.sort_values(["n", "method", "threads_per_worker", "workers"])), ""]
    out += ["## Variability: largest relative IQR (%) per method", ""]
    out += [md_table(s.groupby("method").rel_iqr_pct.max().round(2).reset_index()), ""]
    (RESULTS / "summary.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
