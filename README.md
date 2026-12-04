# Individual Assignment 4 — Distributed Matrix Multiplication

**Author:** Adrián Rodríguez Pérez · Big Data, Grado en Ciencia e Ingeniería de Datos (ULPGC), 2026-2027

Research question: *How does a distributed matrix multiplication scale with the number of workers, and how much of
its time is computation, data transfer and framework overhead?*

This repository contains the report, the code, configuration, raw measurements, analysis scripts and figures of the
study, in Java (computation, Hazelcast) and Python (automation and analysis). Run every command below from the
folder that contains `config.json` and `scripts/` (the repository root).

**Environment label: local execution.** Every worker is a separate Java process in its own Docker container, but all
containers run on one physical machine (a 16-core laptop). The study measures framework and process overhead; it
does not measure inter-machine network performance or multi-machine memory capacity.

## Methods in brief

All methods compute C = A·B for square n × n matrices of 64-bit floating-point numbers (`double`), stored as one
Java array per row, and add the products of each entry in the same order, so all results are bit-identical.

- **`basic`:** the i-j-k triple loop of Assignment 1.
- **`seq`:** the blocked method of Assignments 2 and 3 (i-k-j loops over 256 × 256 tiles), unchanged.
- **`par` (p threads):** the parallel method of Assignment 3: the rows of C are split into p bands, one per thread
  of a fixed pool.
- **`dist` (w workers × t threads):** distributed with Hazelcast.
  - A **worker** is one Hazelcast cluster member: one JVM process in its own container. The **driver** is a
    Hazelcast client in another container; it stores no data and computes nothing.
  - **Partitioning:** the rows of A, B and C are split into w bands of contiguous rows, and each band into chunks of
    at most 128 rows. Every chunk is one entry of a distributed map (`A`, `B`, `C`). Its key implements
    `PartitionAware`, with a partition key that worker b owns, so band b of every matrix is stored on worker b.
    Map backups are disabled.
  - **Placement of computation:** the driver sends one task to each worker (`IExecutorService.submitToMember`). The
    task reads its band of A (local) and all of B (its own band locally, the rest from the other workers), computes
    its band of C with the blocked kernel on a pool of t threads, and writes the band into map `C` (local).
  - **Collection:** the driver reads every chunk of C.

## Reused material

From Assignment 3 (https://github.com/AdriRP/BigData-Assignment03-Parallel-Matrix-Multiplication):

- `DenseMethods.java`, unchanged.
- `ParallelBlocked.java`, with one method added: `multiplyRows`, which splits a band of m rows among the threads.
  `multiply` now calls it with m = n, which splits the rows exactly as before.
- `Bench.java`, with one mode added: `basic`, which runs the triple loop of Assignment 1
  (https://github.com/AdriRP/BigData-Assignment01-Matrix-Multiplication). The self-test also gains the distributed
  layout tests.
- The input generator and seed: for the four sizes of this study the input files are byte-identical to those of
  Assignment 3 (same SHA-256 hash, a fingerprint of the file contents).
- The correctness tolerance against NumPy.

## Contents

| Path | Content |
|---|---|
| [`Assignment04_Adrian_Rodriguez_Report.pdf`](Assignment04_Adrian_Rodriguez_Report.pdf) | The report |
| `README.md` | This file |
| `src/java/DenseMethods.java` | `ijk` (basic), `blocked` (sequential baseline), `blockedRows` (band kernel) |
| `src/java/ParallelBlocked.java` | Parallel method: thread pool, row bands |
| `src/java/Bench.java` | Harness of the single-process methods and self-test |
| `src/java/DistMember.java` | Worker: Hazelcast member configuration, thread pool, pre-warm |
| `src/java/DistDriver.java` | Driver: Hazelcast client, the three timed phases |
| `src/java/ComputeTask.java` | The task each worker runs, with its four timed steps |
| `src/java/Layout.java` | Bands and chunks, choice of partition keys, network counters |
| `src/java/ChunkKey.java`, `src/java/MatrixChunk.java` | Map key (`PartitionAware`) and value (rows of a matrix), both `DataSerializable` |
| `lib/hazelcast-5.7.0.jar` | Hazelcast 5.7.0, from Maven Central (`com.hazelcast:hazelcast:5.7.0`) |
| `config.json` | Sizes, configurations, warm-ups, repetitions, limits, block and chunk sizes, image, JVM options, memory limits, CPUs of the driver |
| `requirements.txt` | Python dependencies with exact versions |
| `scripts/common.py` | Shared paths, configuration, CPU sets and the `docker run` command |
| `scripts/build.py` | Compiles the Java sources into `build/java/` |
| `scripts/gen_inputs.py` | Generates the input matrices in `data/inputs/` (see [Inputs](#inputs)) |
| `scripts/env_info.py` | Records hardware, Docker virtual machine, image and software versions |
| `scripts/run_benchmarks.py` | Starts the containers, runs every configuration, measures time, bytes and memory |
| `scripts/validate.py` | Correctness checks (see [Results files](#results-files)) |
| `scripts/analyze.py` | Summary tables and the figures in `figures/` |
| `scripts/run_all.py` | Runs build, inputs, environment, benchmarks, validation and analysis in order |
| `results/` | Raw and summarised measurements (see [Results files](#results-files)) |
| `figures/` | Figures of the report |

`build/` (compiled classes) and `data/` (inputs and outputs, 680 MB) are not included; the scripts regenerate them.

## Requirements (versions used)

- **OS:** Windows 11 with **Docker Desktop** (Docker Engine 29.9.2, WSL 2 backend, Linux containers). The Docker
  virtual machine had 32 virtual CPUs and 16.3 GB of memory; the largest configuration (16 workers, n = 4,000)
  used 14.8 GB in total. Docker Desktop must be running.
- **Docker image:** `eclipse-temurin:21-jre` (OpenJDK 21.0.13.1), pulled automatically by `docker run`; the image
  ID used is in `results/environment.json`.
- **Java on the host:** JDK 21 (`javac` on `PATH`), only to compile the sources. Every Java program runs inside a
  container.
- **Python:** CPython 3.12.0 and the packages in `requirements.txt` (NumPy 2.3.5, pandas 3.0.1, matplotlib
  3.10.8, psutil 7.2.2). NumPy only generates the inputs and validates results.
- Keep the files in a reasonably short path: Windows' 260-character path limit can stop Python from finding
  `scripts/common.py` in very deep folders.

## Build and run

```bash
pip install -r requirements.txt
python scripts/run_all.py
```

The benchmarks took about 50 minutes on the machine described in the report. The same steps, one by one:

```bash
python scripts/build.py
python scripts/gen_inputs.py
python scripts/env_info.py
python scripts/run_benchmarks.py
python scripts/validate.py
python scripts/analyze.py
```

`run_benchmarks.py --sizes 500 --warmups 1 --reps 2 --out-dir <folder>` runs a quick check that writes its CSV files
to another folder.

Every JVM runs in its own container on the Docker network `a4net` (created by the script). The repository root is
mounted read-only at `/app`, and `data/outputs` read-write at `/out`. The commands the script runs are, for worker
`i` of `w` with `t` threads (`<hz flags>` = the `hazelcast_jvm_flags` of `config.json`):

```bash
docker run --name w<i> --hostname w<i> --network a4net --cpuset-cpus <cpus> --memory 4g -e HZ_PHONE_HOME_ENABLED=false \
  -v <repo>:/app:ro -v <repo>/data/outputs:/out -d eclipse-temurin:21-jre \
  java -Xmx3g <hz flags> -cp /app/build/java:/app/lib/hazelcast-5.7.0.jar DistMember <i> <w> w0,w1,... <t> 256
```

then, once every worker has printed `READY`, the driver:

```bash
docker run --name driver --network a4net --cpuset-cpus 27,29,31 --memory 6g ... -i eclipse-temurin:21-jre \
  java -Xmx4g <hz flags> -cp ... DistDriver <n> /app/data/inputs/A_<n>.bin /app/data/inputs/B_<n>.bin 256 128 3 5 <w> w0,w1,... <out|-> --hold
```

and, for the single-process methods:

```bash
docker run --name bench --network a4net --cpuset-cpus <cpus> --memory 6g ... -i eclipse-temurin:21-jre \
  java -Xmx4g -cp ... Bench <basic|seq|par p> <n> <A> <B> 256 3 5 <batch> <out|-> --hold
```

`--hold` makes the process wait, after its last sample, until the script has read its peak memory. A fresh cluster
is started for every distributed configuration and size, and removed after it.

### CPU placement

The Docker virtual machine reports 16 virtual cores with two virtual CPUs each (2k and 2k + 1). Every JVM gets one
virtual CPU on each of its own virtual cores:

| Process | Virtual CPUs |
|---|---|
| `basic`, `seq` | 0 |
| `par` with p threads | 0, 2, …, 2(p − 1) |
| worker i with t threads | 2(i·t), 2(i·t + 1), …, 2(i·t + t − 1) |
| driver | 27, 29, 31 |

Windows schedules the virtual CPUs on the physical processors; their mapping to physical cores is not fixed.

## Inputs

The input matrices are not included because of their size and are regenerated with:

```bash
python scripts/gen_inputs.py
```

which writes `data/inputs/A_<n>.bin` and `data/inputs/B_<n>.bin` for every size in `config.json`. For each n, A
and B are drawn from NumPy's PCG64 generator seeded with `[2026, n]`, uniform in [−1, 1), and stored as raw
little-endian row-major `float64` (8n² bytes per file, no header). `results/inputs_manifest.csv` holds the SHA-256
hash of every input file; `gen_inputs.py` compares the regenerated files with it and prints whether they are
identical.

## Results files

| File | Content |
|---|---|
| `results/times.csv` | One row per timed sample: `method, workers, threads_per_worker, cores, n, batch, kind (warmup or measured), rep, time_ns, time_per_mult_s`; for `dist` also the three phases (`distribute_ns, compute_ns, collect_ns`) and the bytes the driver sent in the distribute phase and received in the collect phase; `checksum` is the sum of all entries of C |
| `results/worker_steps.csv` | One row per worker and distributed sample: `read_A_ns, read_B_ns, kernel_ns, write_C_ns` and the bytes the worker received and sent during its task |
| `results/runs.csv` | One row per configuration and size: CPUs, status, cluster start-up time, SHA-256 of the result, wall time |
| `results/memory.csv` | One row per process: peak resident memory (`VmHWM` of the JVM, from `/proc/1/status`), the container's `memory.peak`, live JVM threads, and for workers the pre-warm and join times |
| `results/benchmark_log.txt` | Console log of the benchmark run |
| `results/summary.csv`, `results/summary.md` | Median, quartiles, interquartile range (IQR), phases, speedup S = T_seq / T and efficiency E = S / cores of every configuration; tables of the report |
| `results/worker_steps_summary.csv` | Steps of the slowest worker (median over samples), kernel imbalance, total bytes received by the workers |
| `results/memory_summary.csv` | Memory per worker, driver and in total |
| `results/validation.csv` | Result of every correctness check (203, all pass) |
| `results/environment.json` | CPU, topology, RAM, OS, Docker virtual machine, image, Java and Hazelcast versions, JVM options, placement |
| `results/inputs_manifest.csv` | Generator, seed and SHA-256 hash of every input file |
