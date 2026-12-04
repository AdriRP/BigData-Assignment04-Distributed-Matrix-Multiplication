"""Shared paths, configuration and the Docker commands that run the Java programs."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
JAVA_CLASSES = BUILD / "java"
DATA = ROOT / "data"
INPUTS = DATA / "inputs"
OUTPUTS = DATA / "outputs"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

with open(ROOT / "config.json", encoding="utf-8") as f:
    CONFIG = json.load(f)

# inside every container the repository root is mounted read-only at /app and data/outputs read-write at /out
APP = "/app"
CLASSPATH = f"{APP}/build/java:{APP}/{CONFIG['hazelcast_jar']}"


def input_paths(n):
    return INPUTS / f"A_{n}.bin", INPUTS / f"B_{n}.bin"


def container_inputs(n):
    return f"{APP}/data/inputs/A_{n}.bin", f"{APP}/data/inputs/B_{n}.bin"


def output_path(n):
    """Output of the sequential baseline in a container, checked against NumPy."""
    return OUTPUTS / f"C_seq_{n}.bin"


def batch(n):
    """Multiplications per timed sample of the single-process methods (more than one only at n = 500)."""
    return CONFIG["batch"].get(str(n), 1)


def worker_cpus(index, threads):
    """Virtual CPUs of worker `index` with `threads` kernel threads.

    The Docker Desktop virtual machine has 16 virtual cores with two virtual
    CPUs each (2k and 2k + 1). Workers get one virtual CPU on each of their own
    cores: worker i uses cores i*t, ..., i*t + t - 1.
    """
    return [2 * (index * threads + j) for j in range(threads)]


def mounts():
    return ["-v", f"{ROOT}:{APP}:ro", "-v", f"{OUTPUTS}:/out"]


def docker_run(name, cpus, memory, jvm_flags, main, args, detach=False, interactive=False, hostname=None):
    """docker run command for one JVM in its own container on the study network."""
    cmd = ["docker", "run", "--name", name, "--network", CONFIG["network"], "--cpuset-cpus",
           ",".join(map(str, cpus)) if isinstance(cpus, list) else cpus, "--memory", memory,
           "-e", "HZ_PHONE_HOME_ENABLED=false", *mounts()]
    if hostname:
        cmd += ["--hostname", hostname]
    cmd += ["-d"] if detach else []
    cmd += ["-i"] if interactive else []
    return cmd + [CONFIG["image"], "java", *jvm_flags, "-cp", CLASSPATH, main, *map(str, args)]
