"""Record the hardware and software environment to results/environment.json."""
import json
import platform
import subprocess
import sys

import numpy
import psutil

from common import CONFIG, RESULTS, ROOT


def cpu_name():
    if sys.platform == "win32":
        import winreg
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return platform.processor()


def tool_output(cmd):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True)
        return (p.stdout + p.stderr).strip()
    except OSError as e:
        return f"unavailable: {e}"


def windows_cpu_details():
    """Cache sizes and core counts as reported by Windows (Win32_Processor)."""
    if sys.platform != "win32":
        return "not Windows"
    ps = ("Get-CimInstance Win32_Processor | Select-Object NumberOfCores,NumberOfLogicalProcessors,"
          "L2CacheSize,L3CacheSize,MaxClockSpeed | ConvertTo-Json")
    try:
        return json.loads(tool_output(["powershell", "-NoProfile", "-Command", ps]))
    except json.JSONDecodeError:
        return "unavailable"


def windows_topology():
    """Logical processors of each physical core and of each L3 cache (GetLogicalProcessorInformationEx)."""
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)

    def query(rel):
        size = wintypes.DWORD(0)
        k32.GetLogicalProcessorInformationEx(rel, None, ctypes.byref(size))
        buf = ctypes.create_string_buffer(size.value)
        if not k32.GetLogicalProcessorInformationEx(rel, buf, ctypes.byref(size)):
            raise ctypes.WinError(ctypes.get_last_error())
        out, off = [], 0
        while off < size.value:
            length = int.from_bytes(buf.raw[off + 4:off + 8], "little")
            out.append(buf.raw[off + 8:off + length])
            off += length
        return out

    def bits(mask):
        return [i for i in range(64) if mask >> i & 1]

    # PROCESSOR_RELATIONSHIP: the GROUP_AFFINITY mask starts at byte 24 of the body
    cores = [bits(int.from_bytes(b[24:32], "little")) for b in query(0)]
    # CACHE_RELATIONSHIP: Level at byte 0, CacheSize at 4, GROUP_AFFINITY mask at 32
    l3 = [{"size_mb": int.from_bytes(b[4:8], "little") // 2 ** 20, "logical_processors": bits(int.from_bytes(b[32:40], "little"))}
          for b in query(2) if b[0] == 3]
    return {"cores": cores, "l3_caches": l3}


def jar_version(path):
    import zipfile
    with zipfile.ZipFile(path) as z:
        manifest = z.read("META-INF/MANIFEST.MF").decode("utf-8")
    return [l.strip() for l in manifest.splitlines() if l.startswith(("Implementation-Version", "Bundle-Version"))]


def in_container(script):
    """Output of a shell script run in a fresh container of the study image."""
    return tool_output(["docker", "run", "--rm", CONFIG["image"], "sh", "-c", script])


def docker_environment():
    vm_topology = in_container(
        "for c in /sys/devices/system/cpu/cpu[0-9]*; do echo $(basename $c):$(cat $c/topology/thread_siblings_list); "
        "done | sort -V | tr '\\n' ' '")
    return {
        "docker": tool_output(["docker", "version", "--format",
                               "client {{.Client.Version}}, server {{.Server.Version}} ({{.Server.Os}}/{{.Server.Arch}})"]),
        "docker_vm (CPUs, memory bytes, kernel, OS)": tool_output(
            ["docker", "info", "--format", "{{.NCPU}} | {{.MemTotal}} | {{.KernelVersion}} | {{.OperatingSystem}}"]),
        "docker_cgroup_version": tool_output(["docker", "info", "--format", "{{.CgroupVersion}}"]),
        "image": CONFIG["image"],
        "image_id": tool_output(["docker", "image", "inspect", "--format", "{{.Id}}", CONFIG["image"]]),
        "vm_cpu_model": in_container("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2"),
        "vm_cores_and_siblings": in_container("grep -m1 'cpu cores' /proc/cpuinfo; grep -m1 siblings /proc/cpuinfo"),
        "vm_thread_siblings (virtual CPU: CPUs of its virtual core)": vm_topology,
        "container_java": in_container("java -version 2>&1"),
        "container_jvm_UseSuperWord_UseAVX": in_container(
            "java -XX:+PrintFlagsFinal -version 2>/dev/null | grep -E ' UseSuperWord | UseAVX '"),
        "hazelcast_jar": CONFIG["hazelcast_jar"],
        "hazelcast_version (jar manifest)": jar_version(ROOT / CONFIG["hazelcast_jar"]),
    }


def main():
    RESULTS.mkdir(exist_ok=True)
    env = {
        "cpu": cpu_name(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_processors": psutil.cpu_count(logical=True),
        "win32_processor (L2/L3 in KB, clock in MHz)": windows_cpu_details(),
        "topology": windows_topology() if sys.platform == "win32" else "not Windows",
        "ram_bytes": psutil.virtual_memory().total,
        "os": platform.platform(),
        "python": f"{platform.python_implementation()} {platform.python_version()}",
        "numpy (inputs/validation only)": numpy.__version__,
        "javac (host, compiles the sources)": tool_output(["javac", "-version"]),
        **docker_environment(),
        "worker_jvm_flags": " ".join(CONFIG["worker_jvm_flags"] + CONFIG["hazelcast_jvm_flags"]),
        "driver_jvm_flags": " ".join(CONFIG["driver_jvm_flags"] + CONFIG["hazelcast_jvm_flags"]),
        "single_process_jvm_flags": " ".join(CONFIG["single_process_jvm_flags"]),
        "placement": ("Each JVM runs in its own container. Single-process methods with p threads and worker i with t "
                      "threads are limited (docker --cpuset-cpus) to one virtual CPU on each of their own virtual "
                      "cores (common.worker_cpus); the driver to virtual CPUs " + CONFIG["driver_cpus"] +
                      ". Virtual CPUs are scheduled on the host by Windows/Hyper-V: the mapping to physical cores "
                      "is not fixed."),
        "kernel_threads": ("basic, seq: 1 (main thread); par: p pool workers, the main thread waits; each worker: t "
                           "pool threads, plus Hazelcast's internal threads. No numerical library is used."),
    }
    with open(RESULTS / "environment.json", "w", encoding="utf-8") as f:
        json.dump(env, f, indent=2)
    print(json.dumps(env, indent=2))


if __name__ == "__main__":
    main()
