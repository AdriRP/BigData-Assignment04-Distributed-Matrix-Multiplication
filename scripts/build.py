"""Compile the Java sources into build/java (Hazelcast jar on the class path)."""
import subprocess

from common import CONFIG, JAVA_CLASSES, ROOT


def main():
    JAVA_CLASSES.mkdir(parents=True, exist_ok=True)
    sources = sorted(str(p) for p in (ROOT / "src" / "java").glob("*.java"))
    cmd = ["javac", "--release", "21", "-cp", str(ROOT / CONFIG["hazelcast_jar"]), "-d", str(JAVA_CLASSES), *sources]
    print(">", " ".join(cmd))
    subprocess.run(cmd, check=True)
    print("build OK")


if __name__ == "__main__":
    main()
