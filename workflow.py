"""Orchestrate independent CPU interpreters. Launch from the reference environment."""

import argparse
import os
import shlex
import subprocess
import sys

from paths import ROOT


def invoke(prefix, *args):
    cmd = [*prefix, *map(str, args)]
    print("+", shlex.join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["smoke", "full", "demo"])
    p.add_argument("--jt-python", required=True, help="absolute Linux Python path")
    p.add_argument("--wsl", help="Windows only: distribution name, e.g. Ubuntu-22.04")
    p.add_argument("--demo-deps", help="optional Linux directory containing the demo packages")
    args = p.parse_args()
    ref = [sys.executable]
    jt = []
    if args.wsl:
        if os.name != "nt" or "DETRIS_WORK" in os.environ:
            p.error("Run --wsl from Windows with the default shared work directory")
        jt += ["wsl.exe", "--distribution", args.wsl, "--cd", str(ROOT), "--exec"]
    jt += ["env", "OMP_NUM_THREADS=8", "OPENBLAS_NUM_THREADS=1"]
    if args.demo_deps:
        jt += ["PYTHONPATH=" + args.demo_deps]
    jt.append(args.jt_python)
    if args.action == "demo":
        invoke(jt, "predict.py")
        return
    invoke(ref, "prepare.py")
    invoke(ref, "reference.py")
    invoke(jt, "check_layers.py")
    if args.action == "smoke":
        # Use a separate name so this never replaces the long run's training logs.
        for prefix, fw in [(ref, "torch"), (jt, "jittor")]:
            for action in ("train", "test"):
                invoke(
                    prefix,
                    "run.py",
                    fw,
                    action,
                    "--limit",
                    1,
                    "--epochs",
                    1,
                    "--run",
                    "smoke",
                    *(["--tuned"] if action == "test" else []),
                )
        invoke(ref, "smoke_check.py")
        return
    invoke(jt, "check_layers.py", "--size", 448)
    for size, epochs in [(224, 3), (448, 1)]:
        for prefix, fw in [(ref, "torch"), (jt, "jittor")]:
            invoke(prefix, "run.py", fw, "train", "--size", size, "--epochs", epochs)
            invoke(prefix, "run.py", fw, "test", "--size", size)
            invoke(prefix, "run.py", fw, "test", "--size", size, "--tuned")
    for prefix, fw in [(ref, "torch"), (jt, "jittor")]:
        invoke(prefix, "probe.py", fw, "--threads", 4)
    invoke(ref, "evaluate.py", "--probes")
    invoke(ref, "verify.py", "--fresh", "--rescore")


if __name__ == "__main__":
    main()
