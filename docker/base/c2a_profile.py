#!/usr/bin/env python3
"""Lightweight Ascend msprof profiling summary helper for AI Agents."""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description="Profile an Ascend NPU script via msprof")
    parser.add_argument("--json", action="store_true", help="Output JSON summary")
    parser.add_argument("cmd", nargs=argparse.REMAINDER, help="Command to profile (after --)")
    args = parser.parse_args()
    cmd = [c for c in args.cmd if c != "--"]
    if not cmd:
        print("Usage: c2a-profile -- python3 your_script.py", file=sys.stderr)
        sys.exit(2)

    out_dir = tempfile.mkdtemp(prefix="c2a_prof_")
    try:
        msprof_cmd = [
            "msprof",
            f"--output={out_dir}",
            "--aic-metrics=PipeUtilization",
            f"--application={' '.join(cmd)}",
        ]
        res = subprocess.run(msprof_cmd, capture_output=True, text=True)
        csvs = sorted(glob.glob(os.path.join(out_dir, "**", "*op_summary*.csv"), recursive=True))
        if not csvs:
            csvs = sorted(glob.glob(os.path.join(out_dir, "**", "*.csv"), recursive=True))
        summary = {
            "returncode": res.returncode,
            "csv_files": [os.path.relpath(p, out_dir) for p in csvs[:10]],
            "stdout_tail": res.stdout.splitlines()[-15:],
            "stderr_tail": res.stderr.splitlines()[-15:],
        }
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            print(f"[c2a-profile] rc={res.returncode}, csv_count={len(csvs)}")
            for p in csvs[:2]:
                print(f"--- {os.path.basename(p)} ---")
                with open(p, "r", errors="ignore") as f:
                    for i, line in enumerate(f):
                        if i >= 20:
                            break
                        print(line.rstrip())
            if res.returncode != 0:
                print("\n".join(summary["stderr_tail"]), file=sys.stderr)
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
