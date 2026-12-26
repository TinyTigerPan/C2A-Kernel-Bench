#!/usr/bin/env python3
"""Universal C2A-Bench dev_bench wrapper with budget countdown, opt_trace.jsonl, and auto best-checkpoint."""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c2a_budget


def main():
    impl = Path(__file__).resolve().parent / "_dev_bench_impl.py"
    args = [sys.executable, "-u", str(impl), *sys.argv[1:]]
    proc = subprocess.Popen(
        args,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    chunks = []
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        chunks.append(line)
    rc = proc.wait()
    if "--profile" not in sys.argv[1:]:
        c2a_budget.record_and_checkpoint("".join(chunks), rc)
    sys.exit(rc)


if __name__ == "__main__":
    main()
