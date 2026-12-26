#!/usr/bin/env python3
"""C2A-Bench runtime budget tracker, opt_trace.jsonl logger, and auto best-checkpoint manager."""
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path

WORKSPACE = Path("/workspace")
BUDGET_JSON = WORKSPACE / "c2a_budget.json"
TRACE_FILE = WORKSPACE / "opt_trace.jsonl"
STATE_DIR = Path("/tmp/c2a_state")
START_FILE = STATE_DIR / "session_start.json"
BEST_DIR = STATE_DIR / "best_checkpoint"
BEST_META = BEST_DIR / "meta.json"


def load_budget_cfg() -> dict:
    cfg = {"task_id": "unknown", "level": "L3", "tier": "standard", "budget_sec": 2700, "soft_margin_sec": 120}
    if BUDGET_JSON.exists():
        try:
            cfg.update(json.loads(BUDGET_JSON.read_text()))
        except Exception:
            pass
    if os.environ.get("C2A_BUDGET_SEC"):
        try:
            cfg["budget_sec"] = int(float(os.environ["C2A_BUDGET_SEC"]))
        except Exception:
            pass
    if os.environ.get("C2A_SOFT_MARGIN_SEC"):
        try:
            cfg["soft_margin_sec"] = int(float(os.environ["C2A_SOFT_MARGIN_SEC"]))
        except Exception:
            pass
    return cfg


def ensure_session_start(cfg: dict) -> float:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    if os.environ.get("C2A_START_EPOCH"):
        start_ts = float(os.environ["C2A_START_EPOCH"])
        if not START_FILE.exists():
            START_FILE.write_text(json.dumps({"start_epoch": start_ts, "budget_sec": cfg["budget_sec"]}))
        return start_ts
    if os.environ.get("C2A_DEADLINE_EPOCH"):
        start_ts = float(os.environ["C2A_DEADLINE_EPOCH"]) - float(cfg["budget_sec"])
        if not START_FILE.exists():
            START_FILE.write_text(json.dumps({"start_epoch": start_ts, "budget_sec": cfg["budget_sec"]}))
        return start_ts
    if START_FILE.exists():
        try:
            return float(json.loads(START_FILE.read_text())["start_epoch"])
        except Exception:
            pass
    now = time.time()
    START_FILE.write_text(json.dumps({"start_epoch": now, "budget_sec": cfg["budget_sec"]}))
    return now


def get_time_status(cfg: dict | None = None) -> dict:
    cfg = cfg or load_budget_cfg()
    start_ts = ensure_session_start(cfg)
    now = time.time()
    budget = float(cfg["budget_sec"])
    soft_margin = float(cfg["soft_margin_sec"])
    elapsed = max(0.0, now - start_ts)
    remaining = max(0.0, budget - elapsed)
    soft_rem = max(0.0, (budget - soft_margin) - elapsed)
    return {
        "now_epoch": now,
        "start_epoch": start_ts,
        "deadline_epoch": start_ts + budget,
        "budget_sec": budget,
        "soft_margin_sec": soft_margin,
        "elapsed_sec": elapsed,
        "remaining_sec": remaining,
        "soft_remaining_sec": soft_rem,
    }


def workspace_code_digest() -> str:
    h = hashlib.sha256()
    paths = []
    for rel in ["solution.py", "CMakeLists.txt", "build.sh"]:
        p = WORKSPACE / rel
        if p.is_file():
            paths.append(p)
    csrc = WORKSPACE / "csrc"
    if csrc.is_dir():
        for p in sorted(csrc.rglob("*")):
            if p.is_file():
                paths.append(p)
    for p in paths:
        h.update(str(p.relative_to(WORKSPACE)).encode())
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def find_compiled_sos() -> list[Path]:
    sos = []
    for p in WORKSPACE.rglob("*.so"):
        if not p.is_file():
            continue
        parts = p.relative_to(WORKSPACE).parts
        if any(part.startswith(".") for part in parts):
            continue
        sos.append(p)
    return sorted(sos)


def load_best_meta() -> dict | None:
    if BEST_META.exists():
        try:
            return json.loads(BEST_META.read_text())
        except Exception:
            return None
    return None


def save_best_checkpoint(speedup: float, hap_pct: float | None, elapsed_sec: float, cfg: dict) -> dict:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = STATE_DIR / f"best_tmp_{os.getpid()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    for rel in ["solution.py", "CMakeLists.txt", "build.sh"]:
        src = WORKSPACE / rel
        if src.is_file():
            shutil.copy2(src, tmp_dir / rel)
    csrc = WORKSPACE / "csrc"
    if csrc.is_dir():
        shutil.copytree(csrc, tmp_dir / "csrc")

    # Preserve top-level and non-build compiled .so files so restore is instant
    so_relpaths = []
    for so in find_compiled_sos():
        rel = so.relative_to(WORKSPACE)
        if rel.parts and rel.parts[0] == "build":
            continue
        dst = tmp_dir / "sos" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(so, dst)
        so_relpaths.append(str(rel))

    meta = {
        "task_id": cfg.get("task_id"),
        "level": cfg.get("level"),
        "best_speedup": round(float(speedup), 6),
        "best_hap_pct": round(float(hap_pct), 3) if hap_pct is not None else None,
        "elapsed_sec": round(float(elapsed_sec), 2),
        "ts_epoch": round(time.time(), 2),
        "code_digest": workspace_code_digest(),
        "so_relpaths": so_relpaths,
    }
    (tmp_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    if BEST_DIR.exists():
        shutil.rmtree(BEST_DIR)
    tmp_dir.rename(BEST_DIR)
    return meta


def restore_best_checkpoint() -> bool:
    if not BEST_META.exists():
        return False
    for rel in ["solution.py", "CMakeLists.txt", "build.sh"]:
        src = BEST_DIR / rel
        if src.is_file():
            shutil.copy2(src, WORKSPACE / rel)
    src_csrc = BEST_DIR / "csrc"
    if src_csrc.is_dir():
        dst_csrc = WORKSPACE / "csrc"
        if dst_csrc.exists():
            shutil.rmtree(dst_csrc)
        shutil.copytree(src_csrc, dst_csrc)
    sos_dir = BEST_DIR / "sos"
    if sos_dir.is_dir():
        for src in sos_dir.rglob("*.so"):
            rel = src.relative_to(sos_dir)
            dst = WORKSPACE / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    return True


def parse_dev_bench_output(stdout: str, rc: int) -> dict:
    has_fail_token = bool(
        re.search(r"\b(?:ok|exact|id_ok)\s*=\s*False\b", stdout)
        or re.search(r"\bFAIL\b", stdout)
        or re.search(r"\b(?:nan|inf)\b", stdout, re.IGNORECASE)
    )
    all_ok = (rc == 0) and (not has_fail_token)

    gm_sp = None
    m = re.search(r"Geomean\s+speedup(?:\s+vs\s+Eager)?\s*[=:]\s*([0-9]+(?:\.[0-9]+)?)x", stdout, re.IGNORECASE)
    if m:
        gm_sp = float(m.group(1))
    else:
        case_sps = []
        for line in stdout.splitlines():
            if "geomean" in line.lower():
                continue
            ms = re.findall(r"(?:sp\s*=\s*|\|\s*)([0-9]+(?:\.[0-9]+)?)x(?:\b|\s|\||$)", line)
            if ms:
                v = float(ms[-1])
                if v > 0:
                    case_sps.append(v)
        if case_sps:
            gm_sp = math.exp(sum(math.log(x) for x in case_sps) / len(case_sps))

    gm_hap = None
    mh = re.search(r"Geomean\s+HAP\s*[=:]\s*([0-9]+(?:\.[0-9]+)?)%", stdout, re.IGNORECASE)
    if mh:
        gm_hap = float(mh.group(1))
    else:
        case_haps = []
        for line in stdout.splitlines():
            if "geomean" in line.lower():
                continue
            mhs = re.findall(r"HAP\s*=\s*([0-9]+(?:\.[0-9]+)?)%", line)
            if mhs:
                v = float(mhs[-1])
                if v > 0:
                    case_haps.append(v)
        if case_haps:
            gm_hap = math.exp(sum(math.log(max(x, 1e-6)) for x in case_haps) / len(case_haps))

    return {"all_ok": all_ok, "speedup": gm_sp, "hap_pct": gm_hap}


def record_and_checkpoint(stdout: str, rc: int) -> None:
    cfg = load_budget_cfg()
    tstat = get_time_status(cfg)
    parsed = parse_dev_bench_output(stdout, rc)
    sos = find_compiled_sos()
    has_so = len(sos) > 0

    best_meta = load_best_meta()
    prev_best = float(best_meta["best_speedup"]) if best_meta else 0.0
    is_new_best = False

    if parsed["all_ok"] and has_so and parsed["speedup"] is not None and parsed["speedup"] > prev_best:
        best_meta = save_best_checkpoint(parsed["speedup"], parsed["hap_pct"], tstat["elapsed_sec"], cfg)
        is_new_best = True

    entry = {
        "ts_epoch": round(tstat["now_epoch"], 2),
        "elapsed_sec": round(tstat["elapsed_sec"], 2),
        "remaining_sec": round(tstat["remaining_sec"], 2),
        "budget_sec": int(tstat["budget_sec"]),
        "rc": int(rc),
        "all_ok": bool(parsed["all_ok"]),
        "has_so": bool(has_so),
        "speedup": round(parsed["speedup"], 4) if parsed["speedup"] is not None else None,
        "hap_pct": round(parsed["hap_pct"], 2) if parsed["hap_pct"] is not None else None,
        "is_new_best": is_new_best,
        "best_speedup": round(float(best_meta["best_speedup"]), 4) if best_meta else None,
    }
    try:
        with TRACE_FILE.open("a") as f:
            f.write(json.dumps(entry) + "\n")
    except Exception:
        pass

    if is_new_best:
        print(
            f"[BEST] New verified best checkpoint saved! speedup={best_meta['best_speedup']:.3f}x "
            f"(prev={prev_best:.3f}x) -> {BEST_DIR}",
            flush=True,
        )

    cur_str = f"{parsed['speedup']:.3f}x" if parsed["speedup"] is not None else "N/A"
    best_str = f"{best_meta['best_speedup']:.3f}x" if best_meta else "none"
    hap_val = (best_meta.get("best_hap_pct") if best_meta else None) or parsed["hap_pct"]
    hap_str = f"{hap_val:.1f}%" if hap_val is not None else "N/A"
    print(
        f"[BUDGET] Level={cfg['level']} | elapsed={tstat['elapsed_sec']/60.0:.1f}m / {tstat['budget_sec']/60.0:.1f}m "
        f"(remaining={tstat['remaining_sec']/60.0:.1f}m, soft_left={tstat['soft_remaining_sec']/60.0:.1f}m) | "
        f"current={cur_str} (ok={parsed['all_ok']}, so={has_so}) | best={best_str} (HAP={hap_str})",
        flush=True,
    )
    if tstat["soft_remaining_sec"] > 60.0:
        print(
            "[BUDGET] Time budget remaining — keep iterating to approach Roofline/H100! "
            "(Rollback anytime via `python3 c2a_budget.py restore`.)",
            flush=True,
        )


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    cfg = load_budget_cfg()
    if cmd == "init":
        tstat = get_time_status(cfg)
        print(
            f"[BUDGET] Initialized {cfg['task_id']} ({cfg['level']}, {cfg['budget_sec']//60}m budget, "
            f"deadline={int(tstat['deadline_epoch'])})"
        )
    elif cmd == "status":
        tstat = get_time_status(cfg)
        bm = load_best_meta()
        best_str = f"{bm['best_speedup']:.3f}x (at {bm['elapsed_sec']/60.0:.1f}m)" if bm else "none"
        print(
            f"[BUDGET] Task={cfg['task_id']} Level={cfg['level']} | "
            f"elapsed={tstat['elapsed_sec']/60.0:.1f}m / {tstat['budget_sec']/60.0:.1f}m | "
            f"remaining={tstat['remaining_sec']/60.0:.1f}m (soft_left={tstat['soft_remaining_sec']/60.0:.1f}m) | "
            f"best={best_str}"
        )
    elif cmd == "restore":
        if restore_best_checkpoint():
            bm = load_best_meta() or {}
            print(f"[BEST] Restored best checkpoint (speedup={bm.get('best_speedup')}x) into /workspace.")
        else:
            print("[BEST] No checkpoint saved yet.", file=sys.stderr)
            sys.exit(1)
    else:
        print(f"Usage: python3 {sys.argv[0]} [init|status|restore]", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
