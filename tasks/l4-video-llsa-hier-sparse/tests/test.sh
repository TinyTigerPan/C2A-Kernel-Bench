#!/usr/bin/env bash
set +e
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
mkdir -p /logs/verifier

VERIFY_TIMEOUT="${C2A_VERIFY_TIMEOUT:-480}"
BUILD_TIMEOUT="${C2A_BUILD_TIMEOUT:-180}"

# Preserve full optimization trajectory if present
if [ -f /workspace/opt_trace.jsonl ]; then
  cp /workspace/opt_trace.jsonl /logs/verifier/opt_trace.jsonl
fi

run_isolated_verify() {
  local tag="$1"
  local tsec="$2"
  rm -f /logs/verifier/reward.json /logs/verifier/details.json
  local log_path="/logs/verifier/${tag}_verify.log"

  timeout -k 15 "${tsec}s" python3 -u /tests/verify.py > "${log_path}" 2>&1
  local rc=$?

  # Ensure any lingering child processes (e.g. mp.spawn / HCCL destructor hang) exit and release NPU
  pkill -9 -f '/tests/verify.py' 2>/dev/null || true
  sleep 1

  python3 - "${tag}" "${rc}" "${log_path}" << 'SAVE_TAG_EOF'
import json, sys
from pathlib import Path

tag, rc_s, log_path = sys.argv[1], sys.argv[2], Path(sys.argv[3])
rc = int(rc_s)
log_dir = Path("/logs/verifier")
rew_p = log_dir / "reward.json"
det_p = log_dir / "details.json"

rew = None
if rew_p.is_file():
    try:
        parsed = json.loads(rew_p.read_text())
        if isinstance(parsed, dict) and "reward" in parsed:
            rew = parsed
    except Exception:
        rew = None

det = {}
if det_p.is_file():
    try:
        parsed_d = json.loads(det_p.read_text())
        if isinstance(parsed_d, dict):
            det = parsed_d
    except Exception:
        det = {}

log_tail = ""
if log_path.is_file():
    try:
        txt = log_path.read_text(errors="replace")
        log_tail = txt[-2500:]
    except Exception:
        pass

if rew is None:
    rew = {
        "reward": 0.0,
        "correctness": 0.0,
        "anti_cheat_pass": 0.0,
        "crashed_or_timeout": 1.0,
        "exit_code": float(rc),
    }
    det = {
        "error": f"verify.py ({tag}) failed without writing reward.json (rc={rc})",
        "exit_code": rc,
        "log_tail": log_tail,
    }
elif rc != 0:
    det["verify_exit_code"] = rc
    if rc == 124:
        det["destructor_timeout_after_write"] = True

(log_dir / f"{tag}_reward.json").write_text(json.dumps(rew, indent=2) + "\n")
(log_dir / f"{tag}_details.json").write_text(json.dumps(det, indent=2) + "\n")
SAVE_TAG_EOF
}

# 1. Verify final workspace state (Final@T) in an isolated subprocess
run_isolated_verify "final" "${VERIFY_TIMEOUT}"

# 2. Independently evaluate Best@T if a verified best checkpoint exists
if [ -f /tmp/c2a_state/best_checkpoint/meta.json ]; then
  NEED_BEST=$(python3 - << 'CHECK_DIGEST_EOF'
import json, sys
from pathlib import Path
sys.path.insert(0, "/workspace")
try:
    import c2a_budget
    meta = c2a_budget.load_best_meta() or {}
    cur_digest = c2a_budget.workspace_code_digest()
    best_digest = meta.get("code_digest", "")
    f_rew = json.loads(Path("/logs/verifier/final_reward.json").read_text())
    final_crashed = float(f_rew.get("crashed_or_timeout", 0.0)) >= 0.5
    if (cur_digest != best_digest) or final_crashed or not best_digest:
        print("YES")
    else:
        print("NO")
except Exception:
    print("YES")
CHECK_DIGEST_EOF
)

  if [ "${NEED_BEST}" = "YES" ]; then
    # Clear workspace_final .so/build artifacts so Best@T never accidentally loads Final@T's .so
    find /workspace -maxdepth 3 -name '*.so' -not -path '/workspace/cuda_ref/*' -delete 2>/dev/null || true
    rm -rf /workspace/build 2>/dev/null || true

    python3 - << 'RESTORE_BEST_EOF'
import sys
sys.path.insert(0, "/workspace")
import c2a_budget
c2a_budget.restore_best_checkpoint()
RESTORE_BEST_EOF

    # If archived best_checkpoint had no prebuilt .so, rebuild cleanly before verifying
    HAS_SO=$(find /workspace -maxdepth 3 -name '*.so' -not -path '/workspace/cuda_ref/*' 2>/dev/null | head -n 1)
    if [ -z "${HAS_SO}" ] && [ -f /workspace/build.sh ]; then
      (cd /workspace && timeout -k 15 "${BUILD_TIMEOUT}s" bash build.sh) > /logs/verifier/best_build.log 2>&1 || true
    fi

    run_isolated_verify "best" "${VERIFY_TIMEOUT}"
  else
    cp /logs/verifier/final_reward.json /logs/verifier/best_reward.json
    cp /logs/verifier/final_details.json /logs/verifier/best_details.json
  fi
fi

# 3. Combine Final@T and Best@T into canonical reward.json, details.json, and verifier.log
python3 - << 'MERGE_RESULTS_EOF'
import json
from pathlib import Path

log_dir = Path("/logs/verifier")
f_rew = json.loads((log_dir / "final_reward.json").read_text())
f_det = json.loads((log_dir / "final_details.json").read_text()) if (log_dir / "final_details.json").exists() else {}

b_rew_p = log_dir / "best_reward.json"
b_det_p = log_dir / "best_details.json"

if b_rew_p.exists():
    b_rew = json.loads(b_rew_p.read_text())
    b_det = json.loads(b_det_p.read_text()) if b_det_p.exists() else {}
    f_val = float(f_rew.get("reward", 0.0))
    b_val = float(b_rew.get("reward", 0.0))
    f_ok = float(f_rew.get("correctness", 0.0)) >= 1.0 and float(f_rew.get("anti_cheat_pass", 0.0)) >= 1.0
    b_ok = float(b_rew.get("correctness", 0.0)) >= 1.0 and float(b_rew.get("anti_cheat_pass", 0.0)) >= 1.0

    use_best = (b_ok and not f_ok) or (b_ok and f_ok and b_val > f_val) or ((not b_ok and not f_ok) and b_val > f_val)
    if use_best:
        merged = dict(b_rew)
        merged["final_reward"] = f_val
        merged["best_reward"] = b_val
        merged["used_best_checkpoint"] = 1.0
        merged_det = dict(b_det)
    else:
        merged = dict(f_rew)
        merged["final_reward"] = f_val
        merged["best_reward"] = b_val
        merged["used_best_checkpoint"] = 0.0
        merged_det = dict(f_det)
else:
    merged = dict(f_rew)
    merged_det = dict(f_det)

(log_dir / "reward.json").write_text(json.dumps(merged, indent=2) + "\n")
(log_dir / "details.json").write_text(json.dumps(merged_det, indent=2) + "\n")

# Concatenate logs cleanly into verifier.log
parts = []
for name in ("final_verify.log", "best_build.log", "best_verify.log"):
    p = log_dir / name
    if p.is_file():
        parts.append(f"===== {name} =====\n" + p.read_text(errors="replace"))
if parts:
    (log_dir / "verifier.log").write_text("\n".join(parts))
MERGE_RESULTS_EOF
exit 0
