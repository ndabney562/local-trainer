#!/bin/zsh
# Overnight pipeline, started by launchd (com.noahdabney.local-trainer-night) at 23:15.
# Each step is skipped once its output exists, so a slow or failed night resumes the next night.
# Steps: download the base model (resumable), 20-row smoke eval, full base eval, 50-iter smoke train.
# Usage: scripts/overnight.sh [--deadline HHMM]   (default 0630; no new step starts after it; the full eval must start by 0400)

cd "${0:A:h}/.." || exit 1
deadline=0630
[[ "$1" == "--deadline" ]] && deadline="$2"
model="mlx-community/Qwen2.5-3B-Instruct-8bit"
py=.venv/bin/python
# Plain HTTPS: on 2026-11-04 the Xet transfer (hf-xet 1.8.0) stalled at 0 bytes while HTTPS ran at about 500 KB/s.
export HF_HUB_DISABLE_XET=1
log="artifacts/overnight-$(date +%F).log"
mkdir -p artifacts/smoke artifacts/baseline
exec >>"$log" 2>&1
# Every way out (done, refused, deadline, failure) posts the night's status to the Hive feed (Hive link step 5).
trap '$py scripts/hive_status.py' EXIT

# Heavy steps run through agent-rules heavy-guard: one heavy job on the Mac at a time, after load spikes pass.
# Its wait can last 20 min, so scripts/gate.zsh re-checks the start cutoff and the preflight inside the guard.
# (Without agent-rules the steps run unguarded, but preflight.py needs agent-rules' heavy_checks.py and stops.)
heavy() {  # heavy <name> -- <command...>
  local guard=${HEAVY_GUARD_BIN:-$HOME/agent-rules/scripts/heavy-guard}
  if [[ -x $guard ]]; then "$guard" "$@"; else shift 2; "$@"; fi
}
say() { echo "== $* $(date '+%F %T')"; }
notify() { osascript -e "display notification \"$1\" with title \"Local.Trainer\"" 2>/dev/null; }
before_deadline() {  # before_deadline [HHMM], default $deadline
  local now=$(date +%H%M) deadline=${1:-$deadline}
  # Past midnight we compare against the deadline; before midnight the deadline is tomorrow.
  (( 10#$now >= 2300 || 10#$now < 10#$deadline ))
}
wait_preflight() {  # wait_preflight <minutes> <last start HHMM> [extra preflight flags]
  local mins=$1 last=$2; shift 2
  while before_deadline $last; do
    say "preflight ($mins min)"
    bash scripts/preflight.sh --minutes "$mins" "$@" && return 0
    sleep 600
  done
  return 1
}

say "start (deadline $deadline)"

# 1. Model download. Resumes partial files; retries every 10 min on a slow or dropped network.
until $py -c "import sys; from huggingface_hub import try_to_load_from_cache as c; sys.exit(not isinstance(c('$model', 'model.safetensors'), str))"; do
  before_deadline || { say "deadline hit during download"; notify "Model download not finished; resumes tomorrow night"; exit 1; }
  say "download"
  $py -c "from huggingface_hub import snapshot_download as s; s('$model')" || sleep 600
done
say "model ready"

# 2. Smoke eval, 20 rows. Inference loads about 4 GB, so the eval preflights allow more swap and less free memory
#    (30%, about 4.8 GB of 16, for a 3.69 GB peak) than training (50%). On 2026-11-04 the Mac idled at 31-44% free all night and the 50% gate blocked every eval.
if [[ ! -f artifacts/smoke/base_eval_20_8bit.json ]]; then
  wait_preflight 15 $deadline --max-swap-mb 20000 --min-free-pct 30 || { say "preflight never passed (smoke eval)"; exit 1; }
  heavy local-trainer-smoke-eval -- zsh scripts/gate.zsh $deadline 15 --max-swap-mb 20000 --min-free-pct 30 -- $py scripts/evaluate.py --model "$model" --test-file data/benchmarks/gsm8k_test.jsonl \
    --limit 20 --output artifacts/smoke/base_eval_20_8bit.json || { notify "Smoke eval failed, see $log"; exit 1; }
  peak=$($py -c "import json;print(json.load(open('artifacts/smoke/base_eval_20_8bit.json')).get('peak_memory_gb',0))")
  say "smoke eval done, peak ${peak} GB"
  if (( peak >= 9 )); then notify "Smoke eval peaked at ${peak} GB (limit 9); stopped"; exit 1; fi
fi

# 3. Full base eval, 1,319 rows (about 2-3 h), so it must start by 04:00 to end before morning.
if [[ ! -f artifacts/baseline/base_eval_8bit.json ]]; then
  wait_preflight 180 0400 --max-swap-mb 20000 --min-free-pct 30 || { say "preflight never passed (full eval)"; exit 1; }
  heavy local-trainer-full-eval -- zsh scripts/gate.zsh 0400 180 --max-swap-mb 20000 --min-free-pct 30 -- $py scripts/evaluate.py --model "$model" --test-file data/benchmarks/gsm8k_test.jsonl \
    --output artifacts/baseline/base_eval_8bit.json || { notify "Full eval failed, see $log"; exit 1; }
  say "full eval done"
fi

# 4. 50-iteration smoke train; run_train.py runs the full training preflight itself.
#    Swap: total up to 8 GB, and the run stops if swap grows 2 GB past its start. The old 2 GB total cap
#    refused every night of 2026-11-10..11 with the Mac idle at 4.0-4.6 GB of old swap and 54-57% free.
if ! ls artifacts/runs/*/run_log.json >/dev/null 2>&1; then
  before_deadline || { say "deadline hit before smoke train"; exit 0; }
  # Wait out the 23:00 narration like the evals do: a single check at 23:15 refused 5 nights in a row (2026-11-05..09).
  wait_preflight 30 $deadline --max-swap-mb 8192 || { say "preflight never passed (smoke train)"; exit 1; }
  heavy local-trainer-smoke-train -- zsh scripts/gate.zsh $deadline 30 --max-swap-mb 8192 -- $py scripts/run_train.py --iters 50 --preflight-minutes 30 || say "smoke train refused or failed"
fi

say "done"
notify "Overnight run finished, see $log"
