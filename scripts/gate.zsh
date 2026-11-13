#!/bin/zsh
# gate.zsh <last start HHMM> <preflight minutes> [preflight flags...] -- <command...>
# overnight.sh runs each heavy step as `heavy <name> -- zsh scripts/gate.zsh ...`: heavy-guard may wait up to
# 20 min, so the start cutoff and the preflight are checked again here, right before the step, then the step runs.
# Exit 75 when the gate is closed (past the cutoff or preflight failed). GATE_NOW (HHMM) and GATE_PREFLIGHT
# (a command) replace the clock and the preflight in tests.
cd "${0:A:h}/.." || exit 1
last=$1 mins=$2; shift 2
flags=(); while (( $# )) && [[ $1 != -- ]]; do flags+=("$1"); shift; done
[[ $1 == -- ]] && shift
(( $# )) || { echo "usage: gate.zsh <HHMM> <minutes> [flags] -- <command...>" >&2; exit 2; }
now=${GATE_NOW:-$(date +%H%M)}
# Same night window as overnight.sh's before_deadline: past midnight compare with the cutoff, before it the cutoff is tomorrow.
(( 10#$now >= 2300 || 10#$now < 10#$last )) || { echo "== gate: past the $last start cutoff after the heavy-guard wait"; exit 75; }
if [[ -n ${GATE_PREFLIGHT:-} ]]; then eval "$GATE_PREFLIGHT"; else bash scripts/preflight.sh --minutes "$mins" "${flags[@]}"; fi \
  || { echo "== gate: preflight failed after the heavy-guard wait"; exit 75; }
exec "$@"
