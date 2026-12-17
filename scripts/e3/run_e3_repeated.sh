#!/usr/bin/env bash
set -u

cd "$(dirname "$0")/../.."

CONFIG="configs/e3/e3_gsm8k_qwen9b_qwen27b.yaml"
SOLO_CACHE="outputs/e3/runs/20260819T032649Z/solo_cache"
CAMPAIGN="outputs/e3/repeated/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$CAMPAIGN"

run_round() {
  local round="$1"
  local seeds="$2"
  local stamp
  stamp="$(date -u +%Y%m%dT%H%M%SZ)"
  local run_dir="outputs/e3/runs/${stamp}_r${round}"
  echo "[$(date -u +%FT%TZ)] starting round=${round} seeds=${seeds} run_dir=${run_dir}" | tee -a "$CAMPAIGN/campaign.log"
  CPTP_HTTP_MAX_RETRIES=8 PYTHONPATH=src .venv/bin/python scripts/e3/run_e3_triggered_collaboration.py \
    --config "$CONFIG" \
    --solo-cache "$SOLO_CACHE" \
    --run-dir "$run_dir" \
    --strategies solo,random_once,fixed_first_once,fixed_middle_once,heuristic_entropy_once,offline_e2_risk_once,oracle_once,full_collab \
    --random-seeds "$seeds" \
    --risk-thresholds 0.0,0.01,0.1,0.5,0.9 \
    >>"$CAMPAIGN/round_${round}.log" 2>&1
  local rc=$?
  echo "[$(date -u +%FT%TZ)] finished round=${round} exit_code=${rc} run_dir=${run_dir}" | tee -a "$CAMPAIGN/campaign.log"
  return 0
}

# Independent collaborator sampling rounds, all paired to exactly the same frozen Solo cache.
run_round 1 "0,1,2,3,4"
run_round 2 "5,6,7,8,9"
run_round 3 "10,11,12,13,14"

echo "[$(date -u +%FT%TZ)] campaign_complete" | tee -a "$CAMPAIGN/campaign.log"
