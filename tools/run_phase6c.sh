#!/usr/bin/env bash
# All trainings in the approved order, one heavy job at a time. Safe to start again:
# registered models are skipped and an interrupted CNN continues after its last epoch.
# Every attempt leaves one line in artifacts/logs/phase6c/attempts.tsv and a full log next to it.
cd "$(dirname "$0")/.." || exit 1
python="${PYTHON:-python} -X utf8"   # Activate the environment first, or set PYTHON.
logs=artifacts/logs/phase6c
mkdir -p $logs
registered() { grep -q "^$1," reports/phase6c_model_registry.csv 2>/dev/null; }
attempt() {  # name, command...; the exit code is that of the command itself
  local name=$1 start code; shift
  if grep -qP "^$name\t[^\t]*\t[^\t]+\t0(\t|$)" $logs/attempts.tsv 2>/dev/null; then echo "DONE BEFORE $name"; return 0; fi
  start=$(date +%FT%T)
  printf '%s\t%s\t\t\t\n' "$name" "$start" >> $logs/attempts.tsv
  "$@" > "$logs/$name.${start//:/-}.log" 2>&1
  code=$?
  printf '%s\t%s\t%s\t%s\t%s\n' "$name" "$start" "$(date +%FT%T)" "$code" "$([ $code = 0 ] || grep -v '^\s*$' "$logs/$name.${start//:/-}.log" | tail -1 | tr '\t' ' ')" >> $logs/attempts.tsv
  [ $code = 0 ] && echo "OK $name" || echo "FAILED $name (exit $code)"
  return $code
}
run() {  # experiment, CNN seeds
  attempt "$1_fast" $python tools/train_arms.py fast "$1"
  for seed in $2; do for d in A B; do
    registered "$1_CNN_${d}_seed$seed" || attempt "$1_CNN_${d}_seed$seed" $python tools/train_arms.py cnn "$1" --dataset $d --seed $seed
  done; done
  # MMS validation clips are scored only when every planned model of the experiment is registered.
  if $python tools/report_inventory.py complete "$1"; then attempt "$1_score" $python tools/evaluate_arms.py score "$1"; else echo "NOT SCORED $1: models missing"; fi
  $python tools/report_inventory.py write
  echo "EXPERIMENT_DONE $1"
}
run E07 "42 43 44"
run E05 "42 43 44"
run E08M "42"
run E08U "42"
run E09 "42"
echo ALL_DONE
