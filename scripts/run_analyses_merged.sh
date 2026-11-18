#!/usr/bin/env bash
# Deviation 8: re-run every Fitzpatrick17k analysis with the merged near-duplicate clusters
# (ours + Abhishek et al.). Same scripts, seeds and settings as the pre-registered runs; only the
# cluster file and the label files (merged-cluster label-conflict rule) change. Output: analysis/v3_merged.
# Usage: scripts/run_analyses_merged.sh "<data folder>" <seconds budget>; re-run until ALL_DONE.
set -u
F="$1"; BUDGET="${2:-150}"; START=$(date +%s)
M="$F/dedupe_f17k_merged"; A="$F/analysis/v3_merged"; FZ="$F/analysis/frozen_validation.json"
CL="$M/f17k_clusters_merged.csv"; LP="$M/fitzpatrick17k_labels_mc.csv"; LO="$M/fitzpatrick17k_labels_original_mc.csv"
mkdir -p "$A"
left() { echo $(( BUDGET - ($(date +%s) - START) )); }
step() {  # name, out file, command...
  local name=$1 out=$2; shift 2
  if [ -f "$out" ] && grep -q '"done": true' "$out"; then return 0; fi
  local l; l=$(left); [ "$l" -lt 25 ] && { echo "CONTINUE (budget)"; exit 0; }
  r=$("$@" --max-seconds $((l - 15)) 2>&1 | tail -1); echo "$name: $r"
  case "$r" in DONE*) ;; *) exit 0;; esac
}
[ -f "$CL" ] || python3 scripts/merge_external_clusters.py --labels labels/fitzpatrick17k_labels.csv \
  --labels-orig labels/fitzpatrick17k_labels_original.csv --clusters "$F/dedupe_f17k/f17k_clusters.csv" \
  --external "$F/ext_abhishek/complete_clusters.txt" --outdir "$M" > /dev/null || exit 1
for arm in A B; do
  for spec in "scale P tone_scale" "centaur P tone_centaur" "agree P tone_agree" "scale_origlabels O tone_scale"; do
    set -- $spec
    if [ "$2" = P ]; then lab="$LP"; else lab="$LO"; fi
    step "$arm $1" "$A/results_arm${arm}_fitzpatrick17k_$1.json" python3 scripts/analyse.py --arm $arm \
      --dataset fitzpatrick17k --tag $1 --predictions "$F/predictions/arm${arm}_fitzpatrick17k.csv" --labels "$lab" \
      --tone-col $3 --clusters "$CL" --frozen "$FZ" --out "$A/results_arm${arm}_fitzpatrick17k_$1.json"
  done
done
for arm in A B; do
  step "h3 $arm" "$A/h3_shift_arm$arm.json" python3 scripts/h3_shift.py --arm $arm \
    --predictions "$F/predictions/arm${arm}_fitzpatrick17k.csv" --labels "$LP" --labels-orig "$LO" \
    --clusters "$CL" --frozen "$FZ" --out "$A/h3_shift_arm$arm.json"
done
[ -f "$A/h3_followup.json" ] || python3 scripts/h3_followup.py --labels "$LP" --labels-orig "$LO" --clusters "$CL" \
  --pred-a "$F/predictions/armA_fitzpatrick17k.csv" --pred-b "$F/predictions/armB_fitzpatrick17k.csv" \
  --boot-a "$A/h3_shift_armA.boot.npz" --boot-b "$A/h3_shift_armB.boot.npz" --out "$A/h3_followup.json" | tail -1
[ -f "$A/threshold_sweep.json" ] || python3 scripts/threshold_sweep.py --labels "$LP" --clusters "$CL" --frozen "$FZ" \
  --pred-a "$F/predictions/armA_fitzpatrick17k.csv" --pred-b "$F/predictions/armB_fitzpatrick17k.csv" \
  --out "$A/threshold_sweep.json" | tail -1
for arm in A B; do
  step "power $arm" "$A/power_arm${arm}_fitzpatrick17k_scale.json" python3 scripts/simulate_power.py --arm $arm \
    --dataset fitzpatrick17k --tone-col tone_scale --predictions "$F/predictions/arm${arm}_fitzpatrick17k.csv" \
    --labels "$LP" --clusters "$CL" --frozen "$FZ" --out "$A/power_arm${arm}_fitzpatrick17k_scale.json"
done
echo ALL_DONE
