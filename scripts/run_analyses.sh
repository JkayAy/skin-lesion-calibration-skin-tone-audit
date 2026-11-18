#!/usr/bin/env bash
# Runs every pre-specified analysis (analysis plan sections 7-8) in order, resumably.
# Usage: scripts/run_analyses.sh "<data folder>" <seconds budget>
# Re-run until it prints ALL_DONE. Primary first: Arm A, Fitzpatrick17k, Scale AI tones.
set -u
F="$1"; BUDGET="${2:-150}"; START=$(date +%s)
A=analysis/v2; FZ="$F/analysis/frozen_validation.json"; mkdir -p "$F/$A"
F17="--clusters $F/dedupe_f17k/f17k_clusters.csv"
DDI="--clusters $F/dedupe_ddi/ddi_clusters.csv"
jobs=(
"A fitzpatrick17k scale labels/fitzpatrick17k_labels.csv --tone-col tone_scale F17"
"A ddi tone labels/ddi_labels.csv --tone-col tone_group DDI"
"B fitzpatrick17k scale labels/fitzpatrick17k_labels.csv --tone-col tone_scale F17"
"B ddi tone labels/ddi_labels.csv --tone-col tone_group DDI"
"A pad_internal_test overall labels/pad_test.csv --cluster-col patient_id NONE"
"B ham_internal_test overall labels/ham10000_test.csv --cluster-col lesion_id NONE"
"A fitzpatrick17k centaur labels/fitzpatrick17k_labels.csv --tone-col tone_centaur F17"
"A fitzpatrick17k agree labels/fitzpatrick17k_labels.csv --tone-col tone_agree F17"
"A fitzpatrick17k scale_origlabels labels/fitzpatrick17k_labels_original.csv --tone-col tone_scale F17"
"B fitzpatrick17k centaur labels/fitzpatrick17k_labels.csv --tone-col tone_centaur F17"
"B fitzpatrick17k agree labels/fitzpatrick17k_labels.csv --tone-col tone_agree F17"
"B fitzpatrick17k scale_origlabels labels/fitzpatrick17k_labels_original.csv --tone-col tone_scale F17"
"A fitzpatrick17k ita labels/fitzpatrick17k_labels_ita.csv --tone-col tone_ita F17"
"B fitzpatrick17k ita labels/fitzpatrick17k_labels_ita.csv --tone-col tone_ita F17"
"A ddi ita labels/ddi_labels_ita.csv --tone-col tone_ita DDI"
"B ddi ita labels/ddi_labels_ita.csv --tone-col tone_ita DDI"
)
for j in "${jobs[@]}"; do
  set -- $j
  arm=$1; ds=$2; tag=$3; lab=$4; opt="$5 $6"; cl=$7
  case $ds in pad_internal_test) pred=armA_pad_internal_test;; ham_internal_test) pred=armB_ham_internal_test;; *) pred=arm${arm}_$ds;; esac
  out="$F/$A/results_arm${arm}_${ds}_${tag}.json"
  if [ -f "$out" ] && grep -q '"done": true' "$out"; then continue; fi
  case $cl in F17) clo=$F17;; DDI) clo=$DDI;; *) clo="";; esac
  left=$(( BUDGET - ($(date +%s) - START) ))
  [ $left -lt 25 ] && { echo "CONTINUE (budget)"; exit 0; }
  r=$(python3 scripts/analyse.py --arm $arm --dataset $ds --tag $tag --predictions "$F/predictions/$pred.csv" \
      --labels $lab $opt ${clo:+--clusters "${clo#--clusters }"} --frozen "$FZ" --out "$out" --max-seconds $((left - 15)) 2>&1 | tail -1)
  echo "$arm $ds $tag: $r"
  case "$r" in DONE*) ;; *) exit 0;; esac
done
echo ALL_DONE
