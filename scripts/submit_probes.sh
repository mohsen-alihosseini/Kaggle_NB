#!/usr/bin/env bash
# Submit the probe kernels (latest version of each) once the daily quota allows.
# usage: scripts/submit_probes.sh [slug ...]   (default: the queued trial probes; daily limit is 3)
set -euo pipefail
cd "$(dirname "$0")/.."
K=.venv/bin/kaggle
declare -A CV=([nb-pfs-p1-linear]=0.6385 [nb-pfs-p2-trees]=0.6362 [nb-pfs-p3-nocount]=0.6404
               [nb-pfs-p4-baseline]=0.6360 [nb-pfs-p5-minimal]=0.6341
               [nb-pfs-p6-curonly]=0.6388 [nb-pfs-p7-treesnc]=0.6338 [nb-pfs-p8-rankers]=0.6435
               [nb-pfs-t2-v4trial]=trial-probe [nb-pfs-t3-rankerstrial]=trial-probe [nb-pfs-t4-treestrial]=trial-probe)
slugs=("$@"); [ ${#slugs[@]} -eq 0 ] && slugs=(nb-pfs-t2-v4trial nb-pfs-t3-rankerstrial nb-pfs-t4-treestrial)
for s in "${slugs[@]}"; do
  st=$($K kernels status "mohsenavr/$s" | tail -1)
  case "$st" in *COMPLETE*) ;; *) echo "$s not complete: $st"; continue;; esac
  v=${PROBE_VERSION:-1}   # kernel version to submit (each probe pushed once so far)
  $K competitions submit -c novartis-breastcancer -k "mohsenavr/$s" -v "$v" -f submission.csv \
     -m "probe $s; $( [ "${CV[$s]:-?}" = trial-probe ] && echo "registry rows constant, trial C = 2*LB - 0.5" || echo "registry CV ${CV[$s]:-?}")" | tail -1
done
