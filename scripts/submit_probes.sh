#!/usr/bin/env bash
# Submit the probe kernels (latest version of each) once the daily quota allows.
# usage: scripts/submit_probes.sh [slug ...]   (default: the queued blends; daily limit is 3)
set -euo pipefail
cd "$(dirname "$0")/.."
K=.venv/bin/kaggle
declare -A CV=([nb-pfs-p1-linear]=0.6385 [nb-pfs-p2-trees]=0.6362 [nb-pfs-p3-nocount]=0.6404
               [nb-pfs-p4-baseline]=0.6360 [nb-pfs-p5-minimal]=0.6341
               [nb-pfs-p6-curonly]=0.6388 [nb-pfs-p7-treesnc]=0.6338 [nb-pfs-p8-rankers]=0.6435
               [nb-pfs-h2-v4trial]=hybrid [nb-pfs-h3-rankerstrial]=hybrid [nb-pfs-h4-treestrial]=hybrid
               [nb-pfs-b1-cao]=blend [nb-pfs-b2-kal]=blend [nb-pfs-b3-all]=blend)
declare -A VER=([nb-pfs-b2-kal]=2 [nb-pfs-b3-all]=2)   # kernels pushed more than once
slugs=("$@"); [ ${#slugs[@]} -eq 0 ] && slugs=(nb-pfs-b1-cao nb-pfs-b2-kal nb-pfs-b3-all)
for s in "${slugs[@]}"; do
  st=$($K kernels status "mohsenavr/$s" | tail -1)
  case "$st" in *COMPLETE*) ;; *) echo "$s not complete: $st"; continue;; esac
  v=${VER[$s]:-${PROBE_VERSION:-1}}   # kernel version to submit
  $K competitions submit -c novartis-breastcancer -k "mohsenavr/$s" -v "$v" -f submission.csv \
     -m "probe $s; $(case "${CV[$s]:-?}" in hybrid) echo "hybrid: registry rows from v5, trial rows from this model";; blend) echo "v5 rank-blended with public 0.71 recipes (credited, Apache 2.0)";; *) echo "registry CV ${CV[$s]:-?}";; esac)" | tail -1
done
