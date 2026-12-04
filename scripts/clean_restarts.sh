#!/usr/bin/env bash
# Delete the ICON restarts of an mkexp experiment except the newest KEEP (default 2).
#
# mkexp keeps every chunk's restart: in the run directory that wrote it, and hard-linked in work/
# for the next chunk (~116 GB each at R2B8). Both links of a restart are removed, so its space is freed.
# The plugin prunes its own per-rank states (messe_state/rf_*_rank*.pt) and keeps its weights
# (messe_state/rf_<stamp>.pt) for good, so they are not touched here.
#
# Usage: clean_restarts.sh <EXPERIMENT_DIR> [KEEP]
#   e.g. clean_restarts.sh /work/mh0033/m300883/Project_week_global/ICON/build_dir/experiments/FST_RF_R2B8_year
set -euo pipefail

EXP_DIR="${1:?Usage: $0 <EXPERIMENT_DIR> [KEEP]}"
KEEP="${2:-2}"
WORK="${EXP_DIR%/}/work"
if [[ ! -d "$WORK" ]]; then
    echo "Error: no work directory ${WORK}" >&2
    exit 1
fi
if (( KEEP < 1 )); then
    echo "Error: KEEP must be at least 1, the restart the next chunk starts from" >&2
    exit 1
fi

mapfile -t STAMPS < <(
    find "$WORK" -maxdepth 2 -name '*_restart_atm_*Z.mfr' -printf '%f\n' \
        | sed -E 's/.*_restart_atm_([0-9]{8}T[0-9]{6}Z)\.mfr$/\1/' | sort -u
)
N=${#STAMPS[@]}
if (( N <= KEEP )); then
    echo "${N} restart(s) in ${WORK}, nothing to delete"
    exit 0
fi
echo "keeping ${STAMPS[*]:N-KEEP}"
for STAMP in "${STAMPS[@]:0:N-KEEP}"; do
    find "$WORK" -maxdepth 2 -name "*_restart_atm_${STAMP}.mfr" -prune -print -exec rm -rf {} +
done
