#!/usr/bin/env bash
# Probe 6 identity supplement on one AWS pg instance: probe6_supp_identity.py next to probe6_unembed_bridge_4b.py,
# probe1_plato_compile_soul.py and lib_xtransfer.py.
set -euo pipefail
: "${PILOT_OUT:?}" "${PILOT_PY:?}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
"$PILOT_PY" probe6_supp_identity.py --dryrun-synthetic --out-dir "$PILOT_OUT/identity_dryrun" > "$PILOT_OUT/dryrun.log" 2>&1
echo "dry run complete"
"$PILOT_PY" probe6_supp_identity.py --out-dir "$PILOT_OUT/probe6_identity"
