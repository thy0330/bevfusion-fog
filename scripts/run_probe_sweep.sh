#!/bin/bash
set -e
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate bevfusionfinal
cd "${BEVFUSION_ROOT:-$HOME/bevfusion}"

FUSED_CFG=configs/nuscenes/det/transfusion/secfpn/camera+lidar/swint_v0p075/convfuser.yaml
FUSED_CKPT=pretrained/bevfusion-det.pth
OUT=fuser_feature_probe.json
rm -f "$OUT"

for pair in "10000 clear" "500 fog" "200 dense_fog_boundary_CWA" "100 dense_fog" "50 ext_dense_fog"; do
    set -- $pair
    vis=$1; label=$2
    echo "=== vis=$vis ($label) ==="
    python tools/probe_fuser_features.py "$FUSED_CFG" "$FUSED_CKPT" --visibility "$vis" --tag "probe_vis_${label}_${vis}m" --out-json "$OUT" --max-samples 81 2>&1 | tail -20
done

echo ALL DONE
cat "$OUT"
