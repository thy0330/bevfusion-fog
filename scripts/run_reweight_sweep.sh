#!/bin/bash
set -e
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate bevfusionfinal
cd "${BEVFUSION_ROOT:-$HOME/bevfusion}"

CFG=configs/nuscenes/det/transfusion/secfpn/camera+lidar/swint_v0p075/convfuser.yaml
CKPT=pretrained/bevfusion-det.pth
OUT=reweight_sweep.json
rm -f "$OUT"

for vis in 100 50; do
    for cw in 1.0 0.75 0.5 0.25 0.1 0.0; do
        echo "=== vis=${vis}m camera_weight=${cw} ==="
        python tools/eval_reweighted_fusion.py "$CFG" "$CKPT" --visibility "$vis" --camera-weight "$cw" --lidar-weight 1.0 \
            --tag "reweight_vis${vis}m_cw${cw}" --out-json "$OUT" 2>&1 | tail -15
    done
done

echo ALL DONE
cat "$OUT"
