#!/bin/bash
set -e
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate bevfusionfinal
cd "${BEVFUSION_ROOT:-$HOME/bevfusion}"

LIDAR_CFG=configs/nuscenes/det/transfusion/secfpn/lidar/voxelnet_0p075.yaml
LIDAR_CKPT=pretrained/lidar-only-det.pth
CAM_CFG=configs/nuscenes/det/centerhead/lssfpn/camera/256x704/swint/default.yaml
CAM_CKPT=pretrained/camera-only-det.pth
FUSED_CFG=configs/nuscenes/det/transfusion/secfpn/camera+lidar/swint_v0p075/convfuser.yaml
FUSED_CKPT=pretrained/bevfusion-det.pth

OUT_SOLO=weather_extremes_finegrain.json
OUT_FUSED=weather_fused_joint_finegrain.json
rm -f "$OUT_SOLO" "$OUT_FUSED"

for vis in 60 70 80 90; do
    echo "=================================================="
    echo "visibility=${vis}m"
    echo "=================================================="
    python tools/eval_weather.py "$LIDAR_CFG" "$LIDAR_CKPT" --visibility "$vis" --apply-to lidar \
        --tag "vis_L_finegrain_${vis}m" --out-json "$OUT_SOLO" 2>&1 | tail -10
    python tools/eval_weather.py "$CAM_CFG" "$CAM_CKPT" --visibility "$vis" --apply-to camera \
        --tag "vis_C_finegrain_${vis}m" --out-json "$OUT_SOLO" 2>&1 | tail -10
    python tools/eval_weather.py "$FUSED_CFG" "$FUSED_CKPT" --visibility "$vis" --apply-to both \
        --tag "fusedboth_vis_finegrain_${vis}m" --out-json "$OUT_FUSED" 2>&1 | tail -10
done

echo "ALL DONE"
cat "$OUT_SOLO"
cat "$OUT_FUSED"
