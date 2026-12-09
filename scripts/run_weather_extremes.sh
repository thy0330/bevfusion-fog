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

OUT=weather_extremes.json
rm -f "$OUT"

run() {
    local cfg=$1 ckpt=$2 rain=$3 vis=$4 apply_to=$5 tag=$6
    echo "=================================================="
    echo "TAG: $tag  (rain=$rain vis=$vis apply_to=$apply_to)"
    echo "=================================================="
    if [ "$vis" = "none" ]; then
        python tools/eval_weather.py "$cfg" "$ckpt" --rain-rate "$rain" --apply-to "$apply_to" --tag "$tag" --out-json "$OUT" 2>&1 | tail -15
    else
        python tools/eval_weather.py "$cfg" "$ckpt" --rain-rate "$rain" --visibility "$vis" --apply-to "$apply_to" --tag "$tag" --out-json "$OUT" 2>&1 | tail -15
    fi
}

# ---- Rain sweep (CWA 雨量分級, mm/hr), visibility held clear ----
# 大雨: 時雨量>=40mm | 豪雨: 3hr>=100mm(~peak) | 大豪雨: 3hr>=200mm(~peak) | 超大豪雨: 24hr>=500mm(~peak)
for pair in "0 clean" "5 light" "15 moderate" "40 heavy_CWA大雨" "60 torrential_CWA豪雨" "90 extreme_torrential_CWA大豪雨" "130 super_torrential_CWA超大豪雨"; do
    set -- $pair
    rate=$1; label=$2
    run "$LIDAR_CFG" "$LIDAR_CKPT" "$rate" none lidar "rain_L_${label}_${rate}mmhr"
    run "$CAM_CFG" "$CAM_CKPT" "$rate" none camera "rain_C_${label}_${rate}mmhr"
done

# ---- Visibility sweep (CWA 能見度/濃霧分級, meters), rain held clear ----
# 輕霧靄: >1000m | 霧: 200-1000m | 濃霧: <200m (CWA濃霧特報標準)
for pair in "10000 clear" "3000 mist_輕霧靄" "1000 mist_boundary" "500 fog_一般霧" "200 dense_fog_boundary_CWA濃霧" "100 dense_fog_severe" "50 dense_fog_extreme"; do
    set -- $pair
    vis=$1; label=$2
    run "$LIDAR_CFG" "$LIDAR_CKPT" 0 "$vis" lidar "vis_L_${label}_${vis}m"
    run "$CAM_CFG" "$CAM_CKPT" 0 "$vis" camera "vis_C_${label}_${vis}m"
done

# ---- Fused model reference points ----
run "$FUSED_CFG" "$FUSED_CKPT" 0 10000 both "fused_clean"
run "$FUSED_CFG" "$FUSED_CKPT" 130 50 both "fused_joint_extreme_超大豪雨+濃霧"

echo "ALL DONE"
cat "$OUT"
