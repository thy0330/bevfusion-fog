#!/bin/bash
set -e
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate bevfusionfinal
cd "${BEVFUSION_ROOT:-$HOME/bevfusion}"

FUSED_CFG=configs/nuscenes/det/transfusion/secfpn/camera+lidar/swint_v0p075/convfuser.yaml
FUSED_CKPT=pretrained/bevfusion-det.pth

OUT=weather_fused_joint.json
rm -f "$OUT"

run() {
    local rain=$1 vis=$2 tag=$3
    echo "=================================================="
    echo "TAG: $tag  (rain=$rain vis=$vis apply_to=both, FUSED)"
    echo "=================================================="
    if [ "$vis" = "none" ]; then
        python tools/eval_weather.py "$FUSED_CFG" "$FUSED_CKPT" --rain-rate "$rain" --apply-to both --tag "$tag" --out-json "$OUT" 2>&1 | tail -15
    else
        python tools/eval_weather.py "$FUSED_CFG" "$FUSED_CKPT" --rain-rate "$rain" --visibility "$vis" --apply-to both --tag "$tag" --out-json "$OUT" 2>&1 | tail -15
    fi
}

# Rain sweep, BOTH sensors corrupted together, visibility held clear
for pair in "0 clean" "5 light" "15 moderate" "40 heavy_CWA大雨" "60 torrential_CWA豪雨" "90 extreme_torrential_CWA大豪雨" "130 super_torrential_CWA超大豪雨"; do
    set -- $pair
    rate=$1; label=$2
    run "$rate" none "fusedboth_rain_${label}_${rate}mmhr"
done

# Visibility sweep, BOTH sensors corrupted together, rain held at 0
for pair in "10000 clear" "3000 mist" "1000 mist_boundary" "500 fog" "200 dense_fog_boundary_CWA濃霧" "100 dense_fog_severe" "50 dense_fog_extreme"; do
    set -- $pair
    vis=$1; label=$2
    run 0 "$vis" "fusedboth_vis_${label}_${vis}m"
done

echo "ALL DONE"
cat "$OUT"
