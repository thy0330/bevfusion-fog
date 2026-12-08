# Fog-Aware Dynamic Fusion Reweighting for BEVFusion

**BEVFusion 霧況崩潰分析與特徵導向動態權重調整** — TANET 2026 (oral)

Hui-Yuan Tan, advised by Prof. Yung-Yao Chen, National Taiwan University of Science and Technology (NTUST)

Camera–LiDAR fusion models such as [BEVFusion](https://github.com/mit-han-lab/bevfusion) are trained on clear-weather data. In dense fog the camera branch degrades sharply, and the fused model can end up **worse than LiDAR alone**. This repo:

1. **Simulates fog and rain** on nuScenes camera + LiDAR data, parameterized by Taiwan CWA (中央氣象署) official visibility and rainfall standards.
2. **Locates the collapse point** of each modality and the visibility at which fusion loses its advantage over LiDAR-only.
3. **Reweights the camera branch at test time** using a *health ratio*: the camera BEV feature's std relative to its clean baseline. This needs **no retraining, no extra sensor and no ground-truth visibility**.

<!-- TODO: 確認下面的數字和論文一致 -->
> In the paper, the Proxy (health-ratio) strategy beat Static fusion at all 6 tested visibility levels, with mAP gains from +0.6% to +2.7%.

---

## Results

### Fusion collapses in fog, not in rain
![fusion superiority](results/figures/main/fusion_superiority.png)

Across the whole CWA rain range (0–130 mm/hr), fused mAP drops by only ~4.5% and stays above LiDAR-only. In fog, fusion's edge narrows as visibility approaches ~80 m.

### The health ratio tracks visibility
![health ratio](results/figures/main/health_ratio_calibration.png)

The camera branch's feature std stays near its clean value down to ~200 m (the CWA dense-fog threshold), then collapses. That makes it a usable visibility proxy that is computed from the model itself.

### Static vs. Oracle vs. Proxy
![static oracle proxy](results/figures/main/final_Sta_Ora_Pro.png)

- **Static**: original BEVFusion (camera weight = 1.0)
- **Oracle**: uses the true visibility to choose the camera weight
- **Proxy (ours)**: uses only the health ratio

Proxy performs close to Oracle without knowing the true visibility. Held-out, 26-scene and 8-seed versions of this experiment, plus t-test tables, are in [`results/figures/supplementary/`](results/figures/supplementary/).

All evaluations use the nuScenes-mini val split (81 samples) with the official pretrained BEVFusion checkpoints.

---

## Repository structure

The folder layout mirrors BEVFusion's, so the files can be copied straight into a BEVFusion checkout.

```
bevfusion-fog/
├── mmdet3d/datasets/pipelines/
│   ├── weather_sim.py            # WeatherSimulation transform (fog / rain, CWA-parameterized)
│   └── __init__.py               # original BEVFusion __init__ + one line registering weather_sim
├── tools/
│   ├── eval_weather.py           # evaluate a checkpoint under given rain rate / visibility
│   ├── probe_fuser_features.py   # measure camera / LiDAR BEV feature stats entering ConvFuser
│   ├── eval_reweighted_fusion.py # evaluate with a fixed camera / LiDAR weight
│   ├── dynamic_fusion_controller.py  # visibility / health ratio -> camera weight (forward hook)
│   └── visualize_rain_fog_params.py  # image examples of the simulated weather
├── scripts/                      # experiment sweeps (bash)
├── analysis/                     # collapse-point analysis and plots
├── results/
│   ├── figures/main/             # figures shown above
│   ├── figures/supplementary/
│   └── data/                     # raw sweep results (JSON)
└── env_versions.txt              # full working environment (pip freeze)
```

## Environment

Tested on Ubuntu 22.04 (WSL2) with an RTX 4060 Laptop GPU.

| Package | Version |
|---|---|
| Python | 3.8.20 |
| PyTorch | 1.10.2 + CUDA 11.3 |
| mmcv-full | 1.4.0 |
| mmdet | 2.20.0 |
| nuscenes-devkit | 1.1.11 |
| gcc for CUDA ops | 9.5 |

For the full list, see [`env_versions.txt`](env_versions.txt).

## Usage

**1. Set up BEVFusion** at the tested commit, then follow its instructions to install, prepare nuScenes and download the pretrained checkpoints:

```bash
git clone https://github.com/mit-han-lab/bevfusion.git ~/bevfusion
cd ~/bevfusion
git checkout 326653dc06e0938edf1aae7d01efcd158ba83de5
```

**2. Copy this repo's files into it:**

```bash
git clone https://github.com/<your-username>/bevfusion-fog.git
cp -r bevfusion-fog/mmdet3d bevfusion-fog/tools ~/bevfusion/
```

**3. Run the experiments.** The scripts assume BEVFusion is at `~/bevfusion` and the conda env is called `bevfusionfinal`. To use other paths, set `BEVFUSION_ROOT` / `CONDA_SH`.

```bash
bash bevfusion-fog/scripts/run_weather_extremes.sh   # single-modality collapse sweep
bash bevfusion-fog/scripts/run_fused_joint_sweep.sh  # fused model, both sensors corrupted
bash bevfusion-fog/scripts/run_probe_sweep.sh        # camera feature health vs. visibility
bash bevfusion-fog/scripts/run_reweight_sweep.sh     # fixed camera-weight sweep
```

Results are written as JSON to the BEVFusion root. To plot them, run the scripts in `analysis/` from the same folder, e.g. `python /path/to/bevfusion-fog/analysis/analyze_switch_point.py`.

You can check the controller on its own, without a GPU or dataset:

```bash
python tools/dynamic_fusion_controller.py
```

## Limitations

- The weather simulation is a simplified model built on established fog/rain simulation methods (Koschmieder's law for camera fog; attenuation, backscatter and range-dependent dropout for LiDAR). It is not a validated physical replica.
- The reweighting is applied after training. ConvFuser's BatchNorm was calibrated on unweighted inputs, which is why the camera weight is floored at 0.5 rather than 0.
- Experiments use nuScenes-mini.

## Citation

```
Hui-Yuan Tan, ..., Yung-Yao Chen. "BEVFusion 霧況崩潰分析與特徵導向動態權重調整."
TANET 2026.
```
<!-- TODO: 補上完整作者名單與頁碼 -->

## Acknowledgements

Built on [BEVFusion](https://github.com/mit-han-lab/bevfusion) (MIT HAN Lab, Apache-2.0). The original BEVFusion code is not included here.
