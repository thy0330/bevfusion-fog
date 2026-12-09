"""Show, side by side, the original nuScenes CAM_FRONT image and what
mmdet3d/datasets/pipelines/weather_sim.py::WeatherSimulation actually
produces for two specific CWA-calibrated conditions:
  - 大豪雨 (extremely torrential rain): rain_rate = 90 mm/hr
  - 濃霧 (dense fog): visibility = 100 m
This is exactly the image tensor the model receives as input -- not a
mockup.
"""
import argparse
import copy

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mmcv import Config
from torchpack.utils.config import configs

from mmdet3d.datasets import build_dataset
from mmdet3d.datasets.pipelines import Compose
from mmdet3d.utils import recursive_eval


def build_raw_pipeline(cfg):
    keep_types = {
        "LoadMultiViewImageFromFiles", "LoadPointsFromFile",
        "LoadPointsFromMultiSweeps", "LoadRadarPointsMultiSweeps", "LoadAnnotations3D",
    }
    return [s for s in cfg.data.test.pipeline if s.get("type") in keep_types]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--sample-idx", type=int, default=5)
    parser.add_argument("--out", default="rain_fog_param_comparison.png")
    args = parser.parse_args()

    configs.load(args.config, recursive=True)
    cfg = Config(recursive_eval(configs), filename=args.config)
    cfg.data.test.test_mode = True

    dataset = build_dataset(cfg.data.test)
    raw_steps = build_raw_pipeline(cfg)

    conditions = [
        ("original\n(no corruption)", dict(rain_rate=0.0, visibility=None)),
        ("大豪雨 extremely torrential rain\nrain_rate = 90 mm/hr\n(CWA: 3hr-accum >= 200mm)", dict(rain_rate=90.0, visibility=None)),
        ("濃霧 dense fog\nvisibility = 100 m\n(CWA dense-fog threshold: <200m)", dict(rain_rate=0.0, visibility=100.0)),
    ]

    results_template = dataset.get_data_info(args.sample_idx)
    for key in ["img_fields", "bbox3d_fields", "pts_mask_fields", "pts_seg_fields", "bbox_fields", "mask_fields", "seg_fields"]:
        results_template[key] = []

    fig, axes = plt.subplots(2, len(conditions), figsize=(6 * len(conditions), 8.5))

    for col, (label, params) in enumerate(conditions):
        steps = copy.deepcopy(raw_steps)
        if params["rain_rate"] > 0 or params["visibility"] is not None:
            steps.append(dict(type="WeatherSimulation", apply_to="camera", seed=0, **params))
        pipeline = Compose(steps)
        data = pipeline(copy.deepcopy(results_template))

        img_front = np.array(data["img"][0])  # CAM_FRONT
        axes[0, col].imshow(img_front)
        axes[0, col].set_title(label, fontsize=10)
        axes[0, col].axis("off")

        # zoomed crop to show the corruption texture up close
        h, w = img_front.shape[:2]
        crop = img_front[h // 3 : h // 3 + 120, w // 3 : w // 3 + 200]
        axes[1, col].imshow(crop)
        axes[1, col].set_title("zoomed crop (same region)", fontsize=9)
        axes[1, col].axis("off")

    fig.suptitle(
        "What the model actually sees: original vs. synthetic weather-corrupted CAM_FRONT input\n"
        "(mmdet3d/datasets/pipelines/weather_sim.py -- Koschmieder fog model / procedural rain-streak model)",
        fontsize=12,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(args.out, dpi=140)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
