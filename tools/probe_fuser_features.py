"""Probe the BEVFusion ConvFuser's two input branches (camera BEV feature,
LiDAR BEV feature) to see how each branch's feature statistics change as
synthetic weather severity increases. Registers a forward hook on
model.fuser to capture the un-fused [camera_feat, lidar_feat] tensors that
mmdet3d/models/fusers/conv.py::ConvFuser.forward concatenates.
"""
import argparse
import copy
import json

import numpy as np
import torch
from mmcv import Config
from mmcv.parallel import MMDataParallel
from mmcv.runner import load_checkpoint, wrap_fp16_model
from torchpack.utils.config import configs

from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_model
from mmdet3d.utils import recursive_eval


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("checkpoint")
    p.add_argument("--visibility", type=float, default=None)
    p.add_argument("--rain-rate", type=float, default=0.0)
    p.add_argument("--tag", type=str, required=True)
    p.add_argument("--out-json", type=str, required=True)
    p.add_argument("--max-samples", type=int, default=40)
    return p.parse_args()


def insert_weather_transform(pipeline, rain_rate, visibility):
    pipeline = copy.deepcopy(pipeline)
    anchor_types = ["LoadRadarPointsMultiSweeps", "LoadPointsFromMultiSweeps", "LoadMultiViewImageFromFiles"]
    insert_at = 0
    for i, step in enumerate(pipeline):
        if step.get("type") in anchor_types:
            insert_at = i + 1
    pipeline.insert(insert_at, dict(type="WeatherSimulation", rain_rate=rain_rate, visibility=visibility, apply_to="both", seed=0))
    return pipeline


def main():
    args = parse_args()
    torch.backends.cudnn.benchmark = True
    torch.cuda.set_device(0)

    configs.load(args.config, recursive=True)
    cfg = Config(recursive_eval(configs), filename=args.config)
    cfg.model.pretrained = None
    cfg.data.test.test_mode = True
    samples_per_gpu = cfg.data.test.pop("samples_per_gpu", 1)

    if args.rain_rate > 0 or args.visibility is not None:
        cfg.data.test.pipeline = insert_weather_transform(cfg.data.test.pipeline, args.rain_rate, args.visibility)

    dataset = build_dataset(cfg.data.test)
    data_loader = build_dataloader(dataset, samples_per_gpu=samples_per_gpu, workers_per_gpu=2, dist=False, shuffle=False)

    cfg.model.train_cfg = None
    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    fp16_cfg = cfg.get("fp16", None)
    if fp16_cfg is not None:
        wrap_fp16_model(model)
    load_checkpoint(model, args.checkpoint, map_location="cpu")
    model = MMDataParallel(model, device_ids=[0])
    model.eval()

    captured = {}

    def hook(module, inputs):
        feats = inputs[0]  # list: [camera_feat, lidar_feat]
        cam, lid = feats[0], feats[1]
        captured["cam"] = cam.detach()
        captured["lid"] = lid.detach()

    handle = model.module.fuser.register_forward_pre_hook(hook)

    cam_stats, lid_stats = [], []
    n = 0
    with torch.no_grad():
        for data in data_loader:
            model(return_loss=False, rescale=True, **data)
            cam, lid = captured.get("cam"), captured.get("lid")
            if cam is None:
                continue
            cam_stats.append(dict(
                mean_abs=cam.abs().mean().item(),
                std=cam.std().item(),
                l2_per_elem=(cam.norm() / cam.numel() ** 0.5).item(),
                max_abs=cam.abs().max().item(),
            ))
            lid_stats.append(dict(
                mean_abs=lid.abs().mean().item(),
                std=lid.std().item(),
                l2_per_elem=(lid.norm() / lid.numel() ** 0.5).item(),
                max_abs=lid.abs().max().item(),
            ))
            n += 1
            if n >= args.max_samples:
                break
    handle.remove()

    def agg(stats):
        return {k: float(np.mean([s[k] for s in stats])) for k in stats[0]}

    record = {
        "tag": args.tag,
        "visibility": args.visibility,
        "rain_rate": args.rain_rate,
        "n_samples": n,
        "camera_branch": agg(cam_stats) if cam_stats else None,
        "lidar_branch": agg(lid_stats) if lid_stats else None,
    }
    print(json.dumps(record, indent=2))

    import os
    existing = []
    if os.path.exists(args.out_json):
        with open(args.out_json) as f:
            existing = json.load(f)
    existing = [r for r in existing if r["tag"] != args.tag]
    existing.append(record)
    with open(args.out_json, "w") as f:
        json.dump(existing, f, indent=2)


if __name__ == "__main__":
    main()
