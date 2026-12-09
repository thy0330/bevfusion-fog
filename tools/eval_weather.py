"""Evaluate a BEVFusion checkpoint under a physically-parameterized synthetic
weather corruption (rain rate in mm/hr, visibility in meters), applied to a
chosen modality only (lidar / camera / both). Used to sweep CWA rainfall /
visibility standards and locate each modality's collapse point.

Usage:
    python tools/eval_weather.py <config> <checkpoint> \
        --rain-rate 40 --visibility 10000 --apply-to lidar \
        --tag "rain:大雨(40mm/hr)" --out-json sweep.json
"""
import argparse
import copy
import json
import os

import torch
from mmcv import Config
from mmcv.parallel import MMDataParallel
from mmcv.runner import load_checkpoint, wrap_fp16_model
from torchpack.utils.config import configs

from mmdet3d.apis import single_gpu_test
from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_model
from mmdet3d.utils import recursive_eval


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("checkpoint")
    p.add_argument("--rain-rate", type=float, default=0.0, help="mm/hr, 0 = no rain")
    p.add_argument("--visibility", type=float, default=None, help="meters, omit = no fog")
    p.add_argument("--apply-to", choices=["both", "lidar", "camera"], default="both")
    p.add_argument("--eval", type=str, nargs="+", default=["bbox"])
    p.add_argument("--tag", type=str, required=True, help="human-readable condition label")
    p.add_argument("--out-json", type=str, required=True)
    return p.parse_args()


def insert_weather_transform(pipeline, rain_rate, visibility, apply_to):
    pipeline = copy.deepcopy(pipeline)
    anchor_types = ["LoadRadarPointsMultiSweeps", "LoadPointsFromMultiSweeps", "LoadMultiViewImageFromFiles"]
    insert_at = 0
    for i, step in enumerate(pipeline):
        if step.get("type") in anchor_types:
            insert_at = i + 1
    pipeline.insert(
        insert_at,
        dict(type="WeatherSimulation", rain_rate=rain_rate, visibility=visibility, apply_to=apply_to, seed=0),
    )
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
        cfg.data.test.pipeline = insert_weather_transform(
            cfg.data.test.pipeline, args.rain_rate, args.visibility, args.apply_to
        )

    dataset = build_dataset(cfg.data.test)
    data_loader = build_dataloader(
        dataset,
        samples_per_gpu=samples_per_gpu,
        workers_per_gpu=cfg.data.workers_per_gpu,
        dist=False,
        shuffle=False,
    )

    cfg.model.train_cfg = None
    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    fp16_cfg = cfg.get("fp16", None)
    if fp16_cfg is not None:
        wrap_fp16_model(model)
    checkpoint = load_checkpoint(model, args.checkpoint, map_location="cpu")
    if "CLASSES" in checkpoint.get("meta", {}):
        model.CLASSES = checkpoint["meta"]["CLASSES"]
    else:
        model.CLASSES = dataset.CLASSES

    model = MMDataParallel(model, device_ids=[0])
    outputs = single_gpu_test(model, data_loader)

    eval_kwargs = cfg.get("evaluation", {}).copy()
    for key in ["interval", "tmpdir", "start", "gpu_collect", "save_best", "rule", "pipeline"]:
        eval_kwargs.pop(key, None)
    eval_kwargs.update(dict(metric=args.eval))
    metrics = dataset.evaluate(outputs, **eval_kwargs)

    record = {
        "tag": args.tag,
        "config": args.config,
        "checkpoint": args.checkpoint,
        "rain_rate": args.rain_rate,
        "visibility": args.visibility,
        "apply_to": args.apply_to,
        "mAP": metrics.get("object/map"),
        "NDS": metrics.get("object/nds"),
    }
    print(json.dumps(record, indent=2))

    existing = []
    if os.path.exists(args.out_json):
        with open(args.out_json) as f:
            existing = json.load(f)
    existing = [r for r in existing if r["tag"] != args.tag]
    existing.append(record)
    with open(args.out_json, "w") as f:
        json.dump(existing, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
