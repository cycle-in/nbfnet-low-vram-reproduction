"""Evaluate one checkpoint on the valid split only (no training).

Why: crash-resume trains in whole epochs, and the valid evaluation that runs at
the end of an epoch lives inside the same process. If the process dies during
that evaluation, the checkpoint is already safe but the metric is lost. This
script recovers the metric without retraining.

Usage (from the armB launcher environment):
    python eval_ckpt.py --config fb15k237_b16g4.yaml --ckpt <path> --split valid
"""
import argparse
import json
import os
import sys
import time

REPO = os.environ.get("NBFNET_REPO") or os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "NBFNet-official")
sys.path.insert(0, REPO)

import torch
from torchdrug import core
from nbfnet import dataset as _dataset, layer as _layer, model as _model, task as _task, util


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="valid")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    cfg_path = args.config if os.path.isabs(args.config) else os.path.join(REPO, args.config)
    cfg = util.load_config(cfg_path, context={"gpus": [0]})
    cfg.checkpoint = args.ckpt

    print("[eval] config   %s" % cfg_path, flush=True)
    print("[eval] ckpt     %s" % args.ckpt, flush=True)
    print("[eval] split    %s" % args.split, flush=True)

    dataset = core.Configurable.load_config_dict(cfg.dataset)
    solver = util.build_solver(cfg, dataset)

    # 只做评估，不训练
    solver.model.split = args.split
    t0 = time.time()
    metric = solver.evaluate(args.split)
    dt = time.time() - t0

    out = {}
    for k, v in metric.items():
        try:
            out[k] = float(v)
        except Exception:
            out[k] = str(v)
    print("[eval] done in %.1fs" % dt, flush=True)
    print("[eval] " + json.dumps(out, ensure_ascii=False), flush=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump({"ckpt": args.ckpt, "split": args.split, "metric": out,
                       "seconds": round(dt, 1)}, fh, ensure_ascii=False, indent=2)
        print("[eval] wrote %s" % args.out, flush=True)


if __name__ == "__main__":
    main()
