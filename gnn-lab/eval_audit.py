"""eval_audit.py — 作弊审计用：确定性重评 + 逐查询 rank 捕获。

原理：monkey-patch torchdrug.tasks.reasoning.KnowledgeGraphCompletion.evaluate，
在每个 batch 上用**官方同款公式**（reasoning.py:196-201 原样）计算 rank 并捕获，
然后调用原方法产出聚合指标。捕获不消耗 RNG、不改任何数值 → 聚合结果应与
非插桩运行逐位一致（确定性证明）；捕获的逐查询 rank 用于 bootstrap CI 与按关系分解。

用法（armB 启动器环境）：
    python eval_audit.py --config config/knowledge_graph/fb15k237_b16g4.yaml \
        --ckpt <pth> --split test --out <audit.json>
输出 JSON：aggregate（应与既有 metric JSON 逐位一致）、num_queries、ranks（逐查询排名）。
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
from torchdrug.tasks import reasoning
from nbfnet import dataset as _dataset, layer as _layer, model as _model, task as _task, util  # noqa: E402

RANKS = []          # 每批一个 list（flatten 后追加）
_orig_evaluate = reasoning.KnowledgeGraphCompletion.evaluate


def _patched_evaluate(self, pred, target):
    mask, tgt = target
    with torch.no_grad():
        pos_pred = pred.gather(-1, tgt.unsqueeze(-1))
        if getattr(self, "filtered_ranking", True):
            ranking = torch.sum((pos_pred <= pred) & mask, dim=-1) + 1
        else:
            ranking = torch.sum(pos_pred <= pred, dim=-1) + 1
        RANKS.extend(ranking.detach().cpu().reshape(-1).tolist())
    return _orig_evaluate(self, pred, target)


reasoning.KnowledgeGraphCompletion.evaluate = _patched_evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="valid")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg_path = args.config if os.path.isabs(args.config) else os.path.join(REPO, args.config)
    cfg = util.load_config(cfg_path, context={"gpus": [0]})
    cfg.checkpoint = args.ckpt

    print("[audit] config %s" % cfg_path, flush=True)
    print("[audit] ckpt   %s" % args.ckpt, flush=True)
    print("[audit] split  %s" % args.split, flush=True)

    dataset = core.Configurable.load_config_dict(cfg.dataset)
    solver = util.build_solver(cfg, dataset)

    solver.model.split = args.split
    t0 = time.time()
    metric = solver.evaluate(args.split)
    dt = time.time() - t0

    agg = {}
    for k, v in metric.items():
        try:
            agg[k] = float(v)
        except Exception:
            agg[k] = str(v)

    out = {
        "ckpt": args.ckpt,
        "split": args.split,
        "aggregate": agg,
        "num_queries": len(RANKS),
        "seconds": round(dt, 1),
        "ranks": RANKS,
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False)
    with open(args.out, encoding="utf-8") as fh:  # self-check: the evidence file must be machine-loadable on write
        json.load(fh)
    print("[audit] done in %.1fs" % dt, flush=True)
    print("[audit] aggregate: %s" % json.dumps(agg), flush=True)
    print("[audit] num_queries: %d -> %s" % (len(RANKS), args.out), flush=True)


if __name__ == "__main__":
    main()
