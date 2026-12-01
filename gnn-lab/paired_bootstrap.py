"""gnn-lab/paired_bootstrap.py — 配对 bootstrap：集成增益是否超出噪声。

问题：直接管线的 blend 是确定性的，"重跑一遍"只能得到同一个数，回答不了
"+0.0015 是真增益还是噪声"。

做法：
  1. 对 valid 的每条查询，分别算"含跨范式成员"与"不含"的 reciprocal rank
  2. 逐条配对差值 d_i = mrr_i^with − mrr_i^without
  3. 对 d_i 做 10000 次有放回重采样 → 得到均值的 95% 置信区间
  4. 另做 5 折：每折单独算 delta，看符号是否稳定

前置审计（本脚本外）：
  * 直接前向两次逐位一致（确定性 ✓）
  * 缓存分数与直接前向的聚合 MRR 差 0.0001（fp16 精度）
  * 逐条 rank 会有少量翻转 → 这是本分析已知的噪声底

    python paired_bootstrap.py --member compgcn --w 0.30
    python paired_bootstrap.py --member nbfnet   --w 0.10
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "tensorlogic-lab" / "tensorlogic-main" / "examples"))

import fb15k237_benchmark as B  # noqa: E402

DEV = "cuda"
DATA = HERE.parent / "tensorlogic-lab" / "tensorlogic-main" / "data" / "fb15k237"
CACHE = HERE / "cache"
DENSE = ["sched30_r900", "r1000_14ep", "r1000_6ep", "r900_s7", "r800_s13"]
BATCH = 512


def zs(x):
    return (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--member", default="compgcn")
    ap.add_argument("--member2", default="")
    ap.add_argument("--w2", type=float, default=0.10)
    ap.add_argument("--w", type=float, default=0.30)
    ap.add_argument("--boot", type=int, default=10000)
    args = ap.parse_args()

    ds = B.FB15k237Dataset(str(DATA))
    triples = ds.valid
    all_true = torch.cat([ds.train, ds.valid, ds.test], 0).tolist()
    hr_to_t, rt_to_h = B.build_filter_dicts(all_true)

    members = [args.member] + ([args.member2] if args.member2 else [])
    have = [n for n in DENSE + members if (CACHE / f"{n}_valid_tail.pt").exists()]
    assert args.member in have, f"{args.member} 缓存缺失"
    T = {n: torch.load(CACHE / f"{n}_valid_tail.pt", map_location="cpu") for n in have}
    H = {n: torch.load(CACHE / f"{n}_valid_head.pt", map_location="cpu") for n in have}

    m = triples.shape[0]
    n_ent = T[have[0]].shape[1]
    nd = len([n for n in DENSE if n in have])
    w_with = {n: (1 - args.w - (args.w2 if args.member2 else 0)) / nd for n in DENSE if n in have} | {args.member: args.w}
    if args.member2:
        w_with[args.member2] = args.w2
    w_without = {n: 1.0 / nd for n in DENSE if n in have}

    mrr_with = np.zeros(m, dtype=np.float64)
    mrr_wo = np.zeros(m, dtype=np.float64)

    for s in range(0, m, BATCH):
        b = triples[s:s + BATCH].to(DEV)
        h, r, t = b[:, 0], b[:, 1], b[:, 2]
        k = b.shape[0]
        hc, rc, tc = h.tolist(), r.tolist(), t.tolist()
        for direction in ("t", "h"):
            key0, key1 = (hc, rc) if direction == "t" else (rc, tc)
            target = tc if direction == "t" else hc
            table = hr_to_t if direction == "t" else rt_to_h
            src = T if direction == "t" else H
            # head 方向跨范式成员不投票（head 未训练，见 s2_interim_ensemble.md）
            active_with = {n: w for n, w in w_with.items()
                           if direction == "t" or n in DENSE}
            active_wo = {n: w for n, w in w_without.items()}
            sc = {n: zs(src[n][s:s + k].to(DEV).float()) for n in have}
            rows, cols = [], []
            for i in range(k):
                for x in table.get((key0[i], key1[i]), ()):
                    if x != target[i]:
                        rows.append(i); cols.append(x)
            ar = torch.arange(k, device=DEV)
            tgt = t if direction == "t" else h
            for active, out in ((active_with, mrr_with), (active_wo, mrr_wo)):
                sc_ = torch.zeros(k, n_ent, device=DEV)
                tot = sum(active.values())
                for n, w in active.items():
                    sc_ += (w / tot) * sc[n]
                if rows:
                    sc_[torch.tensor(rows, device=DEV), torch.tensor(cols, device=DEV)] = float("-inf")
                rk = (sc_ > sc_[ar, tgt].unsqueeze(1)).sum(1) + 1
                out[s:s + k] += (1.0 / rk.float().cpu().numpy()) / 2.0   # 两方向各占一半
    
    d = mrr_with - mrr_wo
    rng = np.random.default_rng(0)
    boot = np.array([d[rng.integers(0, m, m)].mean() for _ in range(args.boot)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p_le0 = float((boot <= 0).mean())

    print(f"成员 {args.member} w={args.w}")
    print(f"  MRR without = {mrr_wo.mean():.4f}")
    print(f"  MRR with    = {mrr_with.mean():.4f}")
    print(f"  Δ = {d.mean():+.5f}   95% CI [{lo:+.5f}, {hi:+.5f}]  P(Δ≤0)={p_le0:.3f}")
    print(f"  逐条差值: mean={d.mean():+.5f} std={d.std():.4f} "
          f"胜/平/负 = {(d>0).sum()}/{(d==0).sum()}/{(d<0).sum()}")

    k = 5
    folds = np.array_split(np.arange(m), k)
    print("  分折 delta:", end=" ")
    signs = []
    for f in folds:
        df = d[f].mean()
        signs.append(np.sign(df))
        print(f"{df:+.5f}", end="  ")
    print(f"\n  同号 {int(np.abs(sum(signs)))}/{k}")


if __name__ == "__main__":
    main()

