"""analyze_audit.py — 作弊审计分析：确定性核对 + bootstrap CI + 按关系分解。

用法：
    python analyze_audit.py --audit audit_epoch_11_test.json \
        --expect 0.41778475046157837 --raw fb15k237_test.txt --relation-breakdown
"""
import argparse
import json

import numpy as np


def bootstrap_ci(rr, n=10000, seed=42):
    rng = np.random.default_rng(seed)
    rr = np.asarray(rr, dtype=np.float64)
    N = rr.shape[0]
    means = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, N, N)
        means[i] = rr[idx].mean()
    return float(rr.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", required=True)
    ap.add_argument("--expect", type=float, default=None, help="既有关键 JSON 里的聚合 MRR（确定性核对）")
    ap.add_argument("--raw", default="", help="原始 split 文件（按关系分解用）")
    ap.add_argument("--relation-breakdown", action="store_true")
    args = ap.parse_args()

    d = json.load(open(args.audit, encoding="utf-8"))
    ranks = d["ranks"]
    agg = d["aggregate"]
    print("=== 确定性核对 ===")
    print("audit 聚合 MRR: %.17g" % agg["mrr"])
    if args.expect is not None:
        diff = abs(agg["mrr"] - args.expect)
        print("既有 JSON MRR : %.17g" % args.expect)
        print("绝对差: %.3e  ->  %s" % (diff, "逐位一致 ✓" if diff == 0 else ("fp 噪声内 ✓" if diff < 5e-4 else "!! 不一致，需人工排查")))

    n = len(ranks)
    print("\n=== 查询规模 ===")
    print("num_queries = %d" % n)
    import os
    if args.raw and os.path.exists(args.raw):
        rows = sum(1 for _ in open(args.raw, encoding="utf-8") if _.strip())
        print("原始行数 = %d（×2 = %d）%s" % (rows, rows * 2, "✓ 对齐" if n == rows * 2 else "!! 不对齐"))

    rr = np.asarray([1.0 / r for r in ranks], dtype=np.float64)
    print("\n=== rank 分布 ===")
    print("H@1(即 rank=1 占比) = %.6f" % (np.mean(np.asarray(ranks) == 1)))
    print("中位 rank = %d" % np.median(np.asarray(ranks)))
    print("MRR = %.6f" % rr.mean())

    mean, lo, hi = bootstrap_ci(rr)
    print("\n=== bootstrap 95%% CI（10000 次重采样）===")
    print("MRR = %.6f  [%.6f, %.6f]  宽度 %.6f" % (mean, lo, hi, hi - lo))

    if args.relation_breakdown and args.raw and os.path.exists(args.raw):
        rows = [line.rstrip("\n").split("\t") for line in open(args.raw, encoding="utf-8") if line.strip()]
        if n != len(rows) * 2:
            print("\n!! rank 数与行数×2 不符，跳过按关系分解")
            return
        per_rel = {}
        for i, (h, r, t) in enumerate(rows):
            s = 0.5 * (1.0 / ranks[2 * i] + 1.0 / ranks[2 * i + 1])
            per_rel.setdefault(r, []).append(s)
        stats = sorted(((np.mean(v), len(v), r) for r, v in per_rel.items()))
        print("\n=== 按关系分解（MRR，全部 %d 种关系）===" % len(stats))
        print("最差 8 个：")
        for m, c, r in stats[:8]:
            print("   %.4f  n=%-5d %s" % (m, c, r))
        print("最好 8 个：")
        for m, c, r in stats[-8:][::-1]:
            print("   %.4f  n=%-5d %s" % (m, c, r))
        w = np.asarray([s[0] for s in stats], dtype=np.float64)
        print("关系间 MRR: mean=%.4f std=%.4f min=%.4f max=%.4f" % (w.mean(), w.std(), w.min(), w.max()))


if __name__ == "__main__":
    main()
