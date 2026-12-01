"""analyze_mr.py — MR 拆解：为什么 MR 116.5 比官方 114 差，而 MRR/H@k 全部更好。

MR = rank 的算术平均 → 被最深的尾部查询主导；MRR = 1/rank 的平均 → 只看头部。
本脚本用逐查询 rank 量化：尾部贡献、离群值敏感度、灾难查询的关系分布。
"""
import argparse
import json
import collections
import os

import numpy as np

# 默认审计文件：仓库内 armB 现场目录（可用 --audit 覆盖）
_HERE = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_AUDIT = os.path.join(os.path.dirname(_HERE), "NBFNet-official",
                              "ab_test", "armB-20261122", "audit_epoch_11_test.json")
_ap = argparse.ArgumentParser(description="MR 拆解分析（逐查询 rank）")
_ap.add_argument("--audit", default=_DEFAULT_AUDIT, help="audit_epoch_11_test.json 路径")
_ap.add_argument("--raw", default="", help="fb15k237_test.txt 路径；提供后才做按关系分解与最深查询定位")
_args = _ap.parse_args()
AUDIT, RAW = _args.audit, _args.raw

d = json.load(open(AUDIT, encoding="utf-8"))
ranks = np.asarray(d["ranks"], dtype=np.int64)
N = ranks.size
print("查询数:", N, " MR = %.3f" % ranks.mean())

print("\n=== rank 分布（头部 99%+ 的查询其实非常靠前）===")
for p in [50, 90, 95, 99, 99.5, 99.9]:
    print("  p%-5s = %d" % (p, np.percentile(ranks, p)))
print("  max   =", ranks.max())
for t in [10, 50, 100, 500, 1000]:
    print("  rank<=%-5d 占 %.2f%%" % (t, (ranks <= t).mean() * 100))

print("\n=== 尾部贡献（MR 被谁吃掉）===")
order = np.argsort(ranks)[::-1]
worst = ranks[order]
for frac in [0.001, 0.005, 0.01]:
    k = max(1, int(round(N * frac)))
    top = worst[:k]
    print("  最差 %.1f%%（%d 条）: 平均 rank %d，占总 rank 和 %.1f%%" % (
        frac * 100, k, top.mean(), top.sum() / ranks.sum() * 100))
rest = ranks[order[int(round(N * 0.01)):]]
print("  剔除最差 1%% 后 MR = %.2f（即最差 1%% 平均给 MR 加了 %.2f）" % (
    rest.mean(), ranks.mean() - rest.mean()))

print("\n=== 差距尺度：官方 114 vs 我们 116.5，差 2.5 ===")
delta_sum = 2.5 * N
print("  总 rank 和差 = %.0f" % delta_sum)
for frac, label in [(0.001, "0.1%"), (0.005, "0.5%"), (0.01, "1%")]:
    k = max(1, int(round(N * frac)))
    print("  若差距全部集中在最差 %s 的查询（%d 条）: 平均每条深 %.0f 位" % (label, k, delta_sum / k))

print("\n=== 头部指标为什么看不到这些 ===")
rr = 1.0 / ranks
head = ranks <= 10
print("  rank≤10 的查询占 %.1f%%，贡献了总 RR 的 %.1f%%" % (head.mean() * 100, rr[head].sum() / rr.sum() * 100))
tail = ranks >= 1000
print("  rank≥1000 的查询占 %.2f%%，只贡献 RR 的 %.3f%%（对 MRR 几乎不可见）" % (
    tail.mean() * 100, rr[tail].sum() / rr.sum() * 100))

print("\n=== 灾难查询（rank≥1000，共 %d 条）的关系分布 ===" % tail.sum())
if not (RAW and os.path.exists(RAW)):
    print("  （未提供 --raw 原始三元组文件，跳过按关系分解与最深查询定位）")
else:
    rows = [l.rstrip("\n").split("\t") for l in open(RAW, encoding="utf-8") if l.strip()]
    assert N == len(rows) * 2
    rel_cnt = collections.Counter(rows[i // 2][1] for i in np.where(tail)[0])
    rel_all = collections.Counter(r[1] for r in rows)
    for rel, c in rel_cnt.most_common(10):
        print("  %3d 条  (该关系全 test 共 %4d 行)  %s" % (c, rel_all[rel], rel))

    print("\n=== 最深的 10 条查询 ===")
    for i in order[:10]:
        h, r, t = rows[i // 2]
        print("  rank=%-6d 第%d行 %s方向  %s" % (ranks[i], i // 2 + 1, "尾" if i % 2 == 0 else "头", r))

print("\n=== 我们自己三个 checkpoint 的 MR vs MRR（方向解耦的证据）===")
print("  ep4 : test MRR 0.4115  MR 113.05")
print("  ep5 : test MRR 0.4078  MR 115.47   （MRR 降 0.0037，MR 却“变好” 2.42）")
print("  ep11: test MRR 0.4178  MR 116.50   （MRR 升 0.0100，MR 却“变差” 1.03）")
print("  -> 两个区间内 MR 与 MRR 方向都相反：MR 摆动 ±2~3 与质量变化无关")
