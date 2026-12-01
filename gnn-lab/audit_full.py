"""Full audit of one NBFNet checkpoint (and optional drift vs a previous one).

Prints per-tensor statistics, per-group summaries, dead-row detection for
relation embeddings, optimizer-moment health, and cross-checkpoint drift.
Exit code 0 if nothing looks broken, 1 if a hard problem is found.

Usage:
    python audit_full.py --ckpt <path> [--prev <path>] [--top 25]
"""
import argparse
import math
import sys

import torch


def stat(t):
    tf = t.detach().float()
    n = tf.numel()
    mean = tf.mean().item()
    std = tf.std().item() if n > 1 else 0.0
    absmax = tf.abs().max().item()
    nan = int(torch.isnan(tf).sum().item())
    inf = int(torch.isinf(tf).sum().item())
    zeros = int((tf == 0).sum().item())
    nrm = tf.norm().item()
    return dict(n=n, mean=mean, std=std, min=tf.min().item(), max=tf.max().item(),
                absmax=absmax, nan=nan, inf=inf, zero_frac=zeros / max(n, 1), norm=nrm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--prev", default="")
    ap.add_argument("--top", type=int, default=20)
    args = ap.parse_args()

    problems = []

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = ck["model"]
    print("== 文件 ==")
    print("  path      %s" % args.ckpt)
    print("  top keys  %s" % list(ck.keys()))

    total = sum(v.numel() for v in model.values() if torch.is_tensor(v))
    print("  张量 %d 个 · 参数 %.4f M" % (len(model), total / 1e6))

    print("\n== 逐张量检查（按参数量降序，前 %d）==" % args.top)
    rows = []
    for k, v in model.items():
        if not torch.is_tensor(v):
            print("  [非张量] %s = %r" % (k, v))
            continue
        s = stat(v)
        rows.append((k, tuple(v.shape), str(v.dtype), s))
        if s["nan"] or s["inf"]:
            problems.append("%s 含 NaN/Inf" % k)
        if s["zero_frac"] > 0.99:
            problems.append("%s 99%% 以上为零（死张量）" % k)
    rows.sort(key=lambda r: -r[3]["n"])
    for k, shape, dtype, s in rows[:args.top]:
        print("  %-46s %-16s %-10s mean=%+.4e std=%.4e absmax=%.4e zero=%.1f%% norm=%.3e"
              % (k, str(shape), dtype, s["mean"], s["std"], s["absmax"],
                 100 * s["zero_frac"], s["norm"]))

    print("\n== 分组汇总 ==")
    groups = {}
    for k, shape, dtype, s in rows:
        if "layer_norm" in k:
            g = "layer_norm"
        elif "relation_linear" in k:
            g = "relation_linear"
        elif "embedding" in k.lower() or "query" in k or "key" in k:
            g = "embedding/query/key"
        elif k.endswith(".weight"):
            g = "other.weight"
        elif k.endswith(".bias"):
            g = "other.bias"
        else:
            g = "other"
        groups.setdefault(g, []).append(s)
    for g, ss in sorted(groups.items()):
        n = sum(x["n"] for x in ss)
        print("  %-20s 张量 %2d · 参数 %8.3f M · |mean| %.3e · std 范围 %.3e~%.3e · absmax 最大 %.3e"
              % (g, len(ss), n / 1e6,
                 sum(abs(x["mean"]) for x in ss) / len(ss),
                 min(x["std"] for x in ss), max(x["std"] for x in ss),
                 max(x["absmax"] for x in ss)))

    # 关系嵌入死亡行检测
    print("\n== 关系矩阵死行检测 ==")
    for k, v in model.items():
        if "relation_linear" in k and torch.is_tensor(v) and v.dim() == 2 and v.shape[0] > 1000:
            row_norms = v.detach().float().norm(dim=1)
            dead = int((row_norms < 1e-6).sum().item())
            tiny = int((row_norms < 1e-3).sum().item())
            print("  %-46s 行数 %5d · 全零行 %d · 近乎为零 %d · 行范数 mean=%.3f max=%.3f"
                  % (k, v.shape[0], dead, tiny, row_norms.mean().item(), row_norms.max().item()))
            if dead:
                problems.append("%s 有 %d 行全零" % (k, dead))

    print("\n== 优化器状态 ==")
    opt = ck.get("optimizer", {})
    state = opt.get("state", {})
    pgs = opt.get("param_groups", [])
    print("  参数组 %d 个 · 有状态的参数 %d 个" % (len(pgs), len(state)))
    for pg in pgs:
        print("    lr=%r betas=%r weight_decay=%r" % (pg.get("lr"), pg.get("betas"), pg.get("weight_decay")))
    ea, easq, zero_mom = [], [], 0
    for pid, st in state.items():
        if "exp_avg" in st:
            ea.append(st["exp_avg"].detach().float().abs().mean().item())
        if "exp_avg_sq" in st:
            easq.append(st["exp_avg_sq"].detach().float().mean().item())
            if float(st["exp_avg_sq"].abs().max()) == 0.0:
                zero_mom += 1
        for name, t in st.items():
            if torch.is_tensor(t) and not torch.isfinite(t).all():
                problems.append("优化器状态 %s/%s 含 NaN/Inf" % (pid, name))
    if ea:
        print("  exp_avg    |mean| 平均 %.3e · 最大 %.3e" % (sum(ea) / len(ea), max(ea)))
    if easq:
        print("  exp_avg_sq mean 平均 %.3e · 最大 %.3e" % (sum(easq) / len(easq), max(easq)))
    print("  二阶矩全零的参数 %d 个（应为 0）" % zero_mom)
    if zero_mom:
        problems.append("%d 个参数从来没有梯度" % zero_mom)

    if args.prev:
        print("\n== 与上一检查点的漂移 ==")
        prev = torch.load(args.prev, map_location="cpu", weights_only=False)["model"]
        drifts = []
        for k, v in model.items():
            if k not in prev or not torch.is_tensor(v):
                continue
            a = prev[k].detach().float()
            b = v.detach().float()
            if a.shape != b.shape:
                continue
            d = (b - a).norm().item()
            base = a.norm().item() + 1e-12
            cos = torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
            drifts.append((d / base, cos, k, base, b.norm().item()))
        drifts.sort(reverse=True)
        print("  可比张量 %d 个 · 平均相对变化 %.4f" % (len(drifts), sum(x[0] for x in drifts) / len(drifts)))
        print("  变化最大的 8 个：")
        for rel, cos, k, na, nb in drifts[:8]:
            print("    %-44s rel=%.4f cos=%.4f |w| %.1f -> %.1f" % (k, rel, cos, na, nb))
        if drifts and drifts[0][0] > 3.0:
            problems.append("最大相对变化 %.2f 过大" % drifts[0][0])

    print("\n== 结论 ==")
    if problems:
        print("  发现 %d 个问题：" % len(problems))
        for p in problems:
            print("    - " + p)
        sys.exit(1)
    print("  未发现 NaN/Inf/死张量/死行/优化器异常")


if __name__ == "__main__":
    main()
