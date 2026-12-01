"""inspect_ckpt.py —— 检查 NBFNet 检查点的质量与健康度（纯 CPU，不占 GPU）。

检查项：
  1. 结构完整性：model / optimizer 键是否齐全、参数数是否一致
  2. 数值健康：NaN / Inf / 全零 / 极端值
  3. 权重统计：各层 min/max/mean/std，LayerNorm 权重应接近 1
  4. 优化器状态：Adam 的 exp_avg / exp_avg_sq 量级（异常大说明训练不稳）
  5. 两轮之间的权重漂移：相对 L2（太小=没学，太大=发散）

用法：
    python inspect_ckpt.py --ckpt <path> [--prev <path>]
"""
from __future__ import annotations

import argparse

import torch


def stats(t: torch.Tensor) -> dict:
    f = t.detach().float()
    return {
        "numel": f.numel(),
        "mean": float(f.mean()),
        "std": float(f.std()) if f.numel() > 1 else 0.0,
        "min": float(f.min()),
        "max": float(f.max()),
        "absmax": float(f.abs().max()),
        "zeros": int((f == 0).sum()),
        "nan": int(torch.isnan(f).sum()),
        "inf": int(torch.isinf(f).sum()),
    }


def summarize(name: str, state: dict):
    print(f"\n=== {name} ===")
    print(f"条目数: {len(state)}")
    total = sum(v.numel() for v in state.values() if torch.is_tensor(v))
    print(f"总参数量: {total/1e6:.3f} M")

    bad_nan = [k for k, v in state.items() if torch.is_tensor(v) and torch.isnan(v.float()).any()]
    bad_inf = [k for k, v in state.items() if torch.is_tensor(v) and torch.isinf(v.float()).any()]
    dead = [k for k, v in state.items()
            if torch.is_tensor(v) and v.numel() > 1 and not v.float().any()]
    print(f"含 NaN 的张量: {len(bad_nan)} {bad_nan[:3]}")
    print(f"含 Inf 的张量: {len(bad_inf)} {bad_inf[:3]}")
    print(f"全零张量:     {len(dead)} {dead[:3]}")

    # LayerNorm / bias 类
    ln = {k: v for k, v in state.items() if "layer_norm" in k and v.numel() > 1}
    if ln:
        print("\nLayerNorm 权重（应接近 1.0）:")
        for k, v in list(ln.items())[:6]:
            s = stats(v)
            print(f"  {k}: mean={s['mean']:.4f} std={s['std']:.4f} min={s['min']:.4f} max={s['max']:.4f}")

    # 最大的几个张量
    tens = [(k, v) for k, v in state.items() if torch.is_tensor(v) and v.numel() > 0]
    tens.sort(key=lambda kv: -kv[1].numel())
    print("\n最大的 5 个张量:")
    for k, v in tens[:5]:
        s = stats(v)
        print(f"  {k}: shape={tuple(v.shape)} mean={s['mean']:+.5f} std={s['std']:.5f} "
              f"absmax={s['absmax']:.4f} nan={s['nan']} inf={s['inf']}")


def optimizer_report(opt: dict):
    print("\n=== optimizer 状态 ===")
    print(f"顶层键: {list(opt.keys())}")
    st = opt.get("state", {})
    print(f"参数组 state 条目: {len(st)}")
    if not st:
        return
    m_keys = [k for k, v in st.items() if isinstance(v, dict) and "exp_avg" in v]
    print(f"含 exp_avg 的参数: {len(m_keys)}")
    ms, vs = [], []
    for k in m_keys:
        ms.append(float(st[k]["exp_avg"].float().abs().mean()))
        if "exp_avg_sq" in st[k]:
            vs.append(float(st[k]["exp_avg_sq"].float().mean()))
    if ms:
        print(f"exp_avg     |mean|: 平均 {sum(ms)/len(ms):.3e}  最大 {max(ms):.3e}")
    if vs:
        print(f"exp_avg_sq   mean : 平均 {sum(vs)/len(vs):.3e}  最大 {max(vs):.3e}")
    lr = opt.get("param_groups", [{}])[0].get("lr")
    print(f"学习率: {lr}")


def drift(prev: dict, cur: dict):
    print("\n=== 两轮之间的权重漂移 ===")
    common = [k for k in cur if k in prev and torch.is_tensor(cur[k]) and cur[k].numel() > 1]
    print(f"可比参数: {len(common)}")
    rows = []
    for k in common:
        a = prev[k].float()
        b = cur[k].float()
        if a.shape != b.shape:
            continue
        denom = a.norm().item()
        if denom == 0:
            continue
        rows.append((k, (b - a).norm().item() / denom, a.norm().item(), b.norm().item()))
    rows.sort(key=lambda r: -r[1])
    print("相对变化最大的 8 个:")
    for k, rel, na, nb in rows[:8]:
        print(f"  {k}: rel={rel:.4f}  |w_prev|={na:.4f} -> |w_cur|={nb:.4f}")
    if rows:
        avg = sum(r[1] for r in rows) / len(rows)
        print(f"平均相对变化: {avg:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--prev", default="")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    print(f"文件: {args.ckpt}")
    print(f"顶层键: {list(ck.keys())}")

    model = {k: v for k, v in ck["model"].items() if torch.is_tensor(v)}
    summarize("model（仅张量）", model)
    if "optimizer" in ck:
        optimizer_report(ck["optimizer"])

    if args.prev:
        prev = torch.load(args.prev, map_location="cpu", weights_only=False)
        pmodel = {k: v for k, v in prev["model"].items() if torch.is_tensor(v)}
        drift(pmodel, model)


if __name__ == "__main__":
    main()
