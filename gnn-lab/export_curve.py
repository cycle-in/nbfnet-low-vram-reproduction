"""export_curve.py — 从 train_state.json 生成可公开的训练曲线（CSV + Markdown）。

开源用途：完整公开逐轮 valid MRR 与 lr 日程，不做任何挑选。
重跑时机：每轮结束后或训练完成时（幂等，直接覆盖输出）。

指标来源优先级（2026-11-28 升级）：
  1. train_state.json 的 mrrs（训练进程内评估）
  2. 运行目录的 metric_epoch_*_valid.json（eval_ckpt.py 独立补测——
     用于轮内评估失败/OOM 而丢失的轮次，如 epoch 14；补测是确定性重评估，
     与训练内评估同代码同协议，结果可逐位对齐）
这样运行中的 train_state 被覆盖也不会丢补测值，eval 失败的轮次自动回填。

用法（在 NBFNet-official 目录、任一装有 torch 的环境）：
    python export_curve.py --run-dir ab_test/armB-20261122
"""
import argparse
import glob
import json
import math
import os
import re
import time

BASE_LR = 5e-3
ETA_MIN = 5e-4
COS_START, COS_END = 6, 20
TOTAL_EPOCHS = 20


def cosine_lr(epoch):
    span = COS_END - COS_START
    t = min(max(epoch - COS_START, 0), span)
    return ETA_MIN + (BASE_LR - ETA_MIN) * 0.5 * (1.0 + math.cos(math.pi * t / span))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args()
    run = args.run_dir
    state = json.load(open(os.path.join(run, "train_state.json"), encoding="utf-8"))
    mrrs = state.get("mrrs", {})
    cos = state.get("cosine") or {}

    # 补测回填：metric_epoch_*_valid.json（eval_ckpt.py 独立补测产物）
    backfills = {}
    for jf in glob.glob(os.path.join(run, "metric_epoch_*_valid.json")):
        try:
            d = json.load(open(jf, encoding="utf-8"))
            m = re.search(r"model_epoch_(\d+)\.pth", d.get("ckpt", ""))
            if m:
                ep = int(m.group(1))
                if str(ep) not in mrrs:
                    backfills[ep] = float(d["metric"]["mrr"])
        except Exception:
            pass

    rows = []
    for ep in range(1, TOTAL_EPOCHS + 1):
        # model_epoch_N 由 meter.epoch_id = N-1 的 pass 训练产生，lr 按 N-1 取（与 resume_train 一致）
        lr = cosine_lr(ep - 1)
        if cos.get("start_epoch") is not None and ep >= cos["start_epoch"]:
            lr = cosine_lr(ep - 1)
        ckpt = os.path.join(run, "model_epoch_%d.pth" % ep)
        done = os.path.exists(ckpt)
        ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(ckpt))) if done else ""
        if str(ep) in mrrs:
            v, src = round(mrrs[str(ep)], 6), "train_state"
        elif ep in backfills:
            v, src = round(backfills[ep], 6), "backfill(eval_ckpt)"
        else:
            v, src = "", ("pending" if done else "—")
        rows.append({
            "epoch": ep,
            "checkpoint": "model_epoch_%d.pth" % ep,
            "valid_mrr": v,
            "lr": "%.4e" % lr,
            "finished_at": ts,
            "source": src,
        })

    csv_path = os.path.join(run, "training_curve.csv")
    with open(csv_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("epoch,checkpoint,valid_mrr,lr,finished_at,source\n")
        for r in rows:
            fh.write("%d,%s,%s,%s,%s,%s\n" % (r["epoch"], r["checkpoint"], r["valid_mrr"], r["lr"], r["finished_at"], r["source"]))

    md_path = os.path.join(run, "training_curve.md")
    with open(md_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("# NBFNet 复刻训练曲线（FB15k-237, armB）\n\n")
        fh.write("> 逐轮 valid MRR 全量公开，无挑选；选择规则 = valid 最高检查点；test 只在最终报一次。\n")
        fh.write("> lr 日程：epoch 1-6 恒定 5e-3，6→20 余弦退火至 5e-4（平台期规则触发，见 TEST_PROTOCOL.md）。\n")
        fh.write("> 崩溃与续训事件完整记录见 run_log.md；每轮检查点原子写入并归档（SHA256 见 archive/manifest.txt）。\n")
        fh.write("> 标注 ✚ 的轮次 = 轮内评估失败（详见 run_log），由 eval_ckpt.py 独立进程确定性补测，数值与训练内评估同协议。\n\n")
        fh.write("| epoch | 检查点 | valid MRR | lr | 完成时间 | 来源 |\n|---|---|---|---|---|---|\n")
        for r in rows:
            mrr = r["valid_mrr"] if r["valid_mrr"] != "" else "（进行中）"
            mark = " ✚" if r["source"].startswith("backfill") else ""
            fh.write("| %d | %s | %s%s | %s | %s | %s |\n" % (
                r["epoch"], r["checkpoint"], mrr, mark, r["lr"], r["finished_at"] or "—", r["source"]))
    print("written:", csv_path)
    print("written:", md_path)


if __name__ == "__main__":
    main()
