"""resume_train.py —— 从已有检查点继续训练官方 NBFNet（崩溃加固 + 归档内建）。

与官方 run.py 的差异（不改官方 .py，只靠 cfg.checkpoint 与自带循环）：
  1. 用 cfg.checkpoint 加载权重与优化器状态，从指定轮次继续
  2. 崩溃转储只遍历当前线程（all_threads=False），写入原始 stderr fd
     —— 3.12 的 _Py_DumpTracebackThreads 在信号处理器里无锁遍历所有 tstate，
        遇到被写坏的指针（实测 rsi=0x1）会二次崩溃，掩盖真实现场
  3. 原子写检查点：先 .tmp，旧文件降级 .bak，再 replace
  4. 加载容错：主文件损坏时回退 .bak / archive 副本
  5. **轮中异常不污染正式轮位**：只有 meter 的 epoch 推进了才写 model_epoch_N.pth，
     否则写 model_epoch_N.partial.pth
  6. **归档内建**：每轮存档后立刻复制到 archive/ 并追加 manifest（不依赖外部守护进程）
  7. 余弦退火：检测到平台期（连续 2 轮 valid MRR 提升 < 0.002）后，对剩余轮次
     把 lr 从 base 余弦降到 eta_min；状态存 train_state.json，崩溃续训后仍对齐

用法（在 NBFNet-official 目录下）：
    python resume_train.py --config config/knowledge_graph/fb15k237_b16g4.yaml \
        --run-dir experiments/.../2026-11-18-19-32-31 --start-epoch 0
    --start-epoch 0 表示自动探测最新已完成轮次
"""
import os
import sys
import time

# ---------------------------------------------------------------- 启动最早期
# 必须在 heavy import 之前安装 faulthandler：
#   - 用 os.dup(2) 拿到原始 stderr fd，避免 stderr 被包装成 Python 对象后
#     在信号处理器上下文里再抛异常
#   - all_threads=False 只 dump 当前线程，绕开会崩的 tstate 遍历
if os.environ.get("NBFNET_NO_FAULTHANDLER") == "1":
    print("[boot] faulthandler DISABLED by NBFNET_NO_FAULTHANDLER=1 "
          "(WER dump will show the primary fault site)", flush=True)
else:
    try:
        _crash_fd = os.dup(2)
        import faulthandler as _fh
        _fh.enable(file=_crash_fd, all_threads=False)
        print("[boot] faulthandler enabled (all_threads=False, raw fd)", flush=True)
    except Exception as _e:
        print("[boot] faulthandler enable failed: %r" % (_e,), flush=True)

# 编译守门默认打开：绕过启动器直接 python 本脚本时，也保证用 -O2（不要把 -Ofast 的
# fast-math 段错误路线重新武装）。torchdrug/utils/torch.py 读这个变量。
os.environ.setdefault("TORCHDRUG_STRICT_CUDA_MSVC", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
# 扩展缓存目录也要兜底：不设的话 JIT 定位会落到 AppData\torch_extensions 并权限报错
# （11-16 13:2x 实录）。默认落到用户缓存目录，可用环境变量覆盖。
os.environ.setdefault("TORCH_EXTENSIONS_DIR",
                      os.path.join(os.path.expanduser("~"), ".cache", "torch_ext_nbfnet"))
os.environ.setdefault("MPLCONFIGDIR",
                      os.path.join(os.path.expanduser("~"), ".cache", "mpl_nbfnet"))

print("[boot] start %s" % time.strftime("%Y-%m-%d %H:%M:%S"), flush=True)

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402

REPO = os.environ.get("NBFNET_REPO") or os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "NBFNet-official")
sys.path.insert(0, REPO)

import torch  # noqa: E402
from torchdrug import core  # noqa: E402
from nbfnet import dataset as _dataset, layer as _layer, model as _model, task as _task, util  # noqa: E402

# 平台期 / 余弦退火参数
PLATEAU_DELTA = 0.002      # 单轮提升低于此值视为"没动"
PLATEAU_PATIENCE = 2       # 连续这么多轮没动 -> 触发退火
ETA_MIN = 5e-4             # 退火终点

EPOCH_RE = re.compile(r"^model_epoch_(\d+)(?:\.pth$|\.pth\.bak$|__)")


def latest_epoch(run_dir):
    """扫描主目录 + archive，返回已完成的最高轮次（忽略 .tmp / .partial）。"""
    best = 0
    for d in (run_dir, os.path.join(run_dir, "archive")):
        if not os.path.isdir(d):
            continue
        for f in os.listdir(d):
            m = EPOCH_RE.match(f)
            if m:
                best = max(best, int(m.group(1)))
    return best


def pick_checkpoint(run_dir, epoch):
    """选一个能真正加载的检查点：主文件 → .bak → archive/ 同轮副本。"""
    candidates = [
        os.path.join(run_dir, "model_epoch_%d.pth" % epoch),
        os.path.join(run_dir, "model_epoch_%d.pth.bak" % epoch),
    ]
    arch = os.path.join(run_dir, "archive")
    if os.path.isdir(arch):
        hits = sorted(
            (os.path.join(arch, f) for f in os.listdir(arch)
             if f.startswith("model_epoch_%d__" % epoch) and f.endswith(".pth")),
            reverse=True,
        )
        candidates.extend(hits)

    for path in candidates:
        if not os.path.exists(path):
            continue
        try:
            torch.load(path, map_location="cpu", weights_only=False)
            print("[resume] 使用检查点: %s" % path, flush=True)
            return path
        except Exception as e:
            print("[resume] 跳过损坏的检查点 %s (%r)" % (path, e), flush=True)
    raise SystemExit("找不到可用的 model_epoch_%d.pth（含 .bak / archive 副本）" % epoch)


def atomic_save(state, path):
    """原子写：先写 .tmp，再把旧的挪成 .bak，最后 replace。"""
    tmp = path + ".tmp"
    bak = path + ".bak"
    torch.save(state, tmp)
    if os.path.exists(path):
        os.replace(path, bak)
    os.replace(tmp, path)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def archive_copy(run_dir, path):
    """把刚写好的检查点复制进 archive/，文件名带时间戳与全量 sha256。

    归档内建在训练循环里（不再依赖独立守护进程）；任何异常只告警，不影响训练。
    """
    try:
        arch = os.path.join(run_dir, "archive")
        os.makedirs(arch, exist_ok=True)
        st = os.stat(path)
        stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(st.st_mtime))
        digest = sha256_file(path)
        dst = os.path.join(arch, "%s__%s__%s.pth" % (os.path.splitext(os.path.basename(path))[0],
                                                     stamp, digest[:16]))
        if not os.path.exists(dst):
            shutil.copy2(path, dst)
            with open(os.path.join(arch, "manifest.txt"), "a", encoding="utf-8") as fh:
                fh.write("%s\t%s\t%.1fMB\t%s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), os.path.basename(dst),
                                                   st.st_size / 1024 / 1024, digest[:16]))
            print("[archive] 已归档 %s" % os.path.basename(dst), flush=True)
        else:
            print("[archive] 已存在，跳过 %s" % os.path.basename(dst), flush=True)
    except Exception as e:
        print("[archive] 归档失败（不影响训练）: %r" % (e,), flush=True)


def load_state(run_dir, start_epoch):
    """读 train_state.json。文件缺失/损坏时大声警告（尤其余弦已激活的情况）。"""
    p = os.path.join(run_dir, "train_state.json")
    if not os.path.exists(p):
        if start_epoch > 0:
            print("[state] !! train_state.json 不存在，但已训练 %d 轮：MRR 历史丢失，平台期判定将重新开始"
                  % start_epoch, flush=True)
        return {"mrrs": {}, "cosine": None}
    try:
        with open(p, encoding="utf-8") as fh:
            st = json.load(fh)
        st.setdefault("mrrs", {})
        st.setdefault("cosine", None)
        return st
    except Exception as e:
        print("[state] !! train_state.json 损坏（%r）。若此前已激活余弦退火，本轮会回到 base lr" % (e,), flush=True)
        print("[state] !! 请确认是否继续：mrrs 历史已丢失，平台期判定从头开始", flush=True)
        return {"mrrs": {}, "cosine": None}


def save_state(run_dir, state):
    p = os.path.join(run_dir, "train_state.json")
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(state, fh, indent=2, ensure_ascii=False)
    os.replace(tmp, p)


def plateau_reached(mrrs, patience=PLATEAU_PATIENCE, delta=PLATEAU_DELTA):
    """mrrs: {epoch(str): mrr(float)}。最近 patience 轮相对前一轮的提升都 < delta。"""
    epochs = sorted(int(k) for k in mrrs)
    if len(epochs) < patience + 1:
        return False
    for i in range(len(epochs) - patience, len(epochs)):
        prev, cur = mrrs[str(epochs[i - 1])], mrrs[str(epochs[i])]
        if cur - prev >= delta:
            return False
    return True


def cosine_lr(base, eta_min, start, end, epoch):
    """在 [start, end] 上从 base 余弦降到 eta_min。

    手写而非 torch 调度器：lr 完全由 (start, end, epoch) 决定，崩溃续训自动对齐，
    不需要恢复 last_epoch。
    """
    span = end - start
    if span <= 0:
        return eta_min
    t = min(max(epoch - start, 0), span)
    return eta_min + (base - eta_min) * 0.5 * (1.0 + math.cos(math.pi * t / span))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--start-epoch", type=int, required=True,
                    help="已完成的轮数（model_epoch_N.pth 的 N）；传 0 表示自动取最新")
    args = ap.parse_args()

    run_dir = args.run_dir
    if not os.path.isabs(run_dir):
        run_dir = os.path.join(REPO, run_dir)
    if not os.path.isdir(run_dir):
        raise SystemExit("run 目录不存在: %s" % run_dir)

    start_epoch = args.start_epoch
    if start_epoch <= 0:
        start_epoch = latest_epoch(run_dir)
        print("[resume] 自动探测到已完成 %d 轮" % start_epoch, flush=True)
        if start_epoch <= 0:
            raise SystemExit("没有任何检查点，请先用 run.py 从头训")

    ckpt = pick_checkpoint(run_dir, start_epoch)

    # 硬校验：检查点文件名里的轮次必须等于我们打算续的轮次。
    m = re.search(r"model_epoch_(\d+)", os.path.basename(ckpt))
    if not m or int(m.group(1)) != start_epoch:
        raise SystemExit("[FATAL] 检查点轮次与 start_epoch 不匹配: %s vs %d" % (ckpt, start_epoch))

    cfg_path = args.config if os.path.isabs(args.config) else os.path.join(REPO, args.config)
    cfg = util.load_config(cfg_path, context={"gpus": [0]})
    cfg.checkpoint = ckpt

    os.chdir(run_dir)
    print("[resume] 工作目录: %s" % os.getcwd(), flush=True)
    print("[resume] 从第 %d 轮之后继续，目标 %d 轮" % (start_epoch, cfg.train.num_epoch), flush=True)

    dataset = core.Configurable.load_config_dict(cfg.dataset)
    solver = util.build_solver(cfg, dataset)

    # --- 续训对齐 Meter 内部状态 -------------------------------------------
    # torchdrug 的 Meter.step() 会算 ETA：
    #     eta = (time[-1] - time[self.start_epoch]) / (epoch_id - start_epoch) * ...
    # 只改 epoch_id 而不补齐 time / epoch2batch 会越界，在"整轮跑完、正要存检查点"
    # 的那一刻抛 IndexError（已经因此损失过一整轮 8 小时）。
    meter = solver.meter
    meter.epoch_id = start_epoch
    meter.batch_id = 0
    pad = start_epoch + 1
    meter.time = [time.time()] * max(pad, len(meter.time))
    meter.epoch2batch = [0] * max(pad, len(meter.epoch2batch))

    state = load_state(run_dir, start_epoch)
    base_lr = cfg.optimizer.lr
    print("[resume] 已记录轮次: %s" % sorted(int(k) for k in state["mrrs"]), flush=True)
    if state.get("cosine"):
        print("[resume] 余弦退火已激活: %s" % state["cosine"], flush=True)

    for _ in range(start_epoch, cfg.train.num_epoch):
        # 余弦已激活：按"已完成轮数"设定本轮的 lr
        cos = state.get("cosine")
        if cos:
            lr = cosine_lr(base_lr, cos["eta_min"], cos["start_epoch"], cos["end_epoch"],
                           meter.epoch_id)
            for g in solver.optimizer.param_groups:
                g["lr"] = lr
            print("[resume] epoch %d 使用 lr=%.3e（余弦）" % (meter.epoch_id, lr), flush=True)

        before = meter.epoch_id
        solver.model.split = "train"
        train_failed = None
        try:
            solver.train(num_epoch=1)
        except Exception as e:  # noqa: BLE001
            train_failed = e
            print("[resume] train() 抛异常: %r" % (e,), flush=True)

        after = meter.epoch_id
        epoch_done = (train_failed is None) or (after > before)

        if train_failed is not None and not epoch_done:
            # 轮中失败：meter 没推进 -> 绝不能占用正式轮位。
            part = os.path.join(os.getcwd(), "model_epoch_%d.partial.pth" % before)
            atomic_save({"model": solver.model.state_dict(),
                         "optimizer": solver.optimizer.state_dict()}, part)
            print("[resume] 轮中异常，仅保存半轮快照: %s（不占用正式轮位）" % part, flush=True)
            print("[resume] 退出，请人工确认后重启", flush=True)
            raise SystemExit(2)

        path = os.path.join(os.getcwd(), "model_epoch_%d.pth" % after)
        atomic_save({"model": solver.model.state_dict(),
                     "optimizer": solver.optimizer.state_dict()}, path)
        print("[resume] 检查点已原子写入: %s (epoch_id=%d)" % (path, after), flush=True)
        archive_copy(run_dir, path)

        if train_failed is not None:
            # 轮末异常（历史主因：meter 的 ETA 计算），权重是完整的，跳过评估继续
            print("[resume] 轮末异常已忽略（权重完整），跳过 valid 继续下一轮", flush=True)
            continue

        solver.model.split = "valid"
        try:
            metric = solver.evaluate("valid")
            # metric 的值是 torch.Tensor（不是 float），必须显式转 float，
            # 否则下面 json.dump 会 TypeError（11-16 的 F6 事故同源）。
            mrr = float(metric[cfg.metric])
            print("[resume] epoch %d done, valid %s = %.6f" % (after, cfg.metric, mrr), flush=True)
        except Exception as e:  # noqa: BLE001
            # 2026-11-28：轮内 valid 评估失败不再杀死进程（11-27 20:20 实录：官方
            # filtered-ranking 一次性申请 ~4GB 宿主内存，晚间系统提交紧张时 OOM，
            # 进程 EXITCODE=1，epoch 14 metric 丢失）。检查点此时已原子落盘，无损；
            # 本轮 metric 缺失可事后用 eval_ckpt.py 对该轮检查点补测。
            print("[resume] !! epoch %d 的 valid 评估失败: %r" % (after, e), flush=True)
            print("[resume] !! 本轮 metric 缺失，不记录 mrrs；训练继续下一轮", flush=True)
            save_state(run_dir, state)
            continue

        state["mrrs"][str(after)] = mrr
        if not state.get("cosine") and plateau_reached(state["mrrs"]):
            state["cosine"] = {"start_epoch": after,
                               "end_epoch": cfg.train.num_epoch,
                               "eta_min": ETA_MIN}
            print("[resume] 检测到平台期（最近 %d 轮提升 < %.3f），从 epoch %d 起余弦退火到 %d"
                  % (PLATEAU_PATIENCE, PLATEAU_DELTA, after, cfg.train.num_epoch), flush=True)
        save_state(run_dir, state)

    print("[resume] 全部 %d 轮完成" % cfg.train.num_epoch, flush=True)


if __name__ == "__main__":
    main()
