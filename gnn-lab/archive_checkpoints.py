"""archive_checkpoints.py —— 每轮权重自动另存一份（不可变快照）。

背景：训练脚本每轮写 model_epoch_N.pth。文件本身不覆盖，但位置固定，
      一旦磁盘异常/误删/后续重跑同号轮次，旧权重就没了。

做法：每 30 秒扫描一次 run 目录，发现新的 .pth 就复制到 archive/ 下，
      文件名带上时间戳与大小，并追加一行到 archive/manifest.txt。
      只读源文件，绝不修改训练产物。

用法：
    python archive_checkpoints.py --run-dir <run目录> [--interval 30]
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import time
from datetime import datetime
from pathlib import Path


def sha256_head(path: Path, n: int = 1 << 20) -> str:
    """只算前 1 MB 的哈希，足够做去重判断，避免每次读 50 MB。"""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        h.update(fh.read(n))
    return h.hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--interval", type=int, default=30)
    args = ap.parse_args()

    run = Path(args.run_dir)
    if not run.is_dir():
        raise SystemExit("run 目录不存在: %s" % run)
    arch = run / "archive"
    arch.mkdir(exist_ok=True)
    manifest = arch / "manifest.txt"

    seen: dict[str, dict] = {}  # 源文件名 -> {size, hash}
    print("[archive] 监控 %s，归档到 %s" % (run, arch), flush=True)

    while True:
        for src in sorted(run.glob("model_epoch_*.pth")):
            st = src.stat()
            key = src.name
            rec = seen.get(key)
            # 大小变化说明还在写；等稳定后再归档
            if rec is None or rec["size"] != st.st_size:
                seen[key] = {"size": st.st_size, "hash": None}
                continue
            if rec.get("hash"):
                continue

            digest = sha256_head(src)
            seen[key]["hash"] = digest
            stamp = datetime.fromtimestamp(st.st_mtime).strftime("%Y%m%d-%H%M%S")
            dst = arch / ("%s__%s__%s.pth" % (src.stem, stamp, digest))
            if dst.exists():
                continue
            shutil.copy2(src, dst)
            line = "%s\t%s\t%.1fMB\t%s\n" % (
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                dst.name, st.st_size / 1024 / 1024, digest)
            with manifest.open("a", encoding="utf-8") as fh:
                fh.write(line)
            print("[archive] 归档 %s -> %s" % (src.name, dst.name), flush=True)

        time.sleep(args.interval)


if __name__ == "__main__":
    main()
