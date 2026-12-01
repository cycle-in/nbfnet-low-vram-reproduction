# NBFNet 开源前代码来源审计

日期：2026-11-26 ｜ 审计对象：`NBFNet-official` 仓库 + 运行环境（ab_site_packages）+ 自研 harness
目的：确认训练是否为**纯官方代码复刻**，为开源做来源清点。

---

## 一、结论

**模型定义与训练数学 100% 是官方原样代码。** `nbfnet/` 包与上游逐字节一致（git diff 为空）。全部本地改动共 **3 个文件 3 处补丁**，每一处都带日期注释，且都不触碰训练数学——1 个改检查点频率，1 个改检查点加载兼容性，1 个改 Windows 编译路径。训练由自研 harness（`resume_train.py`）驱动，它只改变轮次边界与存盘策略，逐轮调用官方 torchdrug `Engine.train`。

开源前需要做的是**脱敏与打包**，不是改代码。

## 二、官方原样部分（与上游逐字节一致）

| 项 | 证据 |
|---|---|
| 仓库来源 | `origin = https://github.com/DeepGraphLearning/NBFNet.git`，HEAD `eb49ff2`（compatible with TorchDrug 0.2.1），git 历史完整 |
| `nbfnet/` 全包（模型/层/任务/数据） | `git diff --stat HEAD -- nbfnet/ task/` 输出为空 |
| `config/knowledge_graph/fb15k237.yaml` | 官方原版配置未改动 |
| torchdrug 0.2.1 | 除下述 2 个文件外全部原样（mtime 基线核对，无补丁标记） |
| 数据集 | `torchdrug.datasets.FB15k237` 官方标准划分 |
| 版本 | python 3.12.10（python.org 官方）、torch 2.5.1+cu121、torchdrug 0.2.1 |

## 三、打过补丁的文件（3 处，全部带日期注释）

### 1. NBFNet `script/run.py`（唯一被改的官方跟踪文件）

`step = math.ceil(cfg.train.num_epoch / 10)` → `step = 1`（每轮存检查点 + 评估 valid）。

理由（代码内注释原文）：2 轮一存 = 19.4 小时 > 当时进程存活上限（0xC0000005 崩溃周期），永远存不下检查点。
影响：只改**存盘/评估频率**，不改训练数学。

### 2. torchdrug `core/engine.py` L242（2026-11-14）

```python
model_state = {k: v for k, v in state["model"].items() if torch.is_tensor(v)}
self.model.load_state_dict(model_state, strict=False)
```

torch 2.5 的 `load_state_dict` 遇到 torchdrug 存进 checkpoint 的非张量条目（Graph 缓冲区）会崩溃。影响：仅检查点加载兼容性。

### 3. torchdrug `utils/torch.py`（2026-11-16/18，两处）

- **L32–59 LazyExtensionLoader 改造**：已编译的 `.pyd` 直接导入（torch 2.5.1 + Python 3.12 下 JIT 编译路径失效）；`TORCHDRUG_STRICT_CUDA_MSVC=1` 编译守门——用 MSVC 14.37（CUDA 12.1 官方支持的最后版本）时不再传 `-allow-unsupported-compiler`；**`-Ofast` 强制改 `-O2`**。
  注意：`-Ofast` 是 **torchdrug 上游默认值**（官方 master 的 `load_extension` 原样带 `-Ofast`；上游还有不带索引检查的 `sparse_coo_tensor_unsafe`，本地的 checked 回退比上游更安全）——这是可向上游递交的真发现。fast-math 产生越界索引的机制成立，但“它是当年崩溃根因”的叙述**未经验证**（改 -O2 后崩溃未停止；8 连崩最终被证明与编译标志无关，全是 dumper 竞争）——加固本身是对的，因果叙述降级。
- **L213 `sparse_coo_tensor` 纯 PyTorch 回退**：Windows/MSVC 下编不过的 C++ 路径换成 `torch.sparse_coo_tensor`——对合法索引完全等价，非法索引会大声报错而非静默污染。
- ⚠️ **L44 硬编码本机路径** `C:/Users/<user>/.../_tmp/cuda_headers`——**开源前必须参数化**（环境变量或相对路径）。

## 四、自研部分（不属于官方代码，开源时单独归置）

- **训练 harness**：`gnn-lab/resume_train.py`（原子写检查点 + 归档 + 轮次硬校验 + 余弦退火 + faulthandler 加固的续训循环）、`eval_ckpt.py`（独立补测 valid/test）、`inspect_ckpt.py`（权重体检）。
- **启动器**：`_run_ab_armB.cmd` 等（含本机绝对路径）。
- **派生配置 8 个**（`config/knowledge_graph/fb15k237_b16g4.yaml` 等）：与官方 yaml 逐行比对只差 3 处——`output_dir`（本机路径）、`batch_size: 16`、`gradient_interval: 4`。**16 × 4 = 等效 batch 64 = 官方单文件 batch 64**，lr / 负样本 / 轮数全部相同。
- **环境产物**：`ab_site_packages`（site-packages 副本）+ 自编译 spmm/rspmm 扩展（MSVC 14.37 + CUDA 12.1）。
- **崩溃猎杀期遗留**：`script/_apply_fh.py`（自注"用后即删"未删）、`smoke_*.log/err` ×30、`stacks/`、`tools/wer_dumps`、`SERS<user>…TMPMPL` 畸形目录、`nul` 文件。

## 五、与官方 run.py 的运行差异（开源声明用词）

官方 `run.py` 是一次性 `solver.train(num_epoch=20)`；实际训练由 `resume_train.py` 逐轮 `solver.train(num_epoch=1)` + 每轮存盘评估。每轮内部的计算路径与官方完全一致（同一 Engine、同一超参）；差异仅在轮次边界处理与 RNG 序列——后者是任何崩溃续训的必然结果。

开源表述建议：**"模型、超参与评估协议逐字节复刻官方；训练循环为自研崩溃加固 harness，逐轮调用官方 Engine.train。"**

## 六、开源前整改清单

1. `utils/torch.py` L44 硬编码路径 → 环境变量 / 相对路径。
2. 仓库内清理：`smoke_*`、`stacks/`、`experiments/`（含 51MB×N 检查点）、`ab_test/`、`tools/`、畸形目录、`nul`、`_apply_fh.py`。检查点若要发布走 GitHub Release assets。
3. `run_log.md` / `HANDOVER.md` / `POSTMORTEM_0xC0000005.md` 脱敏后移 `docs/`——POSTMORTEM 是很好的开源素材（Windows + MSVC + fast-math 崩溃链的完整解剖）。
4. 结构建议：官方 fork（run.py 补丁 = 1 个 commit，message 引用注释理由）+ 独立 harness 目录（路径参数化）+ 编译文档（Windows / MSVC 14.37 / CUDA 12.1 的 spmm-rspmm 编译配方）。
5. 许可证：NBFNet = **MIT**（MilaGraph 2021，fork 保持）；TorchDrug = **Apache-2.0**——修改后的 torchdrug 文件分发需保留其许可声明并标注修改；自研 harness 建议同 MIT。
6. 环境版本写进 README：python 3.12.10、torch 2.5.1+cu121、torchdrug 0.2.1、MSVC 14.37、CUDA 12.1、单卡 P106-100（6GB）。

## 七、审计方法（可复核）

- `git status --porcelain`（70 条）→ 唯一 `M` 为 `script/run.py`；`git diff` 全文核对。
- `git diff --stat HEAD -- nbfnet/ task/` 为空 → 模型代码逐字节官方。
- torchdrug：`ab_site_packages\torchdrug` mtime 基线扫描（仅 2 个文件晚于安装日）+ 补丁标记 grep（"vendored patch" 均带日期）。
- 配置等价性：`fb15k237.yaml` vs `fb15k237_b16g4.yaml` 逐行 Compare-Object，仅 3 处差异且乘积等效。
