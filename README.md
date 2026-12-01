
# FB15k-237 · NBFNet 单卡 6GB 复现

用一张 6 GB 的消费级矿卡，在 test 同口径下复现 NBFNet（NeurIPS 2021）官方 4×V100 的结果。
预注册协议、全量训练曲线、逐日实验台账、崩溃复盘与三重审计随代码一并开源。

*A 6 GB mining GPU reproduces the official NBFNet (NeurIPS 2021) result on FB15k-237 under the same test protocol; the preregistered protocol, full training curve, day-by-day ledger, crash postmortem and audits ship with the code.*

[English](README.en.md) | 简体中文

---

## 结果

按预注册规则（只用 valid 选模型，test 只测一次，见
[`TEST_PROTOCOL.md`](NBFNet-official/ab_test/armB-20261122/TEST_PROTOCOL.md)）选出的最终检查点
`model_epoch_11.pth`（valid MRR 0.421726，20 轮中最高）：

| 指标 | 本复现 (test) | 官方 (test) | 差 |
|---|---|---|---|
| MRR | 0.4178（bootstrap 95% CI [0.4136, 0.4218]） | 0.415 | +0.0028 |
| Hits@1 | 0.3249 | 0.321 | +0.0039 |
| Hits@3 | 0.4587 | 0.454 | +0.0047 |
| Hits@10 | 0.5983 | 0.599 | −0.0007 |
| MR（越低越好） | 116.5 | 114 | +2.5 |

- valid MRR 0.4217（CI [0.4173, 0.4262]）；valid→test 落差 −0.0039，在预注册审计带 −0.0035 ~ −0.0045 内
- 探索性 test 查看 2 次（ep4 / ep5），协议预先允许、已入档、未用于任何选择决策
- 官方数字来源：[DeepGraphLearning/NBFNet](https://github.com/DeepGraphLearning/NBFNet)（NeurIPS 2021）

### 与官方的硬件差异

| | 官方 | 本复现 |
|---|---|---|
| GPU | 4 × V100 (32 GB) | 1 × P106-100 (6 GB，矿卡) |
| 显存总量 | 128 GB | 6 GB |
| 每步查询数 | 256（batch 64 × 4 卡） | 64（micro 16 × 累积 4） |
| 每 epoch 更新次数 | ≈1063 | ≈4252 |
| 每 epoch 墙钟 | 未公布 | ≈8.9 h（连续无事故时间戳对差值） |
| 总耗时 | 未公布 | 18 天（11-13 → 12-01，≈430 h） |
| CPU / RAM | 未标 | Xeon E3-1231 v3 / 16 GB |

总体：MRR / H@1 / H@3 高于官方 +0.003 ~ +0.005，H@10 持平（−0.0007），MR 略差。差距在 bootstrap
CI 覆盖范围内，表述以"以约 1/20 的显存（6 GB 对官方 128 GB）达到并略超官方水平"为准，不作显著优越主张。

### 确定性：审计重跑逐位一致

带逐查询 rank 捕获的审计脚本（monkey-patch 官方 evaluate、捕获用官方同款公式、不消耗 RNG）
在独立进程中重跑两个 split：

| split | 既报数字 | 审计重跑 | 绝对差 | 查询数 |
|---|---|---|---|---|
| test | 0.41778475046157837 | 0.41778475046157837 | 0.000e+00 | 40,932 |
| valid | 0.42172595858573914 | 0.42172595858573914 | 0.000e+00 | 35,070 |

17 位小数逐位一致：报告的数字是这份代码、数据与训练过程的确定性输出，不是多次运行中的挑选。
全部 76,002 条逐查询 rank 已随仓库发布（`NBFNet-official/ab_test/armB-20261122/audit_epoch_11_{test,valid}.json`，无需下载权重即可查看），可用于配对检验、按关系分解与 bootstrap。

---

## 做法要点

**1. `b16 × gradient_interval 4`：用梯度累积达到官方 batch 口径**

官方每步 256 个查询（batch 64 × 4 卡），6 GB 卡放不下，因此拆成 4 个 micro step（每步 16 个查询）、
累积 4 次再更新。每 epoch 更新次数相应从 1063 增至 4252（约 4 倍），单 epoch 墙钟 ≈8.9 h——
相同墙钟内多走约 4 倍优化步，这也与后文关于 lr 区间的观察直接相关。

**2. 显存占用：常驻 5741–5838 MiB / 6144 MiB，20 轮无 OOM**

```
常驻显存      5741–5838 MiB / 6144 MiB（余量约 5%）
峰值（eval）  约 5900 MiB
```

靠三件事：micro batch 压到 16、`full_batch_eval` 只在评估时用、torch 侧开启内存复用。
仓库中的配置即最终运行版本，可直接复用。

**3. 评估纪律与审计**

- **预注册选择规则**：模型选择只看 valid，test 只测一次（见
  [`TEST_PROTOCOL.md`](NBFNet-official/ab_test/armB-20261122/TEST_PROTOCOL.md)）
- **评估与训练进程隔离**：关键检查点用独立进程复算（`gnn-lab/eval_ckpt.py`），
  避免训练进程内存状态影响评估
- **权重体检**：`gnn-lab/audit_full.py` 对每个检查点检查 NaN/Inf、死张量、关系矩阵死行、
  优化器二阶矩、跨检查点漂移，每次落盘后执行
- **跨口径红线**：valid 的 0.4217 不与官方 0.415 比较，只有 test 的 0.4178 可比
- **四层审计**（完整版见 [`NBFNet_作弊与质量全面审计.md`](NBFNet_作弊与质量全面审计.md)）：静态层——数据为官方
  正典（272,115 / 17,535 / 20,466 行，mtime 未动）、评估代码逐字节官方、配置与官方 yaml 仅
  batch 拆分 3 行差异；模型层——0 NaN / 0 Inf / 0 全零张量；复现层——双 split 逐位一致（见上表）；
  统计层——按关系分解（test 全部 224 种关系，mean 0.4213 ≈ 总体 0.4178）无特定关系异常集中，
  最差关系均为 n=1–5 的小样本难关系
- **泄漏核查**：三 split 精确三元组与反向 (t, r, h) 交集均为 0；valid∩test 反向重叠 244 条为
  FB15k-237 数据集固有属性（对官方与所有方法同等存在）

**4. 崩溃复盘：18 次事件级崩溃的归因与修复**

> 弹窗签名：指令引用 `0x...0070`，不能 read——同一签名贯穿 18 次事件级崩溃。下图为其中一次实例的截屏存档（指令地址随 ASLR 变化），完整图证清单见 [`postmortem_assets/`](NBFNet-official/ab_test/armB-20261122/postmortem_assets/)。

![python.exe 0xC0000005 弹窗（读 0x...0070，截屏存档）](NBFNet-official/ab_test/armB-20261122/postmortem_assets/dialog_read0x70_screenshot.png)

18 次事件级 `0xC0000005`（11-14 → 11-22，Event 1000 全记录）+ 若干仅弹窗态崩溃（无事件日志，
以用户逐次目击为准）；其中记录在案、造成训练损失的 12 次合计 45.9 小时。
被排除假设 7 个（超频 / 显存 / 内存 / 编译 / TDR / HAGS / 驱动）。
根因是一个 AI 幻觉产物：排查初期由 AI 生成的 `sitecustomize.py` 诊断钩子（11-14 写入
`site-packages`），其"可安全定时遍历全部线程栈"的假设不成立——
`faulthandler.dump_traceback_later(300, repeat=True)` 不持 GIL 遍历线程，与训练线程退帧竞争，
解引用已释放的 tstate；该缺陷正是经由 Windows 11 的多线程调度暴露为 0xC0000005（看门狗线程 ×
训练线程）。11-24 21:36 删除钩子后即修复：零崩溃一直延续到训练结束（12-01 01:49 训练进程退出，ep20 检查点 01:28:34 落盘），约 148 小时覆盖全部 20 轮——修复前最长纪录 10h46m 的约 14 倍。定位的关键转折是一条人工观察（弹窗挂着而训练照常运行），
它推翻了当时的全部归因假设。
完整复盘见 [`POSTMORTEM_0xC0000005.md`](NBFNet-official/POSTMORTEM_0xC0000005.md)（英文），
中文时间线在 [`run_log.md`](NBFNet-official/run_log.md)。

---

## 环境与依赖

| 组件 | 版本 | 说明 |
|---|---|---|
| OS | Windows 11 | 代码跨平台，Linux 同样可跑（本项目在 Windows 实测） |
| Python | 3.12.10 | python.org 官方嵌入式发行版（MSC v1943） |
| PyTorch | 2.5.1+cu121 | |
| CUDA | 12.1（运行时） | 驱动 582.99 |
| torchdrug | 0.2.1 | 源码安装，需打补丁（见下） |
| 编译器 | MSVC Build Tools 2022 (`-vcvars_ver=14.37`) | 首次运行会编译 C++ 扩展 |
| GPU | P106-100 6 GB | 矿卡，无显示输出（显示另接一张 AMD R5 240） |

**torchdrug 0.2.1 在 torch 2.x 下的补丁清单（实测）：**

① 头文件路径（必打，否则编译失败）：

```diff
# spmm.h / rspmm.h
- #include <ATen/SparseTensorUtils.h>
+ #include <ATen/native/SparseTensorUtils.h>
```

② 链接报 `LNK1104: 无法打开 python310.lib` → 把对应版本的 python3xx.lib 复制到 `<python>\Scripts\libs`。

③ 四组带日期的本地补丁（官方代码其余部分逐字节未动；可直接 `git apply` 的 unified diff 见 [`patches/`](patches/)）：

- `patches/0002-torchdrug-extension-headers-include-path.patch`：spmm.h / rspmm.h 头文件路径（torch 2.5 必打）
- `patches/0003-torchdrug-core-engine-load-state-compat.patch`：`torchdrug/core/engine.py` 新版 torch 的 checkpoint 加载兼容
- `patches/0004-torchdrug-utils-torch-msvc-o2.patch`：`torchdrug/utils/torch.py` Windows/CUDA JIT 编译路径（`TORCHDRUG_STRICT_CUDA_MSVC` 开关、`TORCHDRUG_CUDA_HEADERS` 参数化、`-Ofast`→`-O2`）
- `patches/0001-nbfnet-run.py-checkpoint-every-epoch.patch`：`script/run.py` 检查点保存频率（单卡一轮 9 小时，崩溃时减少损失；仅路线 A 需要）

④ 两个 torchdrug 上游发现（均属上游默认行为，与崩溃无关）——已递交 issue/PR：

- 上游默认 `-Ofast`（fast-math 浮点重关联 → 数值不确定）——本地强制 `-O2`；issue [#267](https://github.com/DeepGraphLearning/torchdrug/issues/267)、PR [#269](https://github.com/DeepGraphLearning/torchdrug/pull/269)
- 上游默认走 `sparse_coo_tensor_unsafe`（跳过索引检查）——本地回退 checked 版本；issue [#268](https://github.com/DeepGraphLearning/torchdrug/issues/268)、PR [#270](https://github.com/DeepGraphLearning/torchdrug/pull/270)

---

## 快速开始

**① 环境**

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
git clone https://github.com/DeepGraphLearning/torchdrug.git && cd torchdrug
git apply /path/to/nbfnet-low-vram-reproduction/patches/0002-*.patch \
          /path/to/nbfnet-low-vram-reproduction/patches/0003-*.patch \
          /path/to/nbfnet-low-vram-reproduction/patches/0004-*.patch   # 头文件路径 / checkpoint 加载兼容 / MSVC+-O2 编译路径
python -m pip install -e .
cd .. && git clone https://github.com/DeepGraphLearning/NBFNet.git && cd NBFNet
git apply /path/to/nbfnet-low-vram-reproduction/patches/0001-*.patch   # 可选：每轮保存检查点（仅路线 A）
cd ../..
```

环境变量（实测采用的完整集合）：

```bash
export TORCH_EXTENSIONS_DIR=~/.cache/torch_ext_nbfnet    # JIT 编译缓存（独立目录可避开损坏缓存，见官方 FAQ）
export TORCHDRUG_STRICT_CUDA_MSVC=1                      # Windows：严格 MSVC 编译路径（配合 torch.py 补丁）
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # 长训显存稳定性
export PYTHONMALLOC=malloc                               # 崩溃排查期习惯，沿用
```

**② 数据**

```
FB15k-237 → ~/datasets/knowledge_graphs/
  fb15k237_train.txt   fb15k237_valid.txt   fb15k237_test.txt
（14541 实体 / 237 关系 / 272115 训练三元组；valid 17535 / test 20466）
```

**③ 训练（单卡，两条路线）**

```bash
# 路线 A：官方原生入口
python script/run.py -c config/knowledge_graph/fb15k237_b16g4.yaml --gpus [0]

# 路线 B：harness 加固入口（本复现实际使用）
#   崩溃自动续训 · 原子写检查点 · 自动归档 · 平台期余弦退火 · 轮内评估失败降级跳过
python gnn-lab/resume_train.py --config config/knowledge_graph/fb15k237_b16g4.yaml \
    --run-dir <run_dir> --start-epoch 0
```

**④ 断点续训 / 单检查点评估 / 权重体检**

```bash
# 单独评估某个检查点（valid 或 test）
python gnn-lab/eval_ckpt.py --config config/knowledge_graph/fb15k237_b16g4.yaml \
       --ckpt <ckpt.pth> --split test --out metric_test.json

# 权重全量体检
python gnn-lab/audit_full.py --ckpt <ckpt.pth> --prev <prev.pth>
```

> 预注册协议提醒：valid 最高检查点选模型；test 只报一次；探索性查看必须入档且不得影响任何选择；
> 偏差必须写入协议文件。

**⑤ 审计复跑（逐查询 rank + bootstrap CI + 按关系分解）**

```bash
# 审计重跑：逐查询 rank 捕获 + 聚合核对（对已报数字应逐位复现）
python gnn-lab/eval_audit.py --config config/knowledge_graph/fb15k237_b16g4.yaml \
    --ckpt <ckpt.pth> --split test --out audit_test.json

# bootstrap CI + 按关系分解
python gnn-lab/analyze_audit.py --audit audit_test.json \
    --raw <fb15k237_test.txt> --relation-breakdown
```

# 一条命令端到端验证（下载 Release 的 ep11 检查点 → 评估 → 与 0.417785 比对）
bash verify.sh

---

## 训练细节与排坑

### 超参数（两处与官方不同，全部显式声明）

```yaml
model:      NBFNet, input_dim 32, 6 层 hidden 32, distmult 消息, PNA 聚合,
            short_cut / layer_norm / dependent / remove_one_hop 全开
criterion:  BCE, num_negative 32, strict_negative
optimizer:  Adam, lr 5e-3
engine:     batch_size 16 × gradient_interval 4 = 等效 64 口径
train:      20 epochs
eval:       full_batch_eval: yes
```

与官方 yaml 的差异：① `batch_size: 16` + `gradient_interval: 4`（显存约束，优化语义等效口径）；
② lr 日程——官方恒定 5e-3，本复现 1–6 轮恒定 5e-3、平台期自动触发余弦退火至 5e-4（6→20）。
lr 由 (start, end, epoch) 完全决定（手写调度器），崩溃续训自动对齐，不需要恢复 last_epoch。

### 20 轮 valid 曲线（摘录）

![20 轮 valid MRR 与 lr 日程（全量曲线，无挑选）](NBFNet-official/ab_test/armB-20261122/training_curve.png)

```
epoch 11  0.421726  ← 全程最高（lr ≈ 4.2e-3）
epoch 14  0.420962 ✚
epoch 16  0.419980
epoch 18  0.418303
epoch 20  0.416653   （lr 退到 5.6e-4）
```

✚ = 轮内评估失败（官方 filtered-ranking 一次性申请 ~4GB 宿主内存时 OOM），由独立进程确定性补测回填。
全量 20 轮 + lr 列 + 每轮时间戳见
[`training_curve.csv`](NBFNet-official/ab_test/armB-20261122/training_curve.csv)。

观察：有效 lr 区间约在 4.2e-3 附近，退火至更低后各轮稳定略降。属单次运行观察，仅供参考；
完整曲线与分析见长文第 18 章。

### 现场记录（都在仓库里）

| 文档 | 内容 |
|---|---|
| [`run_log.md`](NBFNet-official/run_log.md) | 逐日实验台账：崩溃时间线、每轮耗时、策略变更裁定 |
| [`POSTMORTEM_0xC0000005.md`](NBFNet-official/POSTMORTEM_0xC0000005.md) | 0xC0000005 的完整归因（7 个被排除的假设 + 事件日志时间线 + 148h 全程零崩溃验证） |
| [`TEST_PROTOCOL.md`](NBFNet-official/ab_test/armB-20261122/TEST_PROTOCOL.md) | 预注册规则 + 探索性 test 查看记录（2 次）+ 中途裁定 |
| [`training_curve.csv`](NBFNet-official/ab_test/armB-20261122/training_curve.csv) / `.md` | 全量 20 轮曲线（valid MRR + lr + 时间戳 + ✚ 补测标注） |
| [`archive/manifest.txt`](NBFNet-official/ab_test/armB-20261122/archive/manifest.txt) | 检查点 SHA256 归档清单（18 条，ep3–20；ep3 为 run 目录原件补录） |
| `verify.sh` | 一条命令端到端验证：下载 Release 的 ep11 检查点 → 评估 → 比对 0.417785 |
| [`PROJECT_JOURNEY.md`](PROJECT_JOURNEY.md) | 项目困难台账：E/H/C/P/S/D 六系列（现象 / 影响 / 解决 / 经验）+ 十条可迁移经验 |
| [`NBFNet_作弊与质量全面审计.md`](NBFNet_作弊与质量全面审计.md) | 四层十项反作弊审计 + 逐位复现证明 |
| [`NBFNet_开源前来源审计.md`](NBFNet_开源前来源审计.md) | 来源审计：官方 / 自有边界逐字节证据 |
| [`neurosymbolic-explained.md`](tensorlogic-lab/docs/neurosymbolic-explained.md) | 长文：19 章，含小 batch 梯度噪声分析、环境偏离台账、15 条踩坑记录 |

那 15 条踩坑记录里代价最大的四条：自插看门狗导致全线崩溃、评估 4 GB 内存峰值 OOM、
把"日志停滞"当成挂死杀掉活进程、把"进程查询失败"当成进程数为 0。

---

## 已知局限

**1. +0.0028 在噪声带边缘，不构成"显著超过"。**

- 评估是确定性的（已验证：双 split 审计重跑逐位一致），但训练随机性只跑了 1 个 seed
- 历史 valid 的轮间波动约 ±0.002，+0.0028 大约是这个量级的 1.4 倍；
  bootstrap 95% CI [0.4136, 0.4218] 覆盖官方 0.415
- 方向一致性：MRR / H@1 / H@3 三项同向为正，另外两个检查点的 valid→test 落差
  （−0.0035 / −0.0045）与最终模型（−0.0039）吻合
- 合理表述："以小硬件成本达到并略超官方水平"
- 训练中曾以 0.425 为内部预期，最终峰值 0.4217（ep11，退火中段），未达到，如实标注

**2. H@10 持平（0.5983 vs 0.599）；MR 略差（116.5 vs 114，越低越好）。**
提升集中在头部命中（H@1/H@3）。MR 由最深的尾部查询主导：逐查询 rank 显示最差 1% 的查询
贡献近三成总 rank 和，而这 1% 对 MRR 的贡献不足万分之一；三个检查点的 test 中 MR 与 MRR
走向相反（摆动 ±2~3），与质量相关性弱。头部更好与尾部略深是同一现象的两面，
分解与复跑见 `gnn-lab/analyze_mr.py`。

**3. 结论只在一个硬件 / 一个 seed 上验证。** 6 GB 卡是硬约束，换卡（比如 24 GB）后
`full_batch_eval` 的内存峰值和有效 lr 区间都可能变化，不能直接外推。官方同样未公开多种子均值；
本项目不跑多种子是预注册决策（KGC 社区惯例单次运行报告，以 bootstrap CI + 全程曲线替代），
社区复现可视为补充种子，欢迎开 issue 报数。

**4. 4 GB 评估内存峰值。** `full_batch_eval: yes` 会让 torchdrug 把整个 valid 集的
预测攒在主机内存（`(35070, 14541, 2)` float32 ≈ 4.08 GB）。物理内存 16 GB 的机器上，
训练进程私有内存涨到 24 GB 后，评估会 `DefaultCPUAllocator: not enough memory` 退出。
本仓库的处理方式是检查点在评估前先落盘，崩了以后用独立进程补算——止血方案，非优雅修复。

**5. 探针事故：AI 幻觉产物，以及排查顺序的教训。** 18 次事件级崩溃中，整整一周花在驱动、TDR、
HAGS、内存、编译器上，而根因是 AI 幻觉产出的诊断钩子——11-14 17:26 装入的 `sitecustomize.py`
看门狗（每 300 秒遍历全部线程），其安全性假设不成立，经由 Windows 11 的多线程调度暴露为
0xC0000005，删除钩子后即修复。教训写在 postmortem 与长文第 19.13 节：
排查顺序应该是"环境里有没有自己插进去的东西"→ 版本差异 → 硬件 → 代码；AI 生成的工具代码，先审后装。

**6. 时间成本。** 项目总耗时 ≈430 小时（18 天战线，11-13 → 12-01，含 S2/AB 对照时代）：有效训练约 178 GPU 小时，
崩溃损失 45.9 小时，其余大部分时间在崩溃归因（含评估与写档）。若环境一开始干净，同样结果预计 9–10 天
（armB 主线单独算：11-22 → 12-01，9 天）。

**7. 转导设定 + 数据集固有重叠。** 实体出现在训练图中是任务定义（与官方及全部文献一致）；
FB15k-237 固有的 valid∩test 反向重叠 244 条，对官方与所有方法同等存在。

---

## 引用与致谢

**原论文 / 官方实现：**

```bibtex
@article{zhu2021neural,
  title   = {Neural bellman-ford networks: A general graph neural network framework for link prediction},
  author  = {Zhu, Zhaocheng and Zhang, Zuobai and Xhonneux, Louis-Pascal and Tang, Jian},
  journal = {Advances in Neural Information Processing Systems},
  volume  = {34},
  year    = {2021}
}
```

**本复现（如引用本项目）：**

```bibtex
@software{nbfnet_low_vram_reproduction,
  title  = {nbfnet-low-vram-reproduction: a full-process reproduction of NBFNet on a single 6GB GPU (FB15k-237)},
  author = {cycle-in},
  year   = {2026},
  url    = {https://github.com/cycle-in/nbfnet-low-vram-reproduction},
  note   = {Test MRR 0.4178, bit-exact deterministic rerun, full-process audit}
}
```

**本仓库在原实现之上的增量工作：**

- 单卡 `b16 × 4` 梯度累积配方（6 GB 显存跑满 20 轮，5741–5838 MiB 常驻实测）
- `resume_train.py`：检查点原子写入 + 自动归档 + 余弦退火 + 平台期判定 + 精确续 epoch
- `eval_ckpt.py` / `audit_full.py` / `eval_audit.py` / `analyze_audit.py`：进程隔离评估、权重体检、
  逐查询 rank 捕获（76,002 条随仓库发布）、bootstrap CI、按关系分解
- 完整的实验台账、预注册评估纪律、崩溃归因复盘、来源 / 泄漏 / 作弊三重审计
- 长文《神经符号学习笔记》：小 batch 梯度噪声分析、lr 区间观察的实证、15 条踩坑记录

**数据：** FB15k-237（Toutanova & Chen, 2015），版权归原作者，本仓库不分发数据。
**上游代码：** NBFNet 与 torchdrug 均为 MIT 许可；本仓库的增量部分同为 MIT。

---

### 不随仓库发布

```
ab_site_packages/   4.7 GB  第三方 site-packages
_tmp/               581 MB  C++ 扩展编译缓存 / 临时 Python
gnn-lab/cache/      7.6 GB  数据集缓存
*.pth               51 MB/个（权重走 Releases）
_nbfnet_*.log       训练日志（保留一份作证据即可）
```

```gitignore
_tmp/
ab_site_packages/
gnn-lab/cache/
*.pth
*.dmp
_nbfnet_*.log
pip-*/
.pnpm-store/
```
