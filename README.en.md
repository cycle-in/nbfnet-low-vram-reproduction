
# FB15k-237 · Single-GPU (6 GB) Reproduction of NBFNet

A 6 GB consumer mining GPU reproduces the official NBFNet (NeurIPS 2021, 4×V100) result on
FB15k-237 under the same test protocol. The preregistered protocol, full training curve,
day-by-day ledger, crash postmortem and audits ship with the code.

简体中文 | [English](README.en.md)

---

## Results

Final checkpoint `model_epoch_11.pth` (valid MRR 0.421726, the highest of the 20 epochs), selected
by the preregistered rules (model selection by valid only; test evaluated exactly once, see
[`TEST_PROTOCOL.md`](NBFNet-official/ab_test/armB-20261122/TEST_PROTOCOL.md)):

| Metric | This reproduction (test) | Official (test) | Δ |
|---|---|---|---|
| MRR | 0.4178 (bootstrap 95% CI [0.4136, 0.4218]) | 0.415 | +0.0028 |
| Hits@1 | 0.3249 | 0.321 | +0.0039 |
| Hits@3 | 0.4587 | 0.454 | +0.0047 |
| Hits@10 | 0.5983 | 0.599 | −0.0007 |
| MR (lower is better) | 116.5 | 114 | +2.5 |

- valid MRR 0.4217 (CI [0.4173, 0.4262]); the valid→test drop is −0.0039, inside the preregistered audit band −0.0035 ~ −0.0045
- 2 exploratory test evaluations (ep4 / ep5), pre-allowed by the protocol, logged, used for no selection decision
- Official numbers source: [DeepGraphLearning/NBFNet](https://github.com/DeepGraphLearning/NBFNet) (NeurIPS 2021)

### Hardware difference from the official setup

| | Official | This reproduction |
|---|---|---|
| GPU | 4 × V100 (32 GB) | 1 × P106-100 (6 GB, mining card) |
| Total VRAM | 128 GB | 6 GB |
| Queries per step | 256 (batch 64 × 4 GPUs) | 64 (micro 16 × accumulation 4) |
| Updates per epoch | ≈1063 | ≈4252 |
| Wall clock per epoch | not published | ≈8.9 h (from consecutive crash-free timestamp pairs) |
| Total elapsed | not published | 18 days (11-13 → 12-01, ≈430 h) |
| CPU / RAM | not stated | Xeon E3-1231 v3 / 16 GB |

Overall: MRR / H@1 / H@3 sit +0.003 ~ +0.005 above official, H@10 is flat (−0.0007), MR slightly
worse. The bootstrap CI covers the official value; we describe this as "matching and slightly
exceeding the official result with ~1/20 of the official GPU memory (6 GB vs 128 GB)", without a significance claim.

### Determinism: audit rerun is bit-exact

An audit script that captures per-query ranks (monkey-patches the official `evaluate`, computes
ranks with the exact official formula, consumes no RNG) re-ran both splits in independent processes:

| Split | Reported | Audit rerun | Abs. diff | Queries |
|---|---|---|---|---|
| test | 0.41778475046157837 | 0.41778475046157837 | 0.000e+00 | 40,932 |
| valid | 0.42172595858573914 | 0.42172595858573914 | 0.000e+00 | 35,070 |

The numbers match to 17 decimal digits: the reported result is the deterministic output of this
code, data and training run, not a pick among multiple runs. All 76,002 per-query ranks ship with
the repository (`NBFNet-official/ab_test/armB-20261122/audit_epoch_11_{test,valid}.json` — viewable
without downloading any weights) for paired tests, per-relation breakdowns and bootstrap.

---

## Approach notes

**1. `b16 × gradient_interval 4`: reaching the official batch scale via gradient accumulation**

The official setup takes 256 queries per step (batch 64 × 4 GPUs), which a 6 GB card cannot fit.
It is split into 4 micro-steps (16 queries each) with accumulation over 4 steps before each update.
Updates per epoch go from 1063 to 4252 (~4×) at ≈8.9 h per epoch — the same wall clock, about 4×
the optimization steps, which also relates to the lr observation below.

**2. VRAM usage: 5741–5838 MiB / 6144 MiB resident, 20 epochs without OOM**

```
Resident VRAM   5741–5838 MiB / 6144 MiB (~5% headroom)
Peak (eval)     ≈5900 MiB
```

Three things make this work: micro-batch down to 16, `full_batch_eval` used only at evaluation
time, and memory reuse on the torch side. The configs in this repo are the final versions —
reusable as is.

**3. Evaluation discipline and audits**

- **Preregistered selection rule**: model selection by valid only; test evaluated exactly once (see
  [`TEST_PROTOCOL.md`](NBFNet-official/ab_test/armB-20261122/TEST_PROTOCOL.md))
- **Process isolation for evaluation**: key checkpoints are recomputed in an independent process
  (`gnn-lab/eval_ckpt.py`), so in-training memory state cannot affect evaluation
- **Weight checkup**: `gnn-lab/audit_full.py` checks every checkpoint for NaN/Inf, dead tensors,
  dead rows in relation matrices, optimizer second moments, and cross-checkpoint drift — run after
  every save
- **Cross-protocol red line**: the valid 0.4217 is never compared against the official 0.415;
  only the test 0.4178 is comparable
- **Four-layer audit** (full version: [`NBFNet_作弊与质量全面审计.md`](NBFNet_作弊与质量全面审计.md)): static — data is canonical (272,115 / 17,535 / 20,466 rows, mtimes untouched),
  evaluation code byte-identical upstream, config differs from the official yaml in 3 lines (batch
  split only); model — 0 NaN / 0 Inf / 0 all-zero tensors; reproduction — both splits bit-exact
  (table above); statistics — per-relation breakdown over all 224 test relations (mean 0.4213 ≈
  overall 0.4178) shows no relation-specific anomalies; the worst relations are exactly the
  small-sample hard ones (n=1–5)
- **Leakage checks**: exact-triple and inverse (t, r, h) intersections across splits are all 0;
  the 244 inverse-overlap pairs between valid and test are an inherent property of FB15k-237
  (equally present for the official setup and all methods)

**4. Crash investigation: attribution and fix of 18 event-level crashes**

> Dialog signature: an instruction referencing `0x...0070`, which could not be read — the same signature
> runs through all 18 event-level crashes. Below is one archived instance (screen capture; instruction
> addresses vary with ASLR). Full evidence list in [`postmortem_assets/`](NBFNet-official/ab_test/armB-20261122/postmortem_assets/).

![python.exe 0xC0000005 dialog (read 0x...0070, screen capture)](NBFNet-official/ab_test/armB-20261122/postmortem_assets/dialog_read0x70_screenshot.png)

18 event-level `0xC0000005` crashes (11-14 → 11-22, all logged as Event 1000) plus several
dialog-only crashes (no event log; counted by user witness); the 12 recorded, loss-bearing crashes
sum to 45.9 hours of training loss. Seven hypotheses were eliminated (overclocking / VRAM / RAM /
compiler / TDR / HAGS / driver). Root cause: an AI-hallucination artifact — a `sitecustomize.py` diagnostic hook generated by the
AI assistant during early troubleshooting (written into `site-packages` on 11-14), whose assumed
safety ("periodically walking every thread's stack is harmless") does not hold:
`faulthandler.dump_traceback_later(300, repeat=True)` walks threads without holding the GIL,
races the training thread's frame unwind, and dereferences a freed tstate. The defect surfaced as
0xC0000005 precisely through Windows 11's multithreaded scheduling (watchdog thread × training
thread). Deleting the hook on 11-24 21:36 fixed it: ≈148 hours with zero crashes until the run finished
(process exit 12-01 01:49; ep20 checkpoint saved 01:28:34) — all 20 epochs, ~14× the previous best
of 10h46m. The turning point of the investigation
was a human observation — the crash dialog sat there while training kept running — which
overturned the standing attributions. Full write-up: [`POSTMORTEM_0xC0000005.md`](NBFNet-official/POSTMORTEM_0xC0000005.md)
(English); the Chinese timeline is in [`run_log.md`](NBFNet-official/run_log.md).

---

## Environment

| Component | Version | Notes |
|---|---|---|
| OS | Windows 11 | code is cross-platform; Linux should work too (this project tested Windows) |
| Python | 3.12.10 | python.org official embeddable distribution (MSC v1943) |
| PyTorch | 2.5.1+cu121 | |
| CUDA | 12.1 (runtime) | driver 582.99 |
| torchdrug | 0.2.1 | source install, patches required (see below) |
| Compiler | MSVC Build Tools 2022 (`-vcvars_ver=14.37`) | first run compiles the C++ extensions |
| GPU | P106-100 6 GB | mining card, no display output (display is a separate AMD R5 240) |

**Patch list for torchdrug 0.2.1 on torch 2.x (as tested):**

① Header paths (mandatory, otherwise compilation fails):

```diff
# spmm.h / rspmm.h
- #include <ATen/SparseTensorUtils.h>
+ #include <ATen/native/SparseTensorUtils.h>
```

② If linking fails with `LNK1104: cannot open python310.lib` → copy the matching python3xx.lib
into `<python>\Scripts\libs`.

③ Four dated local patches (everything else byte-identical upstream; ready-to-apply unified diffs in [`patches/`](patches/)):

- `patches/0002-torchdrug-extension-headers-include-path.patch`: `spmm.h` / `rspmm.h` header paths (mandatory on torch 2.5)
- `patches/0003-torchdrug-core-engine-load-state-compat.patch`: `torchdrug/core/engine.py` checkpoint-loading compatibility with newer torch
- `patches/0004-torchdrug-utils-torch-msvc-o2.patch`: `torchdrug/utils/torch.py` Windows/CUDA JIT compile path (`TORCHDRUG_STRICT_CUDA_MSVC` switch, `TORCHDRUG_CUDA_HEADERS` parameterization, `-Ofast`→`-O2`)
- `patches/0001-nbfnet-run.py-checkpoint-every-epoch.patch`: `script/run.py` checkpoint save frequency (one epoch costs ~9 h on one card; less to lose on a crash; route A only)

④ Two torchdrug upstream findings (both are upstream default behaviors, unrelated to the crashes) — filed upstream as issues/PRs:

- Upstream defaults to `-Ofast` (fast-math float reassociation → numerical nondeterminism) — we force `-O2`; issue [#267](https://github.com/DeepGraphLearning/torchdrug/issues/267), PR [#269](https://github.com/DeepGraphLearning/torchdrug/pull/269)
- Upstream defaults to `sparse_coo_tensor_unsafe` (skips index checking) — we fall back to the checked path; issue [#268](https://github.com/DeepGraphLearning/torchdrug/issues/268), PR [#270](https://github.com/DeepGraphLearning/torchdrug/pull/270)

---

## Quick start

**① Environment**

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
git clone https://github.com/DeepGraphLearning/torchdrug.git && cd torchdrug
git apply /path/to/nbfnet-low-vram-reproduction/patches/0002-*.patch \
          /path/to/nbfnet-low-vram-reproduction/patches/0003-*.patch \
          /path/to/nbfnet-low-vram-reproduction/patches/0004-*.patch   # header paths / checkpoint-load compat / MSVC + -O2 compile path
python -m pip install -e .
cd .. && git clone https://github.com/DeepGraphLearning/NBFNet.git && cd NBFNet
git apply /path/to/nbfnet-low-vram-reproduction/patches/0001-*.patch   # optional: per-epoch checkpointing (route A only)
cd ../..
```

Environment variables (the exact set used):

```bash
export TORCH_EXTENSIONS_DIR=~/.cache/torch_ext_nbfnet    # JIT cache (a dedicated dir avoids broken caches; see official FAQ)
export TORCHDRUG_STRICT_CUDA_MSVC=1                      # Windows: strict MSVC compile path (pairs with the torch.py patch)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # long-run VRAM stability
export PYTHONMALLOC=malloc                               # habit kept from the crash investigation
```

**② Data**

```
FB15k-237 → ~/datasets/knowledge_graphs/
  fb15k237_train.txt   fb15k237_valid.txt   fb15k237_test.txt
(14,541 entities / 237 relations / 272,115 training triples; valid 17,535 / test 20,466)
```

**③ Training (single GPU, two routes)**

```bash
# Route A: plain official entry point
python script/run.py -c config/knowledge_graph/fb15k237_b16g4.yaml --gpus [0]

# Route B: hardened harness entry point (what this reproduction actually used)
#   crash-auto-resume · atomic checkpoint writes · auto-archive · plateau-triggered
#   cosine annealing · eval-failure downgrade
python gnn-lab/resume_train.py --config config/knowledge_graph/fb15k237_b16g4.yaml \
    --run-dir <run_dir> --start-epoch 0
```

**④ Resume / single-checkpoint evaluation / weight checkup**

```bash
# Evaluate one checkpoint standalone (valid or test)
python gnn-lab/eval_ckpt.py --config config/knowledge_graph/fb15k237_b16g4.yaml \
       --ckpt <ckpt.pth> --split test --out metric_test.json

# Full weight checkup
python gnn-lab/audit_full.py --ckpt <ckpt.pth> --prev <prev.pth>
```

> Preregistered protocol reminder: select the model by highest valid; report test exactly once;
> log any exploratory test look and let it affect nothing; write every deviation into the
> protocol file.

**⑤ Audit rerun (per-query ranks + bootstrap CI + per-relation breakdown)**

```bash
# Audit rerun: per-query rank capture + aggregate check (must reproduce reported numbers bit-exact)
python gnn-lab/eval_audit.py --config config/knowledge_graph/fb15k237_b16g4.yaml \
    --ckpt <ckpt.pth> --split test --out audit_test.json

# bootstrap CI + per-relation breakdown
python gnn-lab/analyze_audit.py --audit audit_test.json \
    --raw <fb15k237_test.txt> --relation-breakdown
```

# one-command end-to-end check: download the released ep11 checkpoint, evaluate, compare against 0.417785
bash verify.sh

---

## Training details and pitfalls

### Hyperparameters (two differences from official, both declared)

```yaml
model:      NBFNet, input_dim 32, 6 layers hidden 32, distmult message, PNA aggregate,
            short_cut / layer_norm / dependent / remove_one_hop all on
criterion:  BCE, num_negative 32, strict_negative
optimizer:  Adam, lr 5e-3
engine:     batch_size 16 × gradient_interval 4 = effective 64 scale
train:      20 epochs
eval:       full_batch_eval: yes
```

Differences from the official yaml: ① `batch_size: 16` + `gradient_interval: 4` (VRAM constraint,
equivalent optimization semantics); ② lr schedule — official is constant 5e-3, this reproduction
holds 5e-3 for epochs 1–6 then anneals by cosine to 5e-4 (6→20) once a plateau is detected. The
hand-written scheduler makes lr a pure function of (start, end, epoch), so crash-resume
auto-aligns without restoring last_epoch.

### 20-epoch valid curve (excerpt)

![20-epoch valid MRR and lr schedule (full curve, no cherry-picking)](NBFNet-official/ab_test/armB-20261122/training_curve.png)

```
epoch 11  0.421726  ← highest of the run (lr ≈ 4.2e-3)
epoch 14  0.420962 ✚
epoch 16  0.419980
epoch 18  0.418303
epoch 20  0.416653   (lr down to 5.6e-4)
```

✚ = in-loop evaluation failed (the official filtered-ranking step allocates ~4 GB host memory and
hit OOM); backfilled deterministically by an independent process. The full 20 epochs with the lr
column and timestamps: [`training_curve.csv`](NBFNet-official/ab_test/armB-20261122/training_curve.csv).

Observation: the effective lr band sits around 4.2e-3; annealing below it consistently cost a
little. A single-run observation, for reference only; full curve and analysis: chapter 18 of the
long-form notes.

### The paper trail (all in the repo)

| Document | Content |
|---|---|
| [`run_log.md`](NBFNet-official/run_log.md) | day-by-day experiment ledger: crash timeline, per-epoch timing, policy rulings |
| [`POSTMORTEM_0xC0000005.md`](NBFNet-official/POSTMORTEM_0xC0000005.md) | full 0xC0000005 attribution (7 eliminated hypotheses + event-log timeline + the 148h full-run zero-crash validation) |
| [`TEST_PROTOCOL.md`](NBFNet-official/ab_test/armB-20261122/TEST_PROTOCOL.md) | preregistered rules + exploratory test looks (2) + mid-run rulings |
| [`training_curve.csv`](NBFNet-official/ab_test/armB-20261122/training_curve.csv) / `.md` | full 20-epoch curve (valid MRR + lr + timestamps + ✚ backfill marks) |
| [`archive/manifest.txt`](NBFNet-official/ab_test/armB-20261122/archive/manifest.txt) | checkpoint SHA256 archive (18 entries, ep3–20; ep3 backfilled from the run directory) |
| `verify.sh` | one-command end-to-end check: download the released ep11 checkpoint → evaluate → compare against 0.417785 |
| [`PROJECT_JOURNEY.md`](PROJECT_JOURNEY.md) | the difficulties ledger: E/H/C/P/S/D series (symptom / impact / fix / lesson) + ten transferable lessons |
| [`NBFNet_作弊与质量全面审计.md`](NBFNet_作弊与质量全面审计.md) | four-layer anti-cheating audit + bit-exact rerun proof |
| [`NBFNet_开源前来源审计.md`](NBFNet_开源前来源审计.md) | source audit: byte-level evidence of the upstream/ours boundary |
| [`neurosymbolic-explained.md`](tensorlogic-lab/docs/neurosymbolic-explained.md) | long-form notes: 19 chapters incl. small-batch gradient-noise analysis, environment-deviation ledger, 15 recorded pitfalls |

The four most expensive of those 15 pitfalls: a self-installed watchdog crashing everything, the
4 GB eval-memory OOM, killing a live process after misreading "log stall" as a hang, and
misreading "process query failure" as "zero processes".

---

## Known limitations

**1. +0.0028 sits at the edge of the noise band — no "significant improvement" claim.**

- Evaluation is deterministic (verified: both splits re-run bit-exact), but training randomness is a single seed
- Historical valid fluctuation across epochs is ≈±0.002, so +0.0028 is about 1.4× that; the
  bootstrap 95% CI [0.4136, 0.4218] covers the official 0.415
- Direction consistency: MRR / H@1 / H@3 are all positive, and the valid→test drops of the other
  two checkpoints (−0.0035 / −0.0045) match the final model's (−0.0039)
- Reasonable phrasing: "matches and slightly exceeds the official result at small hardware cost"
- The internal target during training was 0.425; the final peak is 0.4217 (ep11, mid-annealing) — not reached, reported as is

**2. H@10 is flat (0.5983 vs 0.599); MR slightly worse (116.5 vs 114, lower is better).**
The gains concentrate in head hits (H@1/H@3). MR is dominated by the deepest tail: per-query ranks
show the worst 1% of queries contributing nearly 30% of the total rank sum while contributing less
than 0.01% to MRR; across the three test-evaluated checkpoints, MR and MRR moved in opposite
directions (±2–3 swings), so MR correlates weakly with quality. A sharper head and a slightly
deeper no-signal tail are two sides of the same behavior; decomposition and rerun:
`gnn-lab/analyze_mr.py`.

**3. Conclusions verified on one hardware setup and one seed.** The 6 GB card is a hard constraint;
on a bigger card (say 24 GB) the `full_batch_eval` memory peak and the effective lr band may both
change — do not transplant directly. The official numbers are not multi-seed averages either; not
running multiple seeds here was a preregistered decision (single-run reporting per KGC community
convention, with bootstrap CI + the full curve instead) — community reproductions serve as
additional seeds; issue reports are welcome.

**4. The 4 GB evaluation-memory peak.** `full_batch_eval: yes` makes torchdrug accumulate
predictions for the whole valid set in host memory (`(35070, 14541, 2)` float32 ≈ 4.08 GB). On a
16 GB machine, once the training process's private memory reaches 24 GB, evaluation exits with
`DefaultCPUAllocator: not enough memory`. This repo's handling: checkpoints are saved before
evaluation, and a failed evaluation is recomputed by an independent process — a stopgap, not an
elegant fix.

**5. The probe incident: an AI-hallucination artifact, and a lesson on investigation order.** A
full week of the 18-crash saga went into drivers, TDR, HAGS, memory, and compilers, while the root
cause was a diagnostic hook produced by AI hallucination — the `sitecustomize.py` watchdog
installed on 11-14 17:26 (walking all threads every 300 s), whose safety assumption did not hold;
the defect was exposed through Windows 11's multithreaded scheduling as 0xC0000005 and fixed by
deleting the hook. The lesson, recorded in the postmortem and chapter 19.13 of the notes: check
"did I inject anything into this environment myself" first, then version drift, then hardware,
then code — and review AI-generated tool code before installing it.

**6. Time economics.** Total elapsed ≈430 h over the 18-day campaign (11-13 → 12-01, including the
S2/AB era): ≈178 GPU-hours of effective training, 45.9 h lost to crashes, and most of the rest went
into crash attribution (evaluation and write-ups included). With a clean environment from the start,
the same result would have taken ≈9–10 days (the armB main line alone: 11-22 → 12-01, 9 days).

**7. Transductive setting + dataset-inherent overlap.** Entities appearing in the training graph
are part of the task definition (same as official and all literature); FB15k-237's inherent 244
valid∩test inverse-overlap pairs are equally present for the official setup and all methods.

---

## Citation & acknowledgments

**Original paper / official implementation:**

```bibtex
@article{zhu2021neural,
  title   = {Neural bellman-ford networks: A general graph neural network framework for link prediction},
  author  = {Zhu, Zhaocheng and Zhang, Zuobai and Xhonneux, Louis-Pascal and Tang, Jian},
  journal = {Advances in Neural Information Processing Systems},
  volume  = {34},
  year    = {2021}
}
```

**This reproduction:**

```bibtex
@software{nbfnet_low_vram_reproduction,
  title  = {nbfnet-low-vram-reproduction: a full-process reproduction of NBFNet on a single 6GB GPU (FB15k-237)},
  author = {cycle-in},
  year   = {2026},
  url    = {https://github.com/cycle-in/nbfnet-low-vram-reproduction},
  note   = {Test MRR 0.4178, bit-exact deterministic rerun, full-process audit}
}
```

**Incremental work in this repo beyond the original implementation:**

- The single-card `b16 × 4` gradient-accumulation recipe (20 epochs within 6 GB, 5741–5838 MiB resident)
- `resume_train.py`: atomic checkpoint writes + auto-archive + cosine annealing + plateau detection + exact epoch resume
- `eval_ckpt.py` / `audit_full.py` / `eval_audit.py` / `analyze_audit.py`: isolated-process evaluation,
  weight checkup, per-query rank capture (76,002 ranks ship with the repository), bootstrap CI, per-relation breakdown
- The complete experiment ledger, preregistered evaluation discipline, crash attribution, and the
  source / leakage / cheating triple audits
- Long-form notes: small-batch gradient-noise analysis, the empirical lr-band observation, 15 recorded pitfalls

**Data:** FB15k-237 (Toutanova & Chen, 2015); all rights with the original authors; not
redistributed here. **Upstream code:** NBFNet and torchdrug are MIT-licensed; the additions in
this repo are MIT as well.

---

### Not shipped with the repo

```
ab_site_packages/   4.7 GB  third-party site-packages
_tmp/               581 MB  C++ extension build cache / temp Python
gnn-lab/cache/      7.6 GB  dataset cache
*.pth               51 MB each (weights go to Releases)
_nbfnet_*.log       training logs (keep one copy as evidence)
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
