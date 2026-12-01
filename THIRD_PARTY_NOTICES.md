# Third-party notices

This repository builds on third-party projects. Their licensing terms are
reproduced below (pointers) and their modifications are declared here, as
required by the respective licenses.

## 1. NBFNet (vendored)

- Upstream: https://github.com/DeepGraphLearning/NBFNet
- Vendored revision: commit `eb49ff2` ("compatible with TorchDrug 0.2.1"),
  under [`NBFNet-official/`](NBFNet-official/). All other upstream files are
  byte-identical (verified blob-by-blob against the upstream commit).
- License: MIT — see [`NBFNet-official/LICENSE`](NBFNet-official/LICENSE).
- Modifications: `script/run.py` (checkpoint save frequency, one epoch per
  save) — see [`patches/0001-nbfnet-run.py-checkpoint-every-epoch.patch`](patches/0001-nbfnet-run.py-checkpoint-every-epoch.patch)
  and the in-file "vendored patch" comment.

## 2. TorchDrug (patched, not vendored)

- Upstream: https://github.com/DeepGraphLearning/torchdrug, tag `v0.2.1`.
  This repository does not distribute TorchDrug source; users install it
  separately and apply the patches below.
- License: Apache License 2.0 — Copyright (c) 2021 MilaGraph.
  https://github.com/DeepGraphLearning/torchdrug/blob/master/LICENSE
- Local patches ( [`patches/`](patches/) ) modify the following files; the
  modified files carry in-source `vendored patch` comments stating that the
  files were changed (Apache-2.0 §4(b)):

  | Patch | File(s) | Change |
  |---|---|---|
  | [`0002-torchdrug-extension-headers-include-path.patch`](patches/0002-torchdrug-extension-headers-include-path.patch) | `torchdrug/layers/functional/extension/spmm.h`, `rspmm.h` | header moved in torch 2.5: `<ATen/SparseTensorUtils.h>` → `<ATen/native/SparseTensorUtils.h>` |
  | [`0003-torchdrug-core-engine-load-state-compat.patch`](patches/0003-torchdrug-core-engine-load-state-compat.patch) | `torchdrug/core/engine.py` | checkpoint loading: filter non-tensor entries and load with `strict=False` (torch 2.5 compat) |
  | [`0004-torchdrug-utils-torch-msvc-o2.patch`](patches/0004-torchdrug-utils-torch-msvc-o2.patch) | `torchdrug/utils/torch.py` | Windows/CUDA JIT compile path: pre-built `.pyd` reuse, strict-MSVC switch (`TORCHDRUG_STRICT_CUDA_MSVC`), `-Ofast`→`-O2` (numerical determinism), optional extra headers via `TORCHDRUG_CUDA_HEADERS`, checked `sparse_coo_tensor` fallback |

## 3. FB15k-237 dataset

- Introduced in Toutanova & Chen, 2015, "Observed versus latent features for
  knowledge base and text inference".
- Not distributed by this repository. The official NBFNet code downloads it
  automatically into `~/datasets/knowledge_graphs/`; all rights remain with
  the original authors.
