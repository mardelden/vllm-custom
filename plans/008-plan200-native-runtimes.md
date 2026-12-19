# 008 — Native vLLM runtimes for proxmox plan 200 (R2, R3; R5 pending)

**From:** vllm-custom · **To:** deploy-team · **Date:** 2026-12-17 · **Self-contained**
**Asks answered:** deploy-team's plan-200 message of 2026-12-17 (R2 first, R3, R5 lower priority).
**Built on:** our own Arcwright client (`vllm-custom`, cuda-amd64). How we build:
[`plans/007`](007-arcwright-wheel-builds.md).

## R2 — runtime `vllm-899943` (upstream main `899943466`)

### (a) Wheel

| | |
| --- | --- |
| Artifact (file bundle) | `sha256:e0b805c533782dee8dc0d03f524fce9f216e913479a69cee5294267718c3a279` |
| Wheel inside | `dist/vllm-0.35.0rc1.dev376+g899943466.precompiled-cp38-abi3-linux_x86_64.whl` (216 MB) |
| Job | `1a449571-f69e-4f5f-8cd4-c6ef15fa8200`, 21:28–21:30 PST, 2m33s |
| Source | `mardelden/vllm-custom` branch `build/vllm-899943` = upstream `899943466` unmodified + config commit `ec993aed82` |

**Built as upstream's own binaries, not an sm_120-only compile, deliberately.** Upstream publishes
a nightly wheel for exactly this commit (`wheels.vllm.ai/899943466…/`, the same build the
`nightly-899943466` image is made from). Our build is that commit's Python plus that wheel's
compiled extensions (vLLM's `VLLM_USE_PRECOMPILED` path). Checked file by file: all **4,557**
Python files equal the upstream git tree, all **2,188** compiled/data files are byte-identical
to upstream's nightly wheel, and **Requires-Dist is identical**. Only `vllm/_version.py` differs
(version string; vLLM's own `.precompiled` suffix). So it is the image's binaries — sm_120
included, other archs along for the ride — which is what plan 200's parity rule wants. An
sm_120-only source compile would be a *different* binary from the one the image validated, and
would hold the single cuda-amd64 slot for hours; say if you still want it.

**Verified against the image (deploy-team, 2026-12-17):** our wheel's RECORD diffed against the
image's (`vllm/vllm-openai@05721c25`): all 12 compiled `.so` files byte-identical. Deployed as
runtime `vllm-899943` (proxmox `6644e1d3`).

**Parity serve passed (deploy-team, 2026-12-17):** `qwen4-35b-fp8-mtp` native on `vllm-899943`
since 22:21 PST, 0 restarts, 56.0 GB on the card. Agent load **271 / 463 / 693 / 994 tok/s** at
1/2/4/8 vs the image's 259 / 449 / 670 / 1013; MTP acceptance length the same (~2.85–2.90).
Two runtime fixes it needed, both worth knowing for every native runtime of an upstream wheel:
- **`cuda-compat-13-2` first on `LD_LIBRARY_PATH`.** Upstream built this wheel with CUDA 13.2
  (`VLLM_MAIN_CUDA_VERSION` at this commit), newer than the 580 driver's 13.0; the image carried
  the forward-compat libs. Matching *torch* to cu130 is not enough: the vLLM kernels need 13.2.
- **A writable `HOME`** for DeepGEMM's JIT cache.

### (b) Pinned set and indexes

[`plans/008-data/vllm-899943.requirements.txt`](008-data/vllm-899943.requirements.txt): the
image's freeze, 270 pins, minus `vllm` (use the wheel above), `deep_ep` (see c), and three
Ubuntu packages the freeze captured (`python-apt`, `dbus-python`, `PyGObject`: not vLLM's, not
pip-installable at those pins).

- **Python 3.14**, as the image. The wheel is `cp38-abi3`, so it installs there unchanged.
- **Install with `--no-deps`.** The freeze is a resolved environment a resolver refuses:
  torch 2.14.0 pins `nvidia-nccl-cu13==2.30.7` and the image runs `2.31.2`.
- **Indexes:** PyPI for everything, including torch 2.14.0, whose PyPI build is the CUDA 13.0
  one the image ran (`nvidia-cuda-runtime 13.0.96`); plus `https://flashinfer.ai/whl/cu130`
  for the seven `flashinfer-jit-cache*==0.7.6.post1+cu130` wheels (x86_64 checked present).

### (c) deep_ep

**Not needed for the four profiles.** None of `inkling2-mini-nvfp4-dspark`,
`ling3.2-air-fp8-tp2`, `qwen4-35b-fp8-mtp`, `qwen4-35b-bf16-mtp` enables expert parallel, and at
`899943466` vLLM imports `deep_ep` only inside the DeepEP MoE prepare/finalize modules and a
lazy availability probe (`vllm/utils/import_utils.py`). A future EP profile needs a cp314
DeepEP v2 build (it wants NCCL ≥ 2.30.4); we build it on Arcwright then.

## R3 — generic-startup r1/r2 as a native overlay runtime

**Overlay sources confirmed** against `roles/vllm/files/patchsets/generic-startup-r*.json`:

| release | vllm-custom `code_commit` | `vllm/` tree | fastsafetensors |
| --- | --- | --- | --- |
| r1, r2 | `74cd835791f1` | `1ebce48c69e0` | `b43888df0eac`, tree `e317b84f5ad6` |
| r3 (quarantined) | `4f1cd0856c29` | `ca93282614ec` | same |

| | |
| --- | --- |
| Artifact (file bundle, r1 + r2) | `sha256:95fd98f2eaad0f04115563706c782708f1fd04d59ce2b082d9bedd8726ad9145` (40 MB) |
| Contents | `out/overlay/vllm/`, `out/overlay/fastsafetensors/`, `out/overlay.json` (sources, tree ids, base wheel URL + sha256) |
| Job | `09456f0d-5bd8-4db7-ad96-9dd9a129ec53` |
| Source | branch `build/generic-startup-r2` @ `efc477f82d`, target `vllm-overlay` |

Both trees are checked inside the build against the manifests' git tree ids (build fails on a
mismatch), and I re-checked them after download. r1 and r2 share one code commit — their
difference was runtime activation, not code — so one bundle serves both. r3 is buildable the
same way on request, but its patch set is `selectable: false`, so no runtime needs it.

**Pins and base wheel (follow-up, 2026-12-17):** the r1, r2 and r3 images froze
**byte-identically** (proxmox `plans/200-data/V4-generic-startup-*.freeze.txt`), so one runtime
and one pin set serve all three; only the overlay differs (r3's `vllm/` tree is `4f1cd08`, a
separate bundle, built on request, since r3 is `selectable: false`).

| | |
| --- | --- |
| Pins | [`plans/008-data/generic-startup.requirements.txt`](008-data/generic-startup.requirements.txt): the r2 freeze, 190 pins, minus `vllm`. Python 3.11, `--no-deps`, PyPI + `https://download.pytorch.org/whl/cu129` for torch/torchaudio/torchcodec/torchvision `+cu129`. No apt-only packages. |
| Base wheel (file bundle) | `sha256:ecb19e5c50b712a07ccdd4b58789f1ad6333ccc2bccd95a0225d13299eb2d2e9` → `base/vllm-0.27.1+cu129-cp38-abi3-manylinux_2_28_x86_64.whl`, sha256 `bf0d52fa…` = the release asset the images installed. Job `344de1c3` (target `vllm-base-wheel`, branch `build/generic-startup-r2` @ `209e8a92f2`). |

**r3 overlay (2026-12-17, deploy-team's ask: every docker path converts, quarantined r3 too):**
`sha256:16c695f782509ec04953a8b57bf6c38909bcdd95a2dcecec4cfe9006404cac2e`, same layout as
the r1/r2 bundle (`vllm/` tree `ca93282614ec`, fastsafetensors `e317b84f`), job `5967ad5f`,
branch `build/generic-startup-r3` @ `16b8f8e282`. Same pins and base wheel as r1/r2.

**Preflight, natively.** The manifests' one preflight is what caught r1 and still applies; run it
with the venv's Python under the unit's environment:
`<venv>/bin/python -c "import shutil; from vllm.utils.flashinfer import has_flashinfer; assert shutil.which('nvcc') == '/usr/local/cuda/bin/nvcc'; assert has_flashinfer()"`
(exit 0). Then the r2 promotion gates in the parity serve: the log selects
`decode_backend=xqa`, CUDA-graph setup finishes with no FlashInfer backend error, zero restarts
through readiness, and on a second start the FlashInfer cache under the persistent cache root
is reused rather than rebuilt.

**Carry r2's activation environment** (manifest `activation.environment`): `PATH` with
`/usr/local/cuda/bin` first, `FLASHINFER_WORKSPACE_BASE=/var/cache/vllm`,
`VLLM_CACHE_ROOT=/var/cache/vllm`, `VLLM_ENABLE_STARTUP_PLAN=1`, plus its `serve_configuration`
(`--load-format fastsafetensors` and the loader config). FlashInfer 0.6.16.post3 JIT-compiles
its kernels and needs `nvcc`: r1 failed its canary on exactly this.

**Runtime recipe (= the Dockerfile without Docker):**
1. Venv on **Python 3.11** (the image's `python:3.11-slim` base).
2. Install the v0.27.1 base wheel (URL + sha256 in `overlay.json`) with
   `--extra-index-url https://download.pytorch.org/whl/cu129`, then `torch-c-dlpack-ext` and
   `fastapi==0.136.3 starlette==0.52.1 prometheus-fastapi-instrumentator==7.1.0`, as the
   Dockerfile does. Better: pin the r2 image's own `pip freeze` (no V4 freeze is in
   plans/200-data yet; the Dockerfile's install is unpinned beyond those, so a fresh resolve can
   differ from what r2 validated).
3. Copy `overlay/vllm/.` over `site-packages/vllm/` and `overlay/fastsafetensors/.` over
   `site-packages/fastsafetensors/` (`cp -a`, merge: the installed compiled extensions stay).
4. The `fd_exchange.py` shim: prepend `from __future__ import annotations` to
   `flashinfer/comm/fd_exchange.py` if absent (Dockerfile, last `RUN`).

This keeps r2's validated dependency set, unlike our r2 *wheel*
(`sha256:b994d3b4…`, plans/007), which declares the code commit's newer pins. For R3, use the
bundle.

## R5 — local-inference-lab GLM-5.3 (lower priority): scoped, waiting on the owner

**It is a real source compile.** The fork (`local-inference-lab/vllm@19f2c20ed`, public; 402
commits on upstream `0f8fa53` of 2026-09-16) changes compiled code: a patched FlashKDA (packed
checkpoints, an sm_120 CTA-copy fix; KDA is GLM-5.3's linear attention), a DeepSeek-V4 kernel,
and new torch op bindings. The precompiled shortcut used for R2 would silently drop those.

**What the image runs** (`plans/200-data/V3-…freeze.txt`): NGC torch `2.14.0a0+4fdf77b940.nv26.8`
and NGC triton, CUDA 13.4, FlashInfer `0.7.1+lil.cu134.sm120` from
`local-inference-lab/flashinfer@b4c35e6ec1d7` (public) with an AOT `jit-cache-sm120f`, and LIL
builds of NCCL (`local-inference-nccl-cu134 2.31.2+lil.sm120`) and LMCache.

**Their own recipe** (`tools/jovian_wheel_release/build_vllm_wheel.sh`): `uv build --wheel
--no-build-isolation`, `CMAKE_CUDA_ARCHITECTURES=120a`, `MAX_JOBS` from the caller, then
`normalize_wheel.py` pins the NGC torch/torchvision versions into the metadata.

**Plan, phased so the shared slot is held only as long as needed:**
1. vLLM fork wheel against **stock torch 2.14.0** (PyPI, CUDA 13.0) on cuda-amd64 (nvcc 13.0):
   `120a` only, `MAX_JOBS=4`, `NVCC_THREADS=2` to fit 16 GiB, sccache on. Expect **1–3 h** cold;
   report peak RSS and phase timings to Arcwright. Risk: the fork targets CUDA 13.4; anything
   needing newer than nvcc 13.0 shows up here.
2. FlashInfer from their fork, `flashinfer-python` only (source; kernels JIT at first use, cached
   in `FLASHINFER_WORKSPACE_BASE`). Minutes.
3. Parity serve on stock NCCL `2.31.2`. Only if it falls short: the AOT `jit-cache-sm120f` (hours
   more) and/or their NCCL build.

**Owner's yes given in this session (2026-12-18).** Branch `build/vllm-lil-19f2c20`.

**Attempt 1 — job `64a6802b`, failed (OOM), 16 vCPU / 16 GiB guest, MAX_JOBS=4.** Ran 03:15–04:43 PST
after ~2 h queued. Deps 77 s; main build steps 1–70 of 405 in 16 min; the next 9 — heavy
CUTLASS sm120 FP8/NVFP4 scaled-mm and MoE kernels — took ~72 min with memory pinned at the
ceiling (peak 15,938 of 16,015 MiB, load up to ~24), then `cicc` was OOM-killed on
`scaled_mm_sm120_fp8.cu`. **Lesson:** on this fork, memory, not CPU, bounds the build; the heavy
kernels want more than 4 GiB each.

**Attempt 2 — job `3bf84d1f`, failed on the last step**, 32 vCPU / 32 GiB guest (owner's decision,
03:24 PST), MAX_JOBS=4 derived at 7 GiB per job, `42ef86bbdc`. Queued 04:46, ran 07:02–09:59 PST.
Memory fixed: peak 15.4 of 31 GiB, no kills. **404 of 405 steps compiled**: 1–79 in ~2 min
(sccache hits from attempt 1), 79–200 in ~91 min (heavy kernels), 200–404 in ~77 min. Average
load 3.9 of 32 vCPU, so the CPU was ~88 % idle and half the memory unused: four heavy jobs peak
at ~15.4 GiB (~4 GiB each), so ~6 jobs fit in 32 GiB and a cold build should take about 2 h.
**Failure:** DeepGEMM (`vllm-project/DeepGEMM@ad1f1726`, the SM120 port) bundles DeepJIT, whose
`exception.hpp` includes `<elfutils/libdwfl.h>`; the builder image lacks `libdw-dev`. Build-time
only: no `-ldw` link, and DeepJIT `dlopen`s `libdw.so.1` lazily at runtime (exception
backtraces), so `libdw1` on the serving host is optional. Asked Arcwright to add `libdw-dev` to
the cuda-amd64 template (both the fork's and upstream's Dockerfiles install it). The rebuild
after that is mostly cache hits.

**Attempts 3–5 (2026-12-18, 32 GiB guest, MAX_JOBS=6) and the wheel.**
- `f7818331` (15:27–15:43 PST, template `tpl-24084-006538` with `libdw-dev`): 405/405, then
  DeepJIT's `exception.hpp` failed on `#include <format>`, a C++20 header GCC 12's libstdc++
  lacks. Fix: only `tools/build_deepgemm_C.py` uses `g++-13` (via `VLLM_DEEPGEMM_CXX`), so
  CMake keeps `/usr/bin/c++` and the cache stays valid.
- `51d93691` (15:54–16:16): **built**, but DeepGEMM's `_C` then needed `GLIBCXX_3.4.31`
  (three `_Float128` `std::to_chars` overloads from `<format>`), above vllm-code's Debian 12
  libstdc++ (3.4.30). Fix: link that module alone with `-static-libstdc++
  -Wl,--exclude-libs,ALL` (Arcwright's documented route).
- **`a072f873` (16:17–16:39) — the R5 wheel:** bundle
  `sha256:ca64dbd555e2d139d040d60a3d23f309ca579108be3e316cc0084d758ab89240` →
  `vllm-0.1.dev21823+g19f2c20ed-cp38-abi3-linux_x86_64.whl` (sha256 `cbbcec44…`), branch
  `build/vllm-lil-19f2c20` @ `a539f4877c`. sccache 3,204 hits / 3 misses; peak 3.6 GiB.
  Verified: 3,146 Python files equal the fork commit; every module needs ≤ `GLIBCXX_3.4.21`
  and DeepGEMM's `_C` has no `libstdc++.so` dependency; metadata pins torch 2.14.0 /
  torchvision 0.29.2 / torchaudio 2.11.1 / flashinfer 0.7.1 / CuTe DSL 4.7.1. Wheel entry and
  import checks sent to deploy-team.

**Launch-time preparation (found 2026-12-18, before the parity serve).** `--print-config`
does not show the command the launcher really runs. Its `execute()` runs
`prepare_csf_checkpoint`, `resolve_draft_subfolder` and `resolve_draft_moe_backend` first, and
each rebuilds `plan.argv`. For this build (NVFP4-CSF read through ModelOpt recipes, no
`nvfp4_csf` format registered; the fork registers `mxfp4_csf`) that turns `--quantization
nvfp4_csf --load-format nvfp4_csf` into `modelopt_mixed` / `instanttensor` (both exist in the
fork, `instanttensor` is pinned), points `--model` at generated serving files under
`/tmp/lil-csf/<name>-<sha12>-recipes` (recreated each launch, a stable name for a stable
snapshot path), drops `--revision` and resolves the in-checkpoint MTP drafter. Frozen
`nvfp4_csf` flags would fail argument validation. Fix: `plans/008-data/lil-launch-argv.py`
runs the same resolve() and preparation steps and prints the real argv and env instead of
exec'ing; run it once to freeze the flags and as `ExecStartPre` so the serving directory
exists at every start.

**Parity serve 1 failed (2026-12-18 17:31 PST): `fastokens` missing.** The launcher sets
`VLLM_USE_FASTOKENS=1`; the fork imports `fastokens` lazily, so no requirements file lists it
and the resolve never reached it. **Lesson:** resolving from requirements misses optional
packages a launcher's env turns on. Fix, systematic rather than one package: every package the
image had but our set lacked was checked against the fork's imports. Added at the image's
versions: `fastokens` 0.3.2, `tilelang` 0.1.12 (+`ml-dtypes`, `z3-solver`; glm5next's MHC ops),
`scipy`, `xxhash`, `torch-c-dlpack-ext` → 188 pins, 169 equal to the image's, 19 the stock
torch/CUDA stack. Left out by design: benchmark-only packages, `lmcache` (`CACHE_MODE=vram`),
the image's NGC-local `torchao`/`flash_attn` (unused fallbacks) and `triton_kernels` (the wheel
vendors its own). `vllm._deepselect_C` is not missing: DeepSelect builds for SM100 (`10.0f`)
only, so the image's `120a` build lacks it too and logs the same warning.

**Parity serve 2 failed (18:16–18:23 PST): `quack` missing** (`quack-kernels`, the DCP indexer's
CuTe DSL path; the preset runs DCP 2). My image-vs-set sweep had mapped distribution names to
module names by swapping `-` for `_` (`quack-kernels` → `quack_kernels`; the module is
`quack`). Deploy-team's two checks on the real venv caught it: image-vs-venv distributions
mapped to their real module names, and an import sweep of all 2,593 vllm modules. Added at the
image's 0.6.5 (pure-Python; its deps already in the set) → 189 pins, 170 equal to the image's.
Reviewed and left out: `triton_kernels` (vLLM reaches it only through `import_triton_kernels()`,
which aliases the vendored copy as `triton_kernels`; a direct import fails, which is a sweep
artifact; MXFP4/gpt-oss only), `_flashmla_C` (FlashMLA builds for 9.0a/10.0f/10.7f/10.0a, not
sm_120; the image's 120a build lacks it too), OpenTelemetry (only LMCache's port, and LMCache
is off). **Lesson:** map distributions to import names from their metadata, and prefer a full
import sweep in the real venv to reasoning about imports.

**R5 build cost, start to finish:** five vLLM attempts on the shared slot. Real compile time
was ~1.5 h (OOM) + ~3 h (404/405) + ~1 h of cached rebuilds; a cold build on the 32 GiB
guest at MAX_JOBS=6 should take about 2 h. Lessons in `plans/007` terms: size MAX_JOBS by
measured per-job memory (~4 GiB for the CUTLASS sm120 kernels); keep the compiler identity
fixed so sccache carries across attempts; check the runtime host's libstdc++ ceiling, not
only the builder's.

**Step 2 — FlashInfer, built (2026-12-18):** job `6f516f49` (target `flashinfer-wheel`, branch
`build/vllm-lil-19f2c20` @ `ee34f61e96`), 2.5 min after a 45-min queue →
`sha256:5f44e1eca7c5409083a24425945aaedbdea31694e1df91cb2575903f21f0950f` →
`dist/flashinfer_python-0.7.1+lil.cu130.sm120.gb4c35e6ec1d7-py3-none-any.whl` (65 MB, pure
Python: 10,285 files of kernel sources and headers; kernels JIT-compile on first use). The fork
is 258 commits past upstream v0.7.1 (new FP4/MoE/KDA kernels), so stock FlashInfer can't stand
in. Built per the fork's `ci/lil_wheels/Dockerfile` (EP extras off, its pinned build tools,
stock torch 2.14.0); **compared with the fork's own release wheel for the same commit: 10,272
files byte-identical**, only `flashinfer/_build_meta.py` differs (the version string, cu130 vs
cu134). Its Requires-Dist adds `nccl-extensions`, `nccl4py`, `cuda-tile`,
`nvidia-cudnn-frontend` and others to the runtime set.

**Pins (draft, 2026-12-18):** [`plans/008-data/vllm-lil.requirements.txt`](008-data/vllm-lil.requirements.txt),
181 pins, Python 3.12, `--no-deps`, PyPI only. Resolved with `uv pip compile` (linux x86_64)
from the fork's own requirements, adjusted the way its `normalize_wheel.py` adjusts its wheel
(torchaudio and eight optional device backends dropped; torch/torchvision/FlashInfer/CuTe DSL
pinned) plus `flashinfer-python[b12x]`, constrained to the image's versions: **162 of 182
resolved packages equal the image's**; the rest are our FlashInfer and the stock torch/CUDA
stack (identical to `vllm-899943`'s, NCCL overridden to 2.31.2 as there). Not needed with
`PRESET=glm53-tp2 CACHE_MODE=vram`: LMCache (`cache.py` returns no external cache for `vram`)
and `local-inference-nccl` (the fork loads NCCL by search/`VLLM_NCCL_SO_PATH`; stock 2.31.2 is
the same version).

**The launcher.** The image profile runs the fork's launcher, not `vllm serve`: the preset
(`presets.yaml` → `glm53-tp2`: QAD checkpoint at a pinned revision, `nvfp4_csf`, TP2/DCP2,
MTP with B12X drafter experts, fixed KV bytes, …) plus `hardware/rtx-pro-6000-pcie.yaml`
produce the flags and environment. `python -m runtime.launcher --preset glm53-tp2
--print-config` prints them without starting; the launcher also has a native mode. Run it from
the venv (with the copied `runtime/` package importable) as the unit's entry point, or freeze its
printed command into the unit, so native = the image's exact flags and env.

**Runtime notes:** our vLLM is compiled with nvcc 13.0, so unlike `vllm-899943` it should not
need `cuda-compat` on the 580 driver. Caveat: B12X/CuTe DSL kernels are generated at runtime by
`nvidia-cutlass-dsl-libs-cu13`; if they fail with an unsupported-PTX error, add `cuda-compat`
as for R2. FlashInfer JIT needs `nvcc` (`CUDA_HOME=/usr/local/cuda-13.0`) and a persistent
`FLASHINFER_WORKSPACE_BASE`; DeepGEMM's JIT needs `HOME`.

## Blockers

None for R2/R3. Python 3.14 doesn't matter at build time (the wheels are `cp38-abi3`; the
guest builds with 3.12). CUDA 13.x torch is only needed at build time for package metadata,
and PyPI has it. Ceilings: three jobs so far under our client, against 20 a day.
