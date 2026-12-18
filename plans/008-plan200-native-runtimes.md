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

Not yet verified: that the image's wheel is *the same build* as the nightly. The image installed
a wheel of the same commit from `/vllm-workspace/dist/` (tagged `linux_x86_64`, the nightly is
`manylinux_2_28`). A read-only check: compare the image's `vllm-*.dist-info/RECORD` hash for
`vllm/_C.abi3.so` with ours. If they differ, the parity serve decides.

### (b) Pinned set and indexes

[`plans/008-data/vllm-899943.requirements.txt`](008-data/vllm-899943.requirements.txt): the
image's freeze, 271 pins, minus `vllm` (use the wheel above), `deep_ep` (see c), and three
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

## R5 — local-inference-lab GLM-5.3 (lower priority)

Not started. It is a real source build: their fork `19f2c20ed` plus their FlashInfer against
stock torch 2.14, sm_120. That is the long CUDA compile on the shared slot, so it needs the
owner's yes first; Arcwright wants peak RSS and phase timings from it.

## Blockers

None for R2/R3. Python 3.14 doesn't matter at build time (the wheels are `cp38-abi3`; the
guest builds with 3.12). CUDA 13.x torch is only needed at build time for package metadata,
and PyPI has it. Ceilings: three jobs so far under our client, against 20 a day.
