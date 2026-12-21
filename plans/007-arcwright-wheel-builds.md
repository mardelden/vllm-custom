# 007 — vllm-custom wheels built through Arcwright

**Status:** Implemented (pipeline proven on the r2 line) · **Date:** 2026-12-16
**Direction:** owner, 2026-12-16: every vllm-custom build goes through Arcwright; ask the
Arcwright team when blocked. Fleet context: proxmox plan 188, phase 3 ("vLLM wheels").
**Self-contained** — deploy-team can act on this without reading anything else.

## What exists

| | |
| --- | --- |
| Branch | `build/generic-startup-r2` = r2 code commit `74cd835` + one config commit `2e8f5c8a17` |
| Config | `arcwright.yaml` + `.arcwright/registry/vllm-wheel.yaml` (no `vllm/` change) |
| Builder | coordinator profile `cuda-amd64` (command builder), file-bundle output |
| Artifact | `sha256:b994d3b4ac9965f35c1ba62e31e66037ab9fae0d1907a4e378b47c5c33f4b8cc` (546 MB tar) |
| Wheel | `dist/vllm-0.27.1+gs.r2.g2e8f5c8a1-cp38-abi3-linux_x86_64.whl` |
| Jobs | `a6f509fb` (05:07–05:13 PST) and `e345ffec` (05:13–05:19 PST), separate keys |

## What it is

A **Python-only wheel**: this commit's `vllm/` package plus the compiled extensions and Rust
frontend of the base release wheel (`VLLM_USE_PRECOMPILED`, base =
`vllm-0.27.1+cu129-cp38-abi3-manylinux_2_28_x86_64.whl`). That is the same split the
generic-startup images made by copying `vllm/` over an installed v0.27.1 wheel, delivered as
one installable artifact instead of a host-built image. Nothing is compiled; a build takes
about 5.5 minutes, most of it downloading CUDA torch and the base wheel.

## Evidence

- **Contents, checked file by file** against both sources of truth: all **2,817** files under
  `vllm/` equal the r2 code tree as git blob ids; all **1,973** non-tree files (`.so`, Rust
  frontend, data) are byte-identical to the v0.27.1 base wheel. The only other difference is
  `vllm/_version.py` (the version string). Nothing is missing and nothing extra.
- **Reproducible:** three builds under different idempotency keys, each a real execution
  (separate temp dirs, separate base-wheel downloads), produced **one digest** — including
  one under our own client after Arcwright's cache change (`99dae4b0`, below).
- **Digest recomputed** locally after download; matches the published one.

## What deploy needs to know

1. **Dependencies are the code commit's, not the v0.27.1 image's.** The wheel declares
   `requirements/cuda.txt` of `74cd835`: `flashinfer-python==0.6.17`,
   `nvidia-cutlass-dsl==4.6.2`, `quack-kernels==0.6.4`, `humming-kernels==0.1.12`, plus new
   `instanttensor` and `huggingface_hub>=1.28`. The r2 image instead ran with v0.27.1's set
   (`flashinfer 0.6.16.post3` etc.), because the wheel installed first and the overlay only
   replaced Python files. Installing this wheel normally gives **a different environment from
   the validated r2 image**. To reproduce r2 exactly, install it with v0.27.1's requirements as
   constraints; to take the commit's own pins, treat it as a new release and re-run its gates.
   This is a release decision, not a build one.
2. **Install like the base:** `--extra-index-url https://download.pytorch.org/whl/cu129`
   (the compiled extensions are built against torch `2.13.0+cu129`, which both pin).
3. **fastsafetensors is not in it.** r2 also overlays `mardelden/fastsafetensors@b43888d`;
   that becomes its own Arcwright target when the image moves to wheels.
4. **Not yet run on a GPU.** `vllm-build` was down and `vllm-code` is serving; the acceptance
   (serve + short bench) needs a coordinated window.

## Lessons (each cost a build)

1. **`pip`/`uv` could not create their caches** (job `6e82d40c`). Arcwright's diagnosis: the
   build runs as `seat` (uid 501) with `HOME=/Users/mardel` baked into the cuda-amd64 image
   for every submitter (so builds stay reproducible; it is only a macOS-looking path), but
   `~/.cache` was left root-owned by the image build. Fixed in Arcwright `fa4ba3a` (every
   Linux command build gets a fresh `XDG_CACHE_HOME=/build/cache`). Until that release, set
   `XDG_CACHE_HOME` (or `UV_CACHE_DIR`/`PIP_CACHE_DIR`) into the project dir. **Do not move
   `HOME`**: `python3.12` is reached through `~/.local/bin`, and moving it can hide
   uv-managed Pythons. `2e8f5c8a17` does move it; it worked, but the next line should drop
   that. The guest is documented in `arcwright describe` → `command_builders.environment`.
2. **`pip wheel` tags it `cp312-cp312`** (job `3d6f5f69`), which won't install on the r2
   runtime's Python 3.11. Use upstream's own invocation, `setup.py bdist_wheel
   --py-limited-api=cp38`, for the `cp38-abi3` tag the extensions actually are.
3. **Set `SOURCE_DATE_EPOCH`** (here the code commit's time). The precompiled path extracts
   the base `.so` files at build time, so without it the zip carries build-time stamps and
   every build gets a new digest.
4. **No `.git` in the sandbox:** `setup.py` uses setuptools-scm, so the version is stamped with
   `VLLM_VERSION_OVERRIDE` from `ARCWRIGHT_SOURCE_COMMIT`.
5. Exclude `docs/` and `tests/` (`build.exclude`): 107 MiB → 52 MiB source archive.

## Submitting: our own client, not the operator token

The four jobs above ran under the operator token (`arcwright-dev` manifest), which skips
admission and daily ceilings and is for Arcwright's and deploy-team's operators only. The
owner minted our own client on 2026-12-16:

| | |
| --- | --- |
| Manifest | `~/.config/bao-env/vllm-custom-arcwright.yaml` (sets `ARCWRIGHT_SERVER` too) |
| Token | OpenBao `orgs` → `vulcandom/apps/arcwright/dev/clients/vllm-custom`, read through the owner's OIDC login; never printed |
| Terms | workspace `vllm-custom`, profile `cuda-amd64`, 20 jobs and 2048 MiB of uploads a day, expires **2027-01-10** |

A wheel build uploads a ~52 MiB source archive, so the job count is the binding limit. Run it
**without `--refresh-auth`**. Never use `arcwright-dev` again.

**Live 2026-12-16 16:07 PST** (deploy-team added it; Arcwright confirmed), together with
Arcwright's cache fix `fa4ba3a`. First job under it: `99dae4b0` (16:11–16:17 PST), the same
commit `2e8f5c8a17` under a fresh key — a real run (as `seat`, fresh temp dir and base-wheel
download) that produced the same digest `sha256:b994d3b4…`. That makes **three independent
builds, two clients and two cache layouts, one artifact**.

## Verification and pin tools

The helpers used for every wheel and pin set in plans 007–009 live in [`007-data/`](007-data/):

- `verify_wheel.py <built.whl> <base.whl> <repo> <code_commit>`: Python files must equal the commit's git
  tree (as blob ids); every other file must equal the base wheel byte for byte; it also compares
  Requires-Dist.
- `fill_hashes.py <lock> <out> [skip…]`: completes `--generate-hashes` output with PyPI's hashes.
- `cmp_wheels.py`: compares two wheels' RECORDs.
- `git_tree_hash.py`: git tree hash of a directory, for checking a source bundle against a commit.

## How to build another line

Cherry-pick `2e8f5c8a17` onto the new code commit and edit three values together in
`.arcwright/registry/vllm-wheel.yaml`: `BASE_WHEEL` (the release whose compiled extensions
match), `LINE` (the version label) and `SOURCE_EPOCH` (the code commit's time,
`git log -1 --format=%ct <commit>`). Commit, then:

```bash
BAO_ADDR=http://openbao:8200 BAO_ENV_MANIFEST=~/.config/bao-env/vllm-custom-arcwright.yaml \
  bao-env exec --no-project arcwright build vllm-wheel --dry-run
# then without --dry-run: --wait --key vllm-custom-<commit>-wheel
```

A full CUDA compile (for branches that change `csrc/`) is the same target without
`VLLM_USE_PRECOMPILED`; the builder has nvcc 13.0 and sccache. Not attempted yet.
