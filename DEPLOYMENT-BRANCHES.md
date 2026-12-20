# Branch catalogue for the deployment team

**Maintained by:** the vLLM-code / fork team, in `mardelden/vllm-custom`.
**Last verified:** 2026-08-31 against `upstream/main@5707355209`.

This is the answer to "which of your branches do we deploy, and where?"

**All documentation and every overlay artifact lives on `main`** — this
catalogue, `plans/`, `plans/decisions/`, `overlays/**` (patches, manifests,
configs, installers, tests) and `checkpoints/`. `main` is the only branch that
is never rebased or deleted, so it is the one stable place to point anyone at.

**Topic branches carry code only.** That keeps them minimal, keeps their file
sets disjoint so any subset composes, and means you never have to know which
branch a document is on.

Consequence worth knowing: an overlay `.patch` on `main` is a *snapshot* of its
branch. If the branch code changes, regenerate the artifact. When they disagree,
the branch is authoritative for code and the manifest is authoritative for the
release contract.

If anything here disagrees with a manifest under `overlays/`, **the manifest
wins** — it is the immutable release contract. This file is the index.

---

## 1. What goes everywhere vs. what is model-specific

| Branch | Applies to | Why |
| --- | --- | --- |
| `codex/dsv4-log-outputs-reasoning` | **every vLLM deployment** | Fixes an upstream bug that silently drops model output for any reasoning model. Not tied to a model or GPU. |
| `codex/fastsafetensors-parallel-mtp-share` | **opt-in, any model using `--load-format fastsafetensors`** | Two parts are generic loader fixes; one part is Qwen-specific and stays gated. |
| `codex/glm53-sm120-nope-sparse-mla` | **GLM-5.3-Flash on sm120 only** | Enables a model that otherwise cannot start. Inert for every other model. |
| `codex/qwen3-vl-skip-zero-video` | **any Qwen3.5-family deployment that does not serve video** | Skips video geometry when no video is requested. Fires on `vllm-code` today (`--limit-mm-per-prompt '{"image":4}'`). Unmeasured. |
| `codex/reasoning-effort-gate` | **every vLLM deployment** | Rejects `reasoning_effort` values the deployed artifact's chat template would silently fold, upgrade, or ignore. Vocabulary declared per profile (`reasoning_efforts` convention); unset = stock passthrough. |

Everything defaults to **off**. A deployment that sets no environment variables
behaves exactly as it does today.

---

## 2. Branch detail

### `codex/dsv4-log-outputs-reasoning` — deploy fleet-wide

- **Tip:** `94ada68216` · **base:** `fb68025138` · **2 files, +26/−4**
- **Files:** `vllm/entrypoints/openai/chat_completion/serving.py`,
  `vllm/entrypoints/serve/middleware/log_response.py`
- **What it fixes:** both request-logging paths drop output for reasoning
  models, in mirrored ways. Non-streaming `log_outputs` builds its text from
  `content` and `tool_calls` only, so a reasoning-only or truncated response
  logs **nothing**, and thinking is never captured even when content exists.
  The response-logging middleware behind `VLLM_DEBUG_LOG_API_SERVER_RESPONSE`
  has the same defect in the opposite mode (streaming).
- **Activation:** none. It corrects behaviour the existing
  `--enable-log-requests --enable-log-outputs` flags already request, which the
  `vllm` role already sets fleet-wide (`vllm_log_requests: true`).
- **Ships with a file sink.** `overlays/request-logging/logging-config.json` is
  a drop-in `VLLM_LOGGING_CONFIG_PATH` dictConfig that routes prompts,
  completions and thinking to a rotating file under `/var/log/vllm/requests/`
  (hourly, 168 kept) for bind-mounting. Config only, no extra code. It needs
  this branch's code fix to be useful, since without it a reasoning model logs
  no completion at all.
- **Which hosts are affected today:** the trigger is a configured
  **`--reasoning-parser`**, not a reasoning-capable model. Without one, thinking
  stays inside `content` and the unpatched code logs it fine. On this fleet only
  DSv4 sets a parser (`deepseek_v4`), so it is the only deployment losing
  thinking today — verified on `vllm-chat`, which has no parser and logs
  thinking inline. Everywhere else the fix is a correct no-op worth carrying as
  insurance: adding a parser later would otherwise start dropping thinking
  silently.
- **Evidence:** 12 GPU-free unit cases, plus a live A/B on `vllm-build` with
  Qwen3-0.6B — `Generated response` 1 → 2, reasoning lines 0 → 2, same server,
  same probes, only the patch changed.
- **Caveat:** the middleware lives at a different path per tree —
  `serve/middleware/log_response.py` upstream,
  `serve/utils/server_utils.py` in the jasl DSv4 fork. `overlays/dsv4-logging/`
  carries the fork-shaped patch; the branch carries the upstream-shaped one.
- **Removal condition:** drop once fixed upstream. Previously reported without
  diagnosis as vllm-project/vllm#24578, #25918, #19462.

### `codex/fastsafetensors-parallel-mtp-share` — opt-in, mixed scope

- **Tip:** `98c993ee8e` · **base:** `ba07e4a48f` · **21 files, +702/−146**
- **Six stacked commits.** The branch is the deployable unit; individual
  commits are **not** independently applicable (three of them extend the same
  `fastsafetensors_weights_iterator` signature).
- **Generic — safe fleet-wide for any fastsafetensors model:**
  - **Request geometry** (`VLLM_FSST_COPY_BLOCK_MB=16`). FastSafetensors
    defaults `max_copy_block_size` to 16 GiB, larger than any real shard, so it
    emits one read request per shard served by **one thread** while the other
    15 in its pool idle. Affects any model with shards under 16 GiB, i.e. all
    of them. Measured −14.2 s on DSv4.
  - **Adaptive O_DIRECT** (`VLLM_FSST_O_DIRECT=auto`). Stock reads
    `O_RDONLY`; on a checkpoint larger than host RAM the page cache thrashes.
    Measured −6.7 s. **Requires the pinned `mardelden/fastsafetensors@b43888d`
    dependency.** `auto` degrades to buffered reads on a warm cache, so it is
    safe for models that fit in RAM.
- **Model-specific — keep gated:**
  - **DSpark/Qwen draft byte-range filter**
    (`VLLM_DSPARK_DRAFT_RANGE_FILTER=1`). The draft re-read the whole
    checkpoint to extract 99 params. Measured −44.6 s on DSv4, verified by
    SHA-256 equality of all 99 destination parameters on both TP ranks.
    Gated on the model class; inert elsewhere.
- **Contracts:** `overlays/generic-startup/manifest-r{1,2,3}.json` — r2 is the
  healthy rollback, r3 is failed/quarantined evidence. Do not retag either.
  `overlays/dsv4-startup/` and `plans/004-...` cover the DSv4 line.
- **`codex/deepseek-v4-startup-handover` is now redundant.** Its only
  difference was a documentation commit, which moved to `main`, so the two
  branches are byte-identical. Use `codex/fastsafetensors-parallel-mtp-share`;
  the other is kept only until nothing references it.
- **Its `tests/` changes no longer apply to current upstream.** Upstream edited
  `tests/v1/worker/test_gpu_worker.py` in #53591 after this branch's base. The
  `vllm/` code applies clean — extract with `-- vllm/ csrc/` and port the test
  changes by hand if you need them. The two smaller overlays are unaffected.

### `codex/glm53-sm120-nope-sparse-mla` — GLM-5.3-Flash on sm120 only

- **Tip:** `25e93a5988` · **base:** `fb68025138` · **2 files, +34/−2**
- **Files:** `vllm/v1/attention/backends/mla/flashinfer_mla_sparse.py`,
  `.../flashinfer_mla_sparse_sm120.py`
- **What it enables:** GLM-5.3-Flash is NoPE (`qk_rope_head_dim == 0`). The only
  sparse-MLA backend admitting compute capability 12 required the packed
  `fp8_ds_mla` layout, which assumes DeepSeek's `pe_dim == 64`, so the model
  aborted in `concat_and_cache_mla`. The fix maps NoPE onto the packed layout by
  zero-filling the RoPE section — zero rope dims contribute nothing to q·k, so
  the maths is unchanged.
- **Evidence:** standalone kernel probe matches a bf16 reference within fp8
  quantization noise (rel err ~2.7%, cosine 0.9996); the full model returns the
  fixed `391` check and exact needle retrieval at 113,986 tokens.
- **Deployed config:** `vllm-code:/opt/glm53-exp/serve-glm53-128k.sh` —
  128k context, KV pinned via `--kv-cache-memory-bytes`, with
  `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0`.
- **Upstream watch:** vllm-project/vllm#53906 ("add GLM-5.3-Flash support") is
  open and much larger (93 files, +14k, needs FlashInfer 0.6.18). Check it
  before porting this forward.

---

### `codex/qwen3-vl-skip-zero-video` — carried, not deployed

- **Tip:** `13dd9c9858` · **base:** current `upstream/main` · **1 file, +10/−6**
- **File:** `vllm/model_executor/models/qwen3_vl.py`
- **What it does:** `get_dummy_mm_data` resolves override warnings, calls
  `get_video_processor()` and reads merged mm kwargs *before* it checks
  `num_videos`, so a text- or image-only request does that work and throws it
  away. This returns early with an empty video list once the images are built.
- **Do not deploy it as a performance change.** It is **unmeasured**, and the
  processor lookup it skips is memoised by `cached_processor_from_config`, so on
  a warm cache it saves only arithmetic. The meaningful case is a deployment
  that never serves video, where it avoids building the HF processor at all.
- **Scope is the shared builder, not the model name.** `Qwen3VLDummyInputsBuilder`
  lives in `qwen3_vl.py` but is reused by eight model modules, including
  `qwen3_5.py` — which serves both `Qwen3_5ForConditionalGeneration` and
  `Qwen3_5MoeForConditionalGeneration`. So it applies far beyond models with
  "VL" in the name:

  | container | architecture | module | uses builder |
  | --- | --- | --- | --- |
  | `vllm-code` (Qwen3.8) | `Qwen3_5ForConditionalGeneration` | `qwen3_5` | **yes** |
  | `vllm-chat` (Qwen3.6) | `Qwen3_5MoeForConditionalGeneration` | `qwen3_5` | **yes** |
  | `vllm-ocr` (olmOCR) | `Qwen2_5_VLForConditionalGeneration` | `qwen2_5_vl` | no |
  | `vllm-embed` | `Qwen3ForCausalLM` | `qwen3` | no |
  | `vllm-whisper` | `WhisperForConditionalGeneration` | `whisper` | no |

- **Whether it fires depends on the video count, i.e. on `--limit-mm-per-prompt`.**
  `vllm-code` sets `'{"image":4}'` with no video key, so `num_videos` is 0 and
  the early return **does** take effect there. `vllm-chat` sets no limit, so
  profiling uses the model maximum, video count is non-zero and the patch is
  inert but harmless.
- **Shares `qwen3_vl.py` with the startup branch** but touches a different
  function (`get_dummy_mm_data` vs the startup branch's new
  `get_warmup_processor_inputs`). Verified to compose in **both** orders.
- **History:** written as `768c007dc6` during the RTX/Qwen work and parked;
  rebased onto current upstream, where it still applies despite five intervening
  upstream changes to this file.

---

### `codex/reasoning-effort-gate` — deploy fleet-wide

- **Tip:** `7b224028c3` · **base:** current `upstream/main` (`d0e695a91b`) ·
  **3 files, +149/−0** (2 new; 3 lines in `online_renderer.py`)
- **Files:** `vllm/entrypoints/reasoning_effort.py` (new),
  `vllm/renderers/online_renderer.py` (3-line hook),
  `tests/entrypoints/openai/test_reasoning_effort_gate.py` (new)
- **What it fixes:** chat templates fold unsupported `reasoning_effort` values
  silently instead of raising. Measured on the fleet's own checkpoints:
  GLM-5.3 upgrades `none`/`minimal`/`medium`/`xhigh` to **Max** (thinking
  cannot be disabled at all); Qwen3.6's template ignores the value wholesale;
  Qwen3.8 (unsloth) folds `high` → xhigh while Flash-Next raises on it;
  DeepSeek V4 buckets seven API values into three prompts. A client gets a
  200 and believes the setting was honored.
- **Principle (shared fleet concept, same as the llama.cpp implementation):**
  honor an effort level verbatim or reject it naming the levels this
  deployment distinguishes — never remap, never clamp, never let the
  template's fallback decide. `none` is a normal vocabulary member: a model
  that cannot not-think omits it, so disable-thinking requests fail loudly.
- **Operator-declared, not family-detected.** The vocabulary is a property of
  the exact shipped artifact — the two Qwen3.8 checkpoints above prove copies
  of one family diverge — so there is no in-tree table. The deployment
  declares `VLLM_REASONING_EFFORT_ACCEPTED` (comma list, order preserved in
  error messages). This is the vLLM rendering of the fleet's per-profile
  `reasoning_efforts` key; the `vllm` role's existing per-profile `extra_env`
  carries it with zero role changes:

  ```yaml
  extra_env:
    VLLM_REASONING_EFFORT_ACCEPTED: "low,high,max"   # e.g. GLM-5.3
  ```

- **Single choke point.** Validation runs on the merged
  `chat_template_kwargs` in `preprocess_chat`, just before template
  rendering — one check covers `/v1/chat/completions`, the Responses API,
  the Anthropic endpoint, `/tokenize`, the raw `chat_template_kwargs`
  carrier, and the server's own `--default-chat-template-kwargs`. An
  operator default outside the vocabulary **fails at startup**, not per
  request. Rejections are 400 `BadRequestError` with
  `param=reasoning_effort`, naming the declared values.
- **Port for the renderer layout (2026-12-19).** Upstream has since moved effort handling
  into `BaseRenderer.resolve_chat_params` (and added `--reasoning-effort-map`, an operator
  rewrite), so `7b224028c3` conflicts on newer bases. The port is `8905abcce6` on
  `build/nemochonk` (cherry-picked as `dc7ae6c2db` on `build/glimmer-75696`):
  - It validates the client's level *before* any map, and again on the merged template
    kwargs.
  - It fails at startup in `ChatTemplateConfig` on a bad default.
  - The test moved to `tests/renderers/`.
  - Use the port for any base that has `ChatParams.reasoning_effort`.
  - Follow-up `0aec6089a8` (owner ruling): with no `none` declared, every request for no
    reasoning gets a 400. That covers effort `none`, `enable_thinking`/`thinking` false, and
    Anthropic `thinking.type` disabled/between_tools, which the adapter used to map to a
    probed `low`.
- **Default-safe:** env unset or empty = stock passthrough; the branch is a
  no-op until a deployment declares its vocabulary.
- **Deployment status (2026-09-01):** fleet declarations are live (proxmox
  `4b996cd`; env confirmed inert-safe on running builds by the deploy team's
  live battery). The gate itself is in no image yet. Per-tree applicability:
  - **r2 code line (`74cd835`): applies clean** — all three anchors
    (import, init block, `with_defaults` block) are byte-identical. A gate
    image is that tree + this one commit, cut as a new registered release.
  - **stock 0.21.0 (vllm-chat): no port.** The tree predates
    `online_renderer.py`/`preprocess_chat` entirely (and the
    `reasoning_effort` → `enable_thinking` derivation — even `none` is inert
    there, measured). vllm-chat gets the gate via version consolidation.
  - **jasl DSv4 tree (`dsv4.service`): pending** — box parked at check time.
    Deploy has pre-positioned
    `export VLLM_REASONING_EFFORT_ACCEPTED=none,low,high,max` in all eight
    `serve-dsv4*.sh` scripts (inert until the gate commit is ported into the
    jasl tree; hand edits, overwritten by the next deploy). Anchor check
    needs a **coordinated window**: vllm-code parks as a stopped container,
    and starting it auto-starts `vllm.service` into whatever holds the GPUs
    — ping deploy or the operator before booting it.
- **Verified vocabularies for today's fleet** (rendered per checkpoint, all
  eight API levels):

  | artifact | `reasoning_efforts` |
  | --- | --- |
  | `unsloth/Qwen3.8-27B-NVFP4` (vllm-code) | `[none, low, medium, xhigh]` |
  | `RedHatAI/Qwen3.6-35B-A3B-NVFP4` (vllm-chat) | `[none]` |
  | `Qwen/Qwen3.8-Flash-Next-FP8` | `[none, low, medium, xhigh]` |
  | `RedHatAI/GLM-5.3-Flash-NVFP4` | `[low, high, max]` |
  | `MJPansa/DeepSeek-V4-Flash-0731-NVFP4` | `[none, low, high, max]` |

- **Evidence:** 7/7 unit tests; live on `vllm-build` (Qwen3-0.6B, declared
  `none,low,high`): declared level 200, undeclared 400 with message + param,
  `chat_template_kwargs` carrier 400, `/tokenize` 400, Responses API 400,
  no-effort 200; bad `--default-chat-template-kwargs` aborts startup with
  `VLLMValidationError`.
- **Caveats:** the top-level `reasoning_effort` field is pydantic-constrained
  to the seven OpenAI/DeepSeek literals before the gate sees it (unknown
  strings 422 there; the `chat_template_kwargs` carrier is unconstrained and
  fully gated). GPT-OSS/harmony bypasses `preprocess_chat` but has its own
  strict effort validation upstream.
- **Sibling:** same concept shipped for llama.cpp by its team
  (`roles/llamacpp` reference implementation of the `reasoning_efforts`
  profile convention); SGLang has the analysis but no fix
  (`proxmox/plans/handovers/sglang-anthropic-effort-mapping.md`).

## 3. Composability

The branches have been verified to apply in sequence, in any order, onto one
stock upstream tree. Deploy any subset.

The file-level disjointness check is **conservative**: `qwen3-vl-skip-zero-video`
and the startup branch both touch `qwen3_vl.py`, yet compose cleanly because
they edit different functions. Treat a file-level hit as "go verify by
applying", not "these conflict".

Verify with `-- vllm/ csrc/`. A whole-branch diff also carries `tests/`, which
drifts against upstream faster than the code does and is not what a deployment
consumes.

Rule we hold ourselves to: **the branch is the atomic unit.** If a future
overlay depends on another, it must carry that other overlay's changes rather
than assume it was applied first. Commits inside a branch may stack; branches
may not.

To extract a patch, diff against the branch's **base**, not `upstream/main` —
our branches deliberately lag upstream, so diffing against the tip reverts
unrelated commits:

```bash
BASE=$(git merge-base upstream/main <branch>)
git diff $BASE..<branch> -- vllm/ > overlay.patch
```

---

## 4. Not ours

Owned by the fleet / shared vLLM role, not this repo:

- Image construction, registry tags and digests, service profiles, mounts,
  secrets, canary and rollback.
- The FlashInfer Python 3.11 shim and the FastAPI / Starlette /
  Prometheus-instrumentator pins.
- Release-specific cache namespaces. Native and container runtimes must not
  share Torch/AOT/startup-plan/FlashInfer roots — measured cross-runtime
  invalidation and expensive rebuilds.
- **Log destination and retention.** vLLM has no native file sink (unlike
  sglang's `--log-requests-target` and llama.cpp's `--log-prompts-dir`);
  everything goes to stdout → journald, and **nothing rotates**. Prompts and
  completions are plaintext. A `FileHandler` in
  `VLLM_LOGGING_CONFIG_PATH` plus a bind-mount would give parity and avoid
  journald's rate-limited drops under load.

## 5. Also worth knowing

- **`main` holds this file and `plans/`, and lags upstream** (6,134 commits
  behind `upstream/main` on 2026-12-16). Branch new work from `upstream/main` or
  from a release's pinned code commit, never from `main`.
- The serving trees are **not** this fork. DSv4 runs `jasl/vllm` PR#41834
  (`20260809`); GLM-5.3 runs a local build (`487ecf187`, on no remote). We
  author here and ship patches there, so upstreaming reduces our maintenance
  burden but does not propagate to the fleet on its own.
- Historical, do not deploy: `glm-504b-gb10-sm121`,
  `glm-504b-gb10-fast-loading` (GB10/DGX Spark), and the isolated loader
  experiments `bounded-pinned-weight-loader`, `pp-weight-filter-before-read`,
  `fastsafetensors-loader-controls`. Rationale in
  `plans/decisions/README.md` on `codex/fastsafetensors-parallel-mtp-share`.

## 6. How we build: Arcwright

Every vllm-custom artifact is built through Arcwright (owner, 2026-12-16; proxmox
plan 188), not on `vllm-build`, a serving box, or a local `docker build`.

- **`build/generic-startup-r2`** — r2 code commit `74cd835` + one config commit
  (`2e8f5c8a17`, `arcwright.yaml` and `.arcwright/registry/vllm-wheel.yaml`).
  Builds a precompiled wheel on the `cuda-amd64` builder:
  `sha256:b994d3b4ac9965f35c1ba62e31e66037ab9fae0d1907a4e378b47c5c33f4b8cc`,
  verified file by file against the r2 tree and the v0.27.1 base wheel, and
  reproduced by two independent builds. **Its dependencies are the code commit's,
  not the r2 image's** (FlashInfer 0.6.17 vs 0.6.16.post3), and it has not been
  run on a GPU yet. Details, lessons and how to build another line:
  [`plans/007-arcwright-wheel-builds.md`](plans/007-arcwright-wheel-builds.md).
- **`build/vllm-899943`** — upstream `899943466` + a config commit: runtime
  `vllm-899943` for proxmox plan 200 (R2),
  `sha256:e0b805c533782dee8dc0d03f524fce9f216e913479a69cee5294267718c3a279`,
  identical to upstream's nightly wheel for that commit apart from the version file.
- **`build/generic-startup-r2` → target `vllm-overlay`** — the r1/r2 overlay trees as a
  file bundle for native runtimes (R3),
  `sha256:95fd98f2eaad0f04115563706c782708f1fd04d59ce2b082d9bedd8726ad9145`.
  Handover: [`plans/008-plan200-native-runtimes.md`](plans/008-plan200-native-runtimes.md).
- **`build/generic-startup-r3` → target `vllm-overlay`** — the r3 overlay trees (quarantined
  release, converted for plan 200),
  `sha256:16c695f782509ec04953a8b57bf6c38909bcdd95a2dcecec4cfe9006404cac2e`.
- **`build/vllm-lil-19f2c20`** — local-inference-lab/vllm@19f2c20ed + build config: runtime
  `vllm-lil` (plan 200, R5). vLLM wheel
  `sha256:ca64dbd555e2d139d040d60a3d23f309ca579108be3e316cc0084d758ab89240` (sm_120a source
  compile, stock torch 2.14.0) and FlashInfer
  `sha256:5f44e1eca7c5409083a24425945aaedbdea31694e1df91cb2575903f21f0950f`
  (local-inference-lab/flashinfer@b4c35e6). Details: `plans/008`.
- **`build/nemochonk`** — upstream `ca8a384c5` (NemoChonk PR #75326 merged) + open PRs #75384
  and #75378 + community sm_12x patches 0002, 0006–0010 (not 0012: it folds reasoning efforts)
  + build config. vLLM wheel
  `sha256:0d8793fe1a2de05659abf31f8303638255dd661e8736cba80164178a9d9a2129` (precompiled from
  the `ca8a384c5` nightly). Target `b12x-overlay`:
  `sha256:8797a5d4c0b76dc3fd5a6c962df56668ded188ce2269d15d3de01cc8b39bd92f`
  (local-inference-lab/flashinfer `680fd23a` + PRs 591/592/593). Runtime `vllm-nemochonk`;
  `nemochonk-nano-95b-mxfp4-mtp2-256k` serving on pve-ai card 0 since 2026-12-19. Details: `plans/009`.
- **`build/glimmer-75696`** — upstream `0baddc705` + draft PR #75696 (Muse Glimmer 1.5) + build
  config. vLLM wheel `sha256:1d885ba2f6d4dd40665ce4184ae38ffb7934c431dc82f462d641cf957b73af24`.
  Runtime `vllm-glimmer15`; tested only (best: DFlash 8). Details: `plans/009`.
