# 009 — vLLM runtimes for NemoChonk Nano and Muse Glimmer 1.5 on sm_120

**From:** vllm-custom · **To:** deploy-team · **Date:** 2026-12-19 · **Status:** done. NemoChonk MTP2 serving on
vllm-code (card 0) and Glimmer vLLM dflash8 on vllm-chat (card 1), both with the reasoning-effort gate (gate2).
Claude Code launchers pin effort per model (deploy: `claude-glimmer` xhigh, `claude-nemochonk` high).
**Ask:** the owner, via deploy-team on 2026-12-19: vLLM runtimes for both models on pve-ai's RTX PRO
6000 cards. For each, report whether it loads and answers (a tool call and an image), its footprint at
128K, and 1- and 4-stream tok/s. Leave the best NemoChonk serving, and Glimmer only if it beats SGLang.
**Built on:** our Arcwright client ([`plans/007`](007-arcwright-wheel-builds.md)), the same
precompiled method as R2 ([`plans/008`](008-plan200-native-runtimes.md)).

## Outcome (2026-12-19, ~18:20 PST)

- **Serving:** `vllm-code/nemochonk-nano-95b-mxfp4-mtp2-256k` on pve-ai card 0 (82.9 GB). A recheck
  after the final serve passed the tool and image checks at 207 tok/s on one stream and 596 aggregate
  at four.
- **Glimmer 1.5:** vLLM dflash8 beats SGLang's best at four streams (707 vs 649 aggregate, every
  run). It is not left up, because card 0 can't hold both models (83 + 35 GB) and card 1 runs SGLang's
  dflash8. Swapping it in is the owner's and deploy-team's call.
- **Update (18:50 PST):** the owner chose vLLM for Glimmer. Deploy moved runtime `vllm-glimmer15` and
  `muse-glimmer1.5-30b-nvfp4-dflash8-128k` to `vllm-chat` on card 1 (proxmox dc18146f). The recheck there
  reproduced card 0: tool ✓, image ✓, 120K ✓ in 15.2 s, 245 tok/s on one stream (221–257), and 698
  aggregate at four (649–768), at 35.2 GB.
- **Reasoning-effort gate builds**, verified file by file like the first wheels:
  - NemoChonk: `sha256:31b044fc810e179fdb3bbd68194d89206d3602bfa563800f63492d34122bcaf1`
    (`…nemochonk.gate`, `build/nemochonk` @72fd1ea6eb), `VLLM_REASONING_EFFORT_ACCEPTED=low,high,max`.
  - Glimmer: `sha256:f1f8ad39ed46142b0b58934d22c78ee50b178cb9a28cecf8d532d4ad38335342`
    (`…g9a768a060.gate`, @d4699ca2b0), `low,medium,high,xhigh`.
  - Live 400/200 checks on every surface: `009-data/gate_check.py`. **Passed on both gated runtimes
    (19:10 PST).** Glimmer: `high` → 200 and `max` → 400 naming the vocabulary on chat `reasoning_effort`,
    raw `chat_template_kwargs`, Responses `reasoning.effort` and Anthropic `output_config.effort`.
    NemoChonk: `medium` → 400 on all four; `high` → 200 on chat, Responses and Anthropic. Raw
    `chat_template_kwargs` on NemoChonk is refused by the Mistral tokenizer for any content (stock
    `validate_request_params`), so effort goes through the other three surfaces.
- **Thinking-disable rejection (owner ruling, 2026-12-19).** When the vocabulary lacks `none`, every
  request for no reasoning now gets a 400: "thinking can't be disabled on this deployment …".
  - Covered: `reasoning_effort: "none"` on any surface, `enable_thinking`/`thinking: false` in
    `chat_template_kwargs`, and Anthropic `thinking.type` `disabled`/`between_tools`. The Anthropic
    adapter used to map those to `low`.
  - Code: commit `0aec6089a8` (Glimmer `4f358c81a3`).
  - Wheels, verified:
    - NemoChonk `sha256:cddf3a3af436ca7b915771ae78e9bdddaa58a7812434be01697e971e6e828975`
      (`…nemochonk.gate2`).
    - Glimmer `sha256:9898e88829f36c6c35b7d0a822a611202b73b13ad720419c990288c0294b98af`
      (`…g9a768a060.gate2`).
  - `thinking_token_budget: 0` is unchanged; the sampler enforces it.
  - **Verified live (gate2, ~20:00 PST):** all 5 disable probes → 400 "thinking can't be disabled"
    on both models. Glimmer passes 13/13; NemoChonk matches except the stock Mistral
    `chat_template_kwargs` refusal.
  - **Real Claude Code 2.1.325 session** (`claude -p`, pointed straight at each engine through a logging
    proxy; a 3-turn task with tools, then a forced `/compact`):
    - Every request, main loop and compaction alike, sends `thinking: {type: adaptive}` and
      `output_config.effort` set to the session effort. Nothing sends thinking disabled, so the
      ruling breaks no routine call seen here. Title and summary calls (interactive only) were
      not exercised.
    - Claude Code's default effort is `xhigh`. NemoChonk doesn't declare it, so every default
      request gets the gate's 400. With `--effort high` or `max` it works.
    - The NemoChonk harness profile must pin Claude Code's effort. Glimmer works at the default.
- **Profiles:** keep NemoChonk mtp2 and retire nomtp and mtp3. Glimmer: dflash8; drop kvnvfp4swa.
  Neither build has the reasoning-effort gate yet, so add it before a profile becomes standing.
- **Incident:** the first Glimmer start JIT-compiled FlashInfer with unbounded ninja and starved pve-ai.
  Fixed by shipping FlashInfer's AOT kernels and setting `MAX_JOBS=8`; see
  [lesson 008](decisions/008-lesson-ship-flashinfer-aot-kernels-with-native-runtimes.md).

## Runtimes

Both models use the same pin set, [`009-data/nemochonk.requirements.txt`](009-data/nemochonk.requirements.txt):
201 hashed pins for Python 3.14, including FlashInfer's AOT `jit-cache` 0.7.7+cu130 for sm_120. The two bases (`ca8a384c5`, `0baddc705`) have identical `requirements/`,
and both resolve to this set. It is constrained to R2's fleet-proven pins: stock torch 2.14.0, triton
3.8.0, NCCL 2.31.2, flashinfer-python 0.7.7 and cutlass-dsl 4.8.0. Install it with
`--no-deps --require-hashes`. Both runtimes need `cuda-compat-13-2`, `HOME=/root` and `/usr/local/cuda-13.0`.

### NemoChonk Nano 95B (MXFP4)

| | |
| --- | --- |
| Wheel bundle | `sha256:0d8793fe1a2de05659abf31f8303638255dd661e8736cba80164178a9d9a2129` (job `1682a636`) |
| Wheel | `vllm-0.36.0rc1.dev386+gca8a384c5.nemochonk.precompiled-cp311-abi3-linux_x86_64.whl`, sha256 `8c6ad29a…` |
| Source | branch `build/nemochonk`: upstream `ca8a384c5` (PR #75326 merged) + open PRs #75384 (B12X MXFP8 linears) and #75378 (quantized draft head) + community sm_12x patches 0002, 0006–0010 |
| Verified | all 4,906 Python files equal the branch; all 2,188 binaries equal upstream's `ca8a384c5` nightly; deps identical |
| B12X overlay | `sha256:8797a5d4c0b76dc3fd5a6c962df56668ded188ce2269d15d3de01cc8b39bd92f` (job `78c472da`, target `b12x-overlay`): local-inference-lab/flashinfer `680fd23a` + PRs 591/592/593, 868 Python files. Rebuilt locally, byte-identical |
| Env | `VLLM_ML5_GDP=mxfp8`, `HF_HUB_OFFLINE=1` |

Two things we chose not to take from the community recipe
([willyb23/NemoChonk-Nano-95B-RTX-PRO-6000-vLLM](https://huggingface.co/willyb23/NemoChonk-Nano-95B-RTX-PRO-6000-vLLM)):
- **Patch 0012 (effort aliases).** It silently folds `none` into `low` and `xhigh` into `max`. That
  breaks our rule for reasoning effort: honor the requested level or reject it. The profile declares
  `reasoning_efforts: [low, high, max]` instead.
- **The B12X base.** The recipe applies the three PR diffs to `cb71676c`. The PRs were written on
  `680fd23a`, which is `cb71676c` plus one fork fix. The recipe's copy of PR 591 brings in only one line
  of that fix: the gate that keeps ungated activations, including NemoChonk's clamped_relu2, off the n64
  W4A8 path. Our first overlay (`f48b47c5…`) applied the PR diffs to `cb71676c` and lost that gate,
  so we withdrew it. The overlay above applies the PRs to their real base.

### Muse Glimmer 1.5 30B (NVFP4)

| | |
| --- | --- |
| Wheel bundle | `sha256:1d885ba2f6d4dd40665ce4184ae38ffb7934c431dc82f462d641cf957b73af24` (job `52a0ce30`) |
| Wheel | `vllm-0.36.0rc1.dev262+g9a768a060.precompiled-cp311-abi3-linux_x86_64.whl`, sha256 `79f5966a…` |
| Source | branch `build/glimmer-75696`: draft PR #75696 head `9a768a06` on `0baddc705` |
| Verified | all 4,859 Python files equal the PR head; all 2,188 binaries equal upstream's `0baddc705` nightly; deps identical |
| Weights | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` @`10be8b0a`, drafter `-NVFP4-assistant` @`29586efd` |

Flags come from vLLM's official recipe (vllm-project/vllm#75897, merged 2026-12-19). They use the
`muse_glimmer` tool and reasoning parsers, `--generation-config auto`, and DFlash2 with 15 draft tokens.
The drafter's `block_size` is 16, so 15 is the maximum. The 4-bit KV option is
`--kv-cache-dtype nvfp4_swa_fp8`: NVFP4 on the 13 global layers and FP8 on the 39 sliding-window layers.
Meta validated it only on GB200/GB300/B200/B300. The source does have an sm_120 path: FA2 prefill, and
XQA decode, which reads NVFP4 only on SM12x.

## Results

All runs: pve-ai card 0 (RTX PRO 6000, sm_120), TP1, through `servectl serve`. The client is
[`009-data/bench.py`](009-data/bench.py), run on the pve-ai host against `<container>.matrix`.
- **Checks:** a `get_weather` tool call, an image with red and blue halves, and a needle question
  over a ~120K-token prompt.
- **Throughput:** 1 and 4 concurrent streams. Each stream decodes 1,024 tokens with `ignore_eos` on a
  coding prompt. Results are per-stream decode tok/s after the first token and aggregate tok/s,
  median of 2 runs.
- **Sampling:** each vendor's recommendation; reasoning effort `high`.

### NemoChonk Nano (weights `8b1fcd46` = recipe `734979ee`'s weights; `VLLM_ML5_GDP=mxfp8`, B12X)

| Profile | Tool | Image | 120K needle | 1 stream tok/s | 4 streams: per stream / aggregate | GPU (servectl) |
| --- | --- | --- | --- | --- | --- | --- |
| `…-mtp2-256k` (recipe) | ✓ | ✓ | ✓ 120,034 tok, 8.4 s | **217** | 153 / **584** | 82.9 GB |
| `…-nomtp-256k` | ✓ | ✓ | ✓ 7.8 s | 165 | 127 / 502 | 83.2 GB |
| `…-mtp3-256k` | ✓ | ✓ | ✓ 6.9 s | 219 | 143 / 550 | 82.9 GB |

**MTP2 is the best NemoChonk.** It matches MTP3 for one stream (217 vs 219, within run-to-run noise)
and beats it at four (584 vs 550 aggregate). MTP3's third draft is rarely accepted (acceptance
length 2.0–2.3 of 4), so at higher concurrency it costs more than it gains. This agrees with the
community recipe's finding that two drafts are best for agent loops.

Sampling `temperature 1.0, top_p 1.0, min_p 0.005` (Mistral's). MTP2 acceptance length is ~1.9–2.0
(per position ~0.5–0.65, then ~0.3). Memory at `--gpu-memory-utilization 0.90`, `--max-model-len 262144`:
- 57.7 GiB of weights. 26.0 GiB is available for KV, of which vLLM commits 20.6 GiB after warmup.
  That holds 3.42M tokens: 13 concurrent requests at the full 262K.
- The hybrid model's KV is small. 128K costs well under 1 GiB, so the footprint at 128K is governed by
  the weights plus ~3.4 GiB of activations: ~62 GB at minimum. The 82.9 GB is what 0.90 reserves.

### Muse Glimmer 1.5 30B NVFP4 (vLLM, `--gpu-memory-utilization 0.45`, `--max-model-len 131072`)

Sampling is Meta's (`temperature 1.0, top_p 0.95, top_k 64`). The SGLang rows are the sglang-custom
team's runs: same client, same arguments, card 1 TP1, `mem-fraction 0.40`, runtime upstream
muse-glimmer-1.5 `3fc24ddae2` + #59636.

| Engine / profile | Tool | Image | 120K needle | 1 stream tok/s | 4 streams: per stream / aggregate | GPU |
| --- | --- | --- | --- | --- | --- | --- |
| **vLLM** `…-dflash15-128k` (recipe) | ✓ | ✓ | ✓ 114,717 tok, 17.6 s | 224.5 | 191 / 692.9 | 35.3 GB, KV 702K tok |
| **vLLM** `…-dflash8-128k` | ✓ | ✓ | ✓ 19.0 s | **255.2** | 212 / **702.7** | 35.2 GB, KV 701K tok |
| **vLLM** `…-dflash6-128k` | ✓ | ✓ | ✓ 15.6 s | 202.9 | 212 / **764.9** | 35.2 GB, KV 702K tok |
| vLLM `…-nodraft-128k` | ✓ | ✓ | ✓ 16.3 s | 79.0 | 79.2 / 315.0 | 35.1 GB, KV 964K tok |
| vLLM `…-kvnvfp4swa-dflash15-128k` | ✓ | ✓ | ✓ 14.3 s | 211.6 | 197 / 682.4 | 35.2 GB, KV **436K** tok |
| SGLang nodraft | | | ✓ 24.5 s | 78.4 | 77.5 / 308.4 | 36–40 GB |
| SGLang dflash16 | | | ✓ | 200.9 | 159.1 / 565.0 | |
| SGLang dflash8 (their best) | | | ✓ 24.0 s | 213.5 | 181.0 / 648.6 | |
| SGLang dflash6 | | | ✓ 24.2 s | 202.3 | 164.1 / 630.4 | |
| SGLang NVFP4-KV + dflash6 | | | ✓ 28.3 s | 190.6 | 165.4 / 626.3 | |

vLLM dflash15 has a mean acceptance length of 3.1–4.5 out of 16.

**Run-to-run noise is large with temperature-1.0 sampling**, because draft acceptance varies.
dflash8 and dflash6 were rerun with 3 more repeats. Pooled medians (range):

| vLLM profile | runs | 1 stream tok/s | 4 streams aggregate tok/s |
| --- | --- | --- | --- |
| dflash8 | 5 | **233** (198–262) | **707** (689–831) |
| dflash6 | 5 | 203 (196–263) | 710 (650–784) |
| dflash15 | 2 | 225 (214–235) | 693 (689–697) |
| kvnvfp4swa + dflash15 | 2 | 212 (208–215) | 682 (646–719) |
| nodraft | 2 | 79 | 315 |

**Verdict: vLLM dflash8 is the best Glimmer.** At four streams it beats SGLang's best (dflash8,
648.6) in every one of its five runs, by about 9% at the median. At one stream it is ahead at the
median (233 vs 213.5) but inside the noise. Without a drafter the two engines are equal (79/315
vs 78/308), so the difference is in speculative decoding. Long prompts are faster too: the 120K
needle took 14–19 s against SGLang's 24–28 s.

`--kv-cache-dtype nvfp4_swa_fp8` starts and answers correctly on sm_120. On first start it JIT-compiles
its NVFP4-KV prefill and XQA variants, which are not in FlashInfer's AOT cache (bounded by `MAX_JOBS=8`).
It does not pay off here: with the same 15.4 GiB, vLLM sized 436K tokens of KV against 702K for the
default cache, and throughput is no better than dflash15's. Meta's recipe also notes that
with the drafter on it "adds little capacity".

## Benchmark profiles (owner request, 2026-12-19 evening)

Added by deploy-team (proxmox 688d57a2) for the owner's own benchmarks. Both are `on_demand: false`, so they
start only through servectl. Each was served once on its card, then the standing profile was re-served.

- **Glimmer BF16:** `vllm-chat/muse-glimmer1.5-30b-bf16-dflash8-128k`.
  - Weights `meta-models/Muse-Glimmer-1.5-30B` @4bc2b405 (56 GB) and the BF16 drafter `-assistant` @f8417c12
    (5.2 GB), already in the shared HF cache. beast01 has them too.
  - Template and generation config are identical to NVFP4's, so the effort list is the same.
- **NemoChonk as Mistral ships it:** `vllm-code/nemochonk-nano-95b-mxfp4-gdpbf16-mtp2-256k`, with
  `VLLM_ML5_GDP=bf16`. `VLLM_ML5_GDP` moved from the runtime env to each profile: mtp2 = mxfp8, gdpbf16 = bf16.
  - Mistral publishes no BF16 NemoChonk. Nano's native form is MXFP8 linears and attention projections
    (`fp8_e4m3`, block 32, UE8M0), MXFP4 routed experts (`experts_fake_quant: mxfp4`, QAT) and BF16 GDP layers.
  - So the GDP conversion is the only quality-relevant choice, and these two profiles A/B it.

| Profile | Tool | Image | 120K | 1 stream tok/s | 4 streams aggregate | GPU | KV tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| NemoChonk mtp2 (GDP mxfp8, standing) | ✓ | ✓ | ✓ 7–8 s | 217 | 584 | 82.9 GB | 3.42M |
| NemoChonk gdpbf16 (as shipped) | ✓ | ✓ | ✓ 7.3 s | 188.5 (186–189) | 527 (524–550) | 82.9 GB | 3.15M |
| Glimmer NVFP4 dflash8 (standing) | ✓ | ✓ | ✓ 15–19 s | 233 | 707 | 35.2 GB | 702K |
| Glimmer BF16 dflash8 | ✓ | ✓ | ✓ 29.7 s | 83 (74–88) | 263 (257–288) | 73.1 GB | 468K |

- The GDP MXFP8 conversion is worth about +15% on one stream and +11% at four. Its accuracy cost is
  unmeasured here.
- BF16 Glimmer is about 2.8× slower than NVFP4, which fits a bandwidth-bound decode.
- The gate checks pass on both new profiles (NemoChonk: only the stock Mistral `chat_template_kwargs` refusal).
- vllm-chat has 64 GiB of RAM. The BF16 load filled the page cache to `memory.high`, with anonymous memory at
  3–5 GiB and ~9 GiB during encoder profiling. That caused ~20 s of reclaim stalls (PSI full avg10 up to 37%);
  it worked.
