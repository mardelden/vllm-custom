# Lesson 008: Ship FlashInfer's AOT kernels with every native runtime

**Date:** 2026-12-19
**Area:** native runtimes (plan 200, plan 009) / pin sets / serving safety

## What happened

The Muse Glimmer 1.5 runtime ([`plans/009`](../009-nemochonk-glimmer-runtimes.md)) installed
`flashinfer-python==0.7.7` without `flashinfer-jit-cache`. Its first serve on pve-ai had to compile
FlashInfer's sm_120 GEMMs at first use (`fp4_gemm_cutlass_sm120` and others). FlashInfer's
`run_ninja` passes no `-j` unless `MAX_JOBS` is set, so ninja started 16 `cicc` processes at about
5.5 GB each. The container sat at its 96 GiB limit in reclaim, the host dropped to 8 GB available,
and servectl's queue stalled for both teams until deploy-team killed the compilers.

Then a scripted loop of ours moved on to the next variant and started the same compile again. The
fix (`MAX_JOBS`) had landed in proxmox, but servectl's checkout hadn't pulled it yet.

## Why it was ours

R2's pin set was frozen from the image, so it carried `flashinfer-jit-cache` 0.7.6.post1+cu130 and
the per-arch kernel wheels. The image never JIT-compiled. The 009 set was resolved instead, with
the `flashinfer*` constraints filtered out, and only `flashinfer-python` came back. An import sweep
can't catch this: everything imports, and the compile only starts when a kernel is first called on
the GPU. NemoChonk didn't hit it, because its hot path is B12X's CuTe-DSL, which needs no nvcc.

## Rules

1. A runtime with FlashInfer pins `flashinfer-jit-cache==<ver>+cu<xx>` and the provider wheel for
   its arch (`flashinfer-jit-cache-sm120f` on pve-ai), from https://flashinfer.ai/whl/cu130.
   Install with `--no-deps`: the shim requires all six arch wheels, but only the local one is used.
2. Every runtime env still sets `MAX_JOBS` (8 on pve-ai: ~44 GB worst case) as a backstop. Some
   shapes are not in the cache, e.g. Glimmer's head_dim 208.
3. Run new-model serves one at a time and watch each. No unattended loop over variants: a failed or
   cancelled serve must stop the sequence instead of starting the next one.
4. A resolved pin set gets diffed against a known-good image's set for kernel and cache packages
   (`*jit-cache*`, `*cubin*`), not only for import names.
