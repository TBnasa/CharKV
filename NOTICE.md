# NOTICE

## What this repository is

**CharKV** is a fork of **BasinKV** by [Zellige AI](https://zellige.ai). BasinKV is itself
an open-source implementation and extension of the **OasisKV** lookahead-prefetch
architecture by Can Xiao, Sukmin Cho and colleagues
([arXiv:2608.08097](https://arxiv.org/abs/2608.08097)).

```
OasisKV (research, arXiv:2608.08097)
   |
   v
BasinKV (Zellige AI, Apache-2.0)  <- upstream
   |
   v
CharKV (this repository)
```

CharKV does not rewrite the upstream engine. It adds measurement, characterization, a
narrow patch, and a configuration recipe. Attribution follows.

## Inherited from BasinKV / OasisKV

Capabilities carried over untouched:

- KV cache offloading to host RAM and NVMe, with a fixed resident working set on the GPU
- Sphere-index approximate block search and block prefetch
- `wht_int4` KV compression and the `int8` alternative
- Ternary (PTQ1_0) weight support. **This is what fits a 27B model on an 8 GB card.**
- The long-context path (128K to 224K) and recurrent rollback contexts
- MTP and ngram speculative decoding
- GDN (gated delta net) chunked prefill code

## Added by CharKV

1. **`GGML_CUDA_GDN_MMA` default on.** Upstream ships this path disabled with the comment
   "opt-in until end-to-end measurements". It was measured and enabled by default. Set
   `GGML_CUDA_GDN_MMA=0` to turn it off. Patch: `patches/0001-gdn-mma-default-on.patch`
2. **Preset recipe.** `--ub 128` plus `--oasiskv-cap 4` plus a resident cache scaled by
   context. Those three settings are what open the 196K and 224K presets; upstream's fixed
   `--oasiskv-resident 2048` fails with "failed to allocate buffer for kv cache" at 196K
   on an 8 GB card.
3. **`ngram-simple` as the spec draft default.** Chosen by measurement over `ngram-mod`.
4. **Long-context prefill finding.** Above ~100K tokens of real prefill, `--ub 128`
   exhausts VRAM in the OasisKV prefill scratch buffer. `--ub 64` is required for long
   documents, at roughly 43% lower prefill throughput.
5. **Measurement tools and characterization.** Prefill scaling, a 100-question quality
   test, draft-quality comparison, VRAM and stability sweeps. See `benchmarks/charKV/`.

CharKV's contribution is **not algorithmic**: a one-line default change, a configuration
recipe, a prefill limit nobody had measured, and the numbers. Compression, ternary weights
and the long-context architecture belong to BasinKV and must be credited as such.

## License

This repository is licensed under Apache-2.0 (see `LICENSE`). Embedded llama.cpp
components are MIT licensed and keep their original headers. Each layer of the fork chain
governs its own portions.