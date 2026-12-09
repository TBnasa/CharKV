# CharKV: a 27B model with 224K context on an 8 GB laptop GPU

CharKV is a fork of [BasinKV](https://github.com/zellige-ai/basinkv), which is itself an
open-source implementation of the OasisKV lookahead-prefetch architecture. This document
covers only what CharKV adds, what it measured, and where it breaks. BasinKV's own
documentation lives in the rest of this repository.

Every number below was measured on one machine. Nothing here is extrapolated.

```
llama.cpp  →  OasisKV  →  BasinKV (Zellige AI)  →  CharKV
```

## Measurement environment

| | |
|---|---|
| GPU | RTX 4060 Laptop, 8 GB, sm_89, ~272 GB/s, 35 W power limit (45 W max) |
| CPU / RAM | 6 cores, 15.7 GB |
| Model | Ternary Bonsai 2.5 27B, PTQ1_0 weights + MTP head (6.23 GB) |
| Architecture | 17 SSM (gated delta net) + 48 full-attention layers, D=256, 24 query / 4 KV heads |
| Backend | CharKV fork of llama.cpp, CUDA 13.5 |
| Protocol | cold start, port drained between runs, <57 C before each run, median of 3 where noted |

## The recipe: how 224K actually opens

Upstream ships a fixed `--oasiskv-resident 2048`. On this card that fails with
`failed to allocate buffer for kv cache` at 196K and above. Scaling the resident
cache with context fixes it:

| Context | `--oasiskv-resident` |
|---|---|
| 40K | 2048 |
| 64K | 1024 |
| 128K | 512 |
| 196K and up | 256 |

Add `--ub 128 --oasiskv-cap 4` and 224K opens with MTP enabled at 7.4 GB, surviving
repeated requests.

**Then comes the part a short prompt will never show you.** At 101,418 tokens of real
prefill, `--ub 128` dies:

```
E srv update_slots: decode() failed: OasisKV pool_ensure_prefill_scratch failed:
cudaMalloc(prefill_scratch): out of memory
```

The prefill scratch buffer is **not** the part that `--ub` controls, which is the
non-obvious bit. It is sized from `total_kv_len` alone (`ensure_prefill_scratch`,
`oasiskv_ggml_cuda.cu:9065`, size math at `:9116`):

```
cap    = round_up_256(total_kv_len)         total_kv_len = PAD(start_pos + n_tokens, 256)
target = max(cap, 4096, 2 * oasiskv_cap)    <- the 2x is the problem
bytes  = H_kv * target * D * 2              two buffers, K and V
```

At 101K tokens that asks for 397 MiB while the real need is 199 MiB. `--ub` only
changes the mask tensor (`total_kv_len * n_tokens * 2`, 32 MiB at ub 128) and the
activation buffers, so about 60 to 90 MiB in total. With under 200 MiB of headroom left,
that margin is exactly what decides the run.

So `--ub 64` gets a 106,579-token document through at 210 t/s prefill, 34.7 t/s decode,
7419 MiB peak, with the correct answer extracted. The honest statement is not "224K
works". It is:

| Prompt length | Setting | Prefill | Result |
|---|---:|---:|---|
| 53K tokens | `--ub 128` | 375 t/s | passes |
| 101K tokens | `--ub 128` | n/a | **OOM in prefill scratch** |
| 106K tokens | `--ub 64` | 210 t/s | passes, correct answer |

The over-allocation was the obvious suspect, so it was tried. Two variants: `1.25x`
growth (saves 48 MiB) and flat 8192-token headroom (saves about 120 MiB). **Neither
fixed it**; the 101K prefill still dies in the same `cudaMalloc`. The card is genuinely
full at 7443 MiB before the scratch is even requested, and 450 MiB for two int8-sized KV
buffers does not fit. `--ub` matters because of its own buffers, not the scratch.

That also means `--ub 64` is not a workaround, it is the only setting that fits at 100K+
on this card. Freeing the ~120 MiB the `2 * cap` rule wastes is still worth doing, it just
is not enough on its own.

Working command (224K, MTP + ngram):

```bash
llama-server -m model.gguf -ngl 99 -c 229376 -fa on -b 128 -ub 64 \
  --spec-type draft-mtp,ngram-simple --spec-draft-n-max 2 --spec-draft-p-min 0.3 \
  --oasiskv --oasiskv-resident 256 --oasiskv-cap 4 \
  --oasiskv-index sphere --oasiskv-beta 0.10 --oasiskv-kv-quant wht_int4
```

## What CharKV changed

| # | Change | Author | Before | After |
|---|---|---|---|---|
| 1 | `GGML_CUDA_GDN_MMA` default on (`gated_delta_net.cu:544`) | **CharKV** | 8K 472.5 t/s | 533.6 t/s (**+13%**) |
| 2 | same path, 16K | CharKV | 498.7 | 538.6 (+8.0%) |
| 3 | same path, 40K | CharKV | ~452 | 510.5 (+13%) |
| 4 | same path, 64K | CharKV | 457.8 | 492.2 (+7.5%) |
| 5 | same path, 128K | CharKV | 316.7 | 304.8 (**-3.8%**, no win) |
| 6 | quality at 16K with GDN_MMA on | CharKV | 10/10 | 10/10 (neutral) |
| 7 | resident scaled by context | **CharKV launcher** | fixed 2048 | 2048/1024/512/256, 196K+ opens |
| 8 | preset menu from measurement, not guess | CharKV | 48/55/69/60/25 | 97/98/95/86/60 tok/s |
| 9 | `NGRAM_TIP=simple` as default | CharKV | mod avg 45.8 | simple avg 55.5 (+19-21%) |
| 10 | `--ub 512` to `--ub 128` | CharKV | 128K 7223 MiB | 6979 MiB (-244, speed ~0) |
| 11 | `--oasiskv-cap` 8 to 4 | CharKV | no measurable delta | helps MTP fit at 224K |
| 12 | 100K+ prefill needs `--ub 64` | CharKV | OOM at 101K | 106K token document passes |
| 13 | PTQ1_0 ternary weights | **BasinKV** | would be ~17 GB at Q4 | 27B on an 8 GB card |
| 14 | OASIS KV compression (wht_int4, sphere index, resident) | **BasinKV** | 40K 7221 MiB | 6665 MiB (-556) |
| 15 | 128K to 224K context | **BasinKV** | stock llama.cpp dies ~60K | 224K ceiling |
| 16 | MTP + ngram speculative decode | **BasinKV** | ~30 t/s | 60-100 t/s |
| 17 | MTP enabled at 224K | CharKV + BasinKV | MTP off, 29.6 t/s | 59-65 t/s |

## Prefill and decode benchmarks

Prefill, single run each, medians where noted:

| Context | Tokens | GDN_MMA off | GDN_MMA on | Delta |
|---|---:|---:|---:|---:|
| 8K | 4426 | 472.5 | 533.6 | +13% |
| 16K | 8192 | 498.7 | 538.6 | +8.0% |
| 40K | 15862 | ~452 | 510.5 | +13% |
| 64K | 24281 | 457.8 | 492.2 | +7.5% |
| 128K | 46516 | 316.7 | 304.8 | -3.8% |
| 53K document | 52925 | n/a | 375 | passes |
| 106K document (`--ub 64`) | 106579 | n/a | 210 | passes |

Long-document retrieval, 106,581 tokens, questions about a vault at the head, the middle
and the tail of the document:

| Position | Prefill | Decode | Peak VRAM | Answer |
|---|---:|---:|---:|---|
| vault 1 (head) | 209.6 t/s | 33.4 t/s | 7419 MiB | **correct** |
| vault 200 (middle) | 207.9 t/s | 16.4 t/s | 7431 MiB | **correct** |
| vault 400 (tail) | 207.6 t/s | 41.8 t/s | 7425 MiB | **correct** |

3/3, no lost-in-the-middle effect at this length, no OOM. Each request takes about 8.5
minutes, almost all of it prefill.

Running the same document at 131K context instead of 224K is faster and leaves real
headroom, because the sphere index shrinks with `-c` (357 MiB down to 204 MiB). That frees
enough VRAM for `--ub 128` to survive, and prefill goes from 210 to 287 t/s:

| Context preset | `--ub` | Prefill | Peak VRAM | Answers |
|---|---:|---:|---:|---|
| 224K | 64 | 210 t/s | 7431 MiB | 3/3 correct |
| 131K | 128 | 287 t/s | 7013 MiB | 2/3 correct |

The middle-vault question is the one that failed at 131K and passed at 224K. One run, so
treat it as a lead rather than a finding, but the shape makes sense: a smaller sphere index
means fewer candidate blocks to retrieve from, and middle-of-document lookups are the most
index-sensitive. For documents under ~110K tokens the 131K preset is 37% faster with 400
MiB more headroom; verify retrieval quality before trusting it.

Presets after the CharKV changes (`--ub 128 --oasiskv-cap 4`, verified with back-to-back
requests):

| Preset | VRAM | Copy tok/s | Chat tok/s | Stability |
|---|---:|---:|---:|---|
| 40K | 6.7 GB | 97 | 41 | 4 requests clean |
| 64K | 6.7 GB | 98 | 41 | 4 requests clean |
| 128K | 7.0 GB | 95 | 41 | 4 requests clean |
| 196K | 7.3 GB | 86 | 42 | 4 requests clean |
| 224K | 7.4 GB | 60 | 42 | 9 requests clean |

Decode alone sits at 34 to 49 t/s depending on context. Model weights are 6.23 GB and
the card moves ~272 GB/s, so the bandwidth ceiling is roughly 43.7 t/s. At 40 t/s the
card is at 249 GB/s, 92% of peak, and at 43 t/s it is at 98%. Decode is pinned to the
memory wall; no kernel change moves it. The only multiplier is column reuse inside the
ternary matvec: `PTQ1_0_PT_MAX_COLS 8`, so one weight read can serve up to 8 columns.
Speculative decoding is how those extra columns get filled, which is why it is worth
2-3x and why nothing else is.

## Quality

Two runs, 100 questions each, 16K context, `wht_int4` compression. One access code per
vault in a synthetic multi-vault document, the answer must contain the exact code:

| Run | Score |
|---|---|
| CharKV with OASIS compression | **100/100** |
| OASIS compression disabled | **100/100** |

Same score on both sides, so at 16K the compression costs nothing measurable on this
task. It also means the test is saturated and cannot discriminate finer differences.
Treat "no regression" as the claim, not "equivalent quality".

The 10-question version used earlier had 10% resolution, which is why it looked noisy.
100 questions is the minimum useful resolution here.

## The OASIS trade, measured

40K context, identical `--ub` and `--cap`:

| | VRAM | Copy tok/s | Chat tok/s |
|---|---:|---:|---:|
| OASIS off | 7221 MiB | 102-106 | 44.0 |
| OASIS on | 6665 MiB | 98-99 | 39.7 |

Compression buys **556 MiB and costs 5-10% speed**. That trade is what makes 224K
possible at all: with OASIS off, 64K crashes at 7848 MiB and 128K never opens.

Earlier claims that CharKV speeds decoding up by 42-72% were measurement contamination,
comparing different `--ub` values and modes. Clean A/B says the opposite on speed; the
gain is capacity, not throughput.

## Limits and open problems

1. **Quality regression on pure transformers.** Qwen3.5 9B drops from 8/10 to 3/10 and
   its MTP variant from 9/10 to 3/10 under the same setup. The hybrid SSM model (Bonsai)
   is unaffected at 10/10. Root cause unknown. This must be either fixed or stated loudly
   before anyone points CharKV at their own model.
2. **One card, one model.** All numbers are RTX 4060 Laptop and Bonsai 2.5 27B. The
   GDN_MMA win in particular may look different on a card with more headroom.
3. **The 224K label needs a caveat.** 224K opens, but real prefill above ~100K tokens
   requires `--ub 64` and costs 43% of prefill throughput (375 down to 210 t/s). Short
   prompts never reveal this. Verified up to 106,581 tokens with 3/3 correct answers;
   beyond that, untested. A 131K context runs the same document 37% faster with `--ub 128`
   but missed one of three retrieval questions, so speed and retrieval quality trade off
   somewhere in the index size.
4. **Saturated quality test.** 100/100 on both sides means the test cannot tell good from
   perfect. A harder task set (longer distractors, near-miss codes, multi-hop) is needed.
5. **GDN_MMA loses at 128K.** No adaptive threshold was added. `GGML_CUDA_GDN_MMA=0`
   turns it off manually.

## How the pipeline actually works

Prefill, per attention layer (`llama-graph.cpp:3354-3449`):

1. `mul_mat_q_case<PTQ1_0>` for q/k/v (`mmq.cu:520`), tile I=128, K=256, occupancy 1,
   J from `pick_tiling` (J=64 at ub 64)
2. `prefill_materialize` decompresses the **entire prefix** from int8/wht to F16 scratch
   (`oasiskv_ggml_cuda.cu:10796`)
3. causal mask built as an F16 `total_kv_len x n_tokens` tensor
4. `fattn` mma_f16, ncols2=2 because GQA is 6 (`fattn.cu:274-280`)
5. `PREFILL_COMMIT` re-quantizes the new chunk to int4 into the slab (`oasiskv.cu:730`)
6. `wo` mmq, then FFN

SSM layers replace steps 2 to 5 with conv1d and the gated delta net scan.

Rough share of prefill time at 8K: ternary matmul 75-80% (int8 tensor cores at ~75% of
peak), FlashAttention 10-15%, GDN 10-13%, materialization and masking under 5%. At 128K
the matmul share falls to about 45% while materialization plus KV reads climb to 40-50%.
That is the whole reason the GDN_MMA win vanishes at long context: GDN stops being a
meaningful slice of the time, so speeding it up cannot show.

The GDN MMA kernel itself uses a fixed chunk of C=16 tokens and a grid of `H * n_seqs`
times {1,2,4} (`gated-delta-net-mma.cu:412-416`, launch at `:447-452`). It does not scale
with prompt length, which is fine: its absolute cost is linear either way.

## A note on measurement noise

Copy-heavy prompts look fast and are not reproducible. The same 40K configuration
measured 99.1 t/s on one run and 144.2 t/s on another, because the n-gram draft table's
hit rate depends on what ran before it, including warmup. Chat throughput on a fixed
prompt moved by 4% across the same runs. Use chat throughput, three repeats, median, and
treat any copy number without a fresh server as suspect.

## Where the next wins are

Each of these comes from reading the code path above, not from guessing. None are
implemented yet.

1. **Front-load column reuse instead of chasing bandwidth.** Verified: `mmvq.cu:331-341`
   only takes the PT path when `ne11 <= 4`; five or more columns fall back to MMQ. Raising
   the verify width to 3 draft tokens (n=4, still PT) should add 20-30% on copy-heavy
   prompts. `LLAMA_MTP_CHAIN=1` (`llama-context.cpp:1579`) also removes a host sync per
   turn and is currently off in the launcher.
2. **Turn CUDA graphs back on with OASIS.** `ggml_cuda_oasiskv_graph_compatible`
   (`oasiskv.cu:470-484`) whitelists only `DECODE_APPEND` and `DECODE_LOOKAHEAD`, so a
   bucket containing `DECODE_APPEND_GATHER` disables graph capture (`ggml-cuda.cu:2933`).
   Tokens then run as ~1300 eager launches. Adding the gather op to the whitelist, or
   folding it into `DECODE_APPEND`, should recover the 5-10% that OASIS costs while keeping
   the VRAM win.
3. **Free memory elsewhere, because the prefill scratch fix is not enough.** `2 * cap`
   over-allocates by ~120 MiB at 101K, but trimming it (tried, both `1.25x` and a flat
   headroom) does not save the run. The sphere index is the real block: 357 MiB at 229K
   context, scaling with `-c`. Running the same document at 131K context drops the index
   to 204 MiB and should let `--ub 128` fit, which recovers most of the 43% prefill
   penalty. Untested.
4. **Drop the per-IMMA scale multiply.** `mmq-vec-dot.cuh:355-359` adds 4 FFMA per IMMA,
   which is why the SASS shows 1280 FFMA against 256 IMMA (ratio 11.5). Scaling activations
   per row instead of per 32-block moves the kernel toward tensor-core bound; expected 8-12%
   in the 8K to 64K range.

## Negative results

Tried, measured, no gain. Recorded so nobody repeats them:

| Attempt | Result |
|---|---|
| Waiting on dp4a / IDP instructions | Tensor cores already used (SASS: IMMA 256, no IDP) |
| Forcing occupancy 1 to 2 | 472.5 to 472.4, register spill |
| Smaller MMA tiles (J=96/64/48) | -11% / -16% / -19% |
| cuBLAS FP16 dequant path | -36% |
| Programmatic dependent launch (PDL) | 533.6 to 521.6, harmful |
| Splitting KV cache into two groups | 6009 vs 6011 MiB, nothing |
| Sparse prefill | 0.88x to 1.19x, quality -1.6 |
| A constant prefill term | Does not exist; T(N) = 0.08 s + 2.000 ms per token |
| FP8 attention | Net loss on this card (llama.cpp PR #31802) |
| `--oasiskv-head-split 2 --local-window 2048` | VRAM 7409 to 7657 MiB, backwards |
| Trimming the prefill scratch over-allocation (`1.25x`, then flat headroom) | Saves 48 / 120 MiB, 101K prefill still OOM |
| Whitelisting `DECODE_APPEND_GATHER` for CUDA graph capture | Graph on vs off: 40.5 vs 40.5 t/s, no effect |
| Draft depth 3 instead of 2 (verify n=4, still the PT path) | Copy +1.6%, chat -9%; net loss. n=4 (verify n=5) drops off the PT path entirely: 65.7 t/s |
| Raising the PT mat-vec threshold from 4 to 8 columns | Already measured upstream on Ada: 155 t/s mat-vec vs 244 t/s MMQ at n=8. The current cut is correct for this card |
| Turning OASIS off for short context (40K) to skip the compression cost | Chat 40.4 with OASIS vs 38.7 without, and OASIS saves 556 MiB. The earlier "OASIS is slower" reading was measurement noise |
| Trimming ALU work in the matmul kernel (5 FFMA per IMMA) | Not applicable: 1280 FFMA at 128 lanes is ~10 cycles against ~1024 cycles of IMMA. Under 1% of the time |

## Reproducing

Tools in `benchmarks/charKV/`:

| Tool | What it does |
|---|---|
| `kalite_test.py` | Synthetic multi-vault document, N questions, exact code matching |
| `uzun_test.py` | 100K+ token document, questions at head, middle, tail |
| `sinir_test.py` | Finds the prefill OOM boundary across `--ub`, `--cap`, resident |
| `prefill_hiz.py` | Prefill and decode throughput via the chat endpoint |
| `preset_olc.py` | Per-preset throughput and VRAM |
| `spec_draft.py` | ngram-mod vs ngram-simple draft quality |

All measurements are repeatable. Documents are seeded (`seed=42`), so both sides of an
A/B see the same text.

## License

Apache-2.0, inherited from BasinKV. See [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md).
CharKV is not affiliated with Zellige AI, and none of BasinKV's results are claimed as
ours. Their contribution is the base that makes an 8 GB 27B deployment possible at all.
Ours is a 7 to 13% prefill gain in the short and mid range, a working long-context
recipe, and the negative results that tell you where not to dig.