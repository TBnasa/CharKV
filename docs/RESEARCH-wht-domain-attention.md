# Attending directly over the compressed KV cache

Status: **math verified, kernel not written.** This is the one line of work that removes a
real cost instead of tuning a knob, so it is written down before any code exists.

## The cost we are paying today

OASIS stores KV as WHT-INT4: each 256-dimension vector is rotated by an orthonormal
randomized Walsh-Hadamard transform, then quantized to signed 4-bit against a single
per-vector scale (132 bytes per vector: 128 packed nibbles plus a float32 scale).

But attention does not read that format. Before every prefill chunk, `prefill_materialize`
allocates a scratch buffer sized from `total_kv_len`, dequantizes the entire prefix back to
F16 into it, and only then runs flash attention. Two consequences, both measured:

- The scratch pair peaks at 397-512 MiB, and is what makes `--ub 128` fail with
  `cudaMalloc` at 101K tokens. `--ub 64` is not a tuning choice, it is the only setting
  that fits.
- Materialization happens once per chunk over the whole prefix, so its total work grows as
  O(N^2 / ub). At 128K+ this is the second largest term in prefill time, behind the
  matmuls.

## Why it is unnecessary

The transform is orthonormal. Write `W` for rotate-then-scale, so `W^T W = I`. Then for any
query and key:

    (W q) . (W k) = q^T W^T W k = q . k

Attention scores are unchanged if both sides live in the rotated domain. The same argument
holds for the value path: if `V` is stored rotated, the attention output comes out rotated
and one transpose at the end undoes it. Softmax is elementwise along the key axis, so it is
unaffected.

So attention can run entirely inside the compressed domain. The dequantization step then
becomes a plain `signed_int4 * scale`, with no transform at all, and the two 500 MiB
scratch allocations disappear.

## Numerical check

`scripts/wht_domain_attention.py` builds random Q/K/V (d=256, 512 tokens, 4 heads, signs
fixed by seed) and compares three paths: exact float attention, today's dequantize-to-F16
path, and attention in the rotated domain.

    orthogonality |Wt(W(x)) - x|        = 5.4e-07
    float vs today (quant error)        max|d| = 0.088677   cos = 0.984088843
    float vs rotated (quant error)      max|d| = 0.088677   cos = 0.984088843
    today vs rotated                    max|d| = 0.000000   cos = 1.000000000

The two paths agree bit for bit. The quantization error is identical, as it must be: it is
the same quantizer, only the domain the dot product is evaluated in differs.

## What the kernel work looks like

1. A ggml tensor type for WHT-INT4: block size 256, type size 132, one float32 scale per
   block, signed nibbles with no zero-point. The existing `mmq`/`mul_mat` paths never see
   it; only flash attention reads it.
2. A K/V tile loader in `fattn-mma-f16.cuh` next to the Q4_0 one (`:540`), differing in
   two ways: the block spans the whole 256-dimension vector rather than 32 elements, and
   the nibble is signed with a single scale instead of an asymmetric offset per 32.
3. `prefill_materialize` and `ensure_prefill_scratch` are deleted from the prefill path,
   along with the `--ub 64` workaround for long documents.
4. The query is rotated once on the way in and the attention output once on the way out,
   both O(tokens * head_dim).

## Expected effect, to be measured

At 106,581 tokens, prefill currently runs at 210 t/s with `--ub 64` and 287 t/s at 131K
context with `--ub 128`. Removing the O(N^2) term and freeing the scratch should let the
full-context run take the `--ub 128` path, which measures 375-441 t/s on shorter inputs.
The VRAM ceiling drops by roughly 500 MiB, which is exactly the shortfall that keeps
`--ub 128` from fitting at 224K today.

## Risks

The FA tile path assumes 32-element blocks throughout; a 256-element block changes the
vectorization of the loader and may need a dedicated tile shape. The transform of Q and the
output must use the exact same signs as the quantizer, which are model-independent and
seeded, so this is a constant to share rather than a per-model artifact.
