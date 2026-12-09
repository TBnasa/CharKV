# CharKV patches

Diffs against the llama.cpp source tree used to build CharKV. Apply with `git apply`
or `patch -p1` from the root of the llama.cpp checkout.

| Patch | Effect | Measured |
|---|---|---|
| `0001-gdn-mma-default-on.patch` | Enables the tensor-core MMA path in the gated delta net (SSM) scan by default | Prefill +13% at 8K, +8% at 16K, +13% at 40K, +7.5% at 64K, -4% at 128K |

```bash
git apply patches/0001-gdn-mma-default-on.patch
# rebuild
cmake --build build --target llama-server -j
```

To disable at runtime instead of reverting the patch:

```bash
GGML_CUDA_GDN_MMA=0 llama-server ...
```

## Why not upstream it

The change is a one-line default flip. Upstream's own comment says the path is
"opt-in until end-to-end measurements", so a PR would need to carry the measurements
above plus results on hardware the maintainers care about. It is published here as a
patch so the reasoning and the numbers travel with it. Send it upstream if it holds
on your card.