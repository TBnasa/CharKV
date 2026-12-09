# CharKV measurement tools

Scripts used to produce every number in [CHARKV.md](../../CHARKV.md). They assume a
running `llama-server` and a launcher script that starts it with a given context size.

## Configuration

Each script has two constants at the top that you must point at your own setup:

```python
BONSAI = "/path/to/your/launcher.sh"   # starts llama-server, honours CTX/UB/CAP/... env
PORT   = 8097
```

The launcher is expected to read environment variables (`CTX`, `UB`, `CAP`, `RESIDENT`,
`SPEC`, `NGRAM`, `BASINKV`, `PORT`, `BONSAI_NO_MENU`) and start `llama-server` with the
matching flags. If your launcher differs, edit the `e = {...}` dict in each script; it is
the only place those variables are assembled.

## Tools

| Script | Purpose |
|---|---|
| `kalite_test.py` | Builds a synthetic document of N vaults, one access code each, then asks N questions and checks whether the exact code appears in the answer. `--kasa N` sets question count, `--paragraf N` sets document size. This is the general quality probe. |
| `uzun_test.py` | Generates a 100K+ token document and asks about a vault at the head, middle and tail. Measures prefill throughput, decode throughput, peak VRAM and whether the answer is correct. This is what exposed the `--ub 128` prefill OOM. |
| `sinir_test.py` | Sweeps `--ub`, `--oasiskv-cap` and `--oasiskv-resident` against a long document and reports where prefill runs out of memory. Takes a JSON plan as its only argument. |
| `prefill_hiz.py` | Prefill and decode throughput through the chat endpoint, fixed prompt. |
| `prefill_sabit.py` | Fits T(N) across several prompt lengths to test whether prefill has a constant term. It does not: T(N) = 0.08 s + 2.000 ms per token. |
| `preset_olc.py` | Starts each preset in turn, measures copy and chat throughput plus VRAM. Produces `olcumler/presets.json`. |
| `spec_draft.py` | Compares `ngram-mod` and `ngram-simple` draft acceptance and throughput. |
| `vram_test.py` | VRAM and startup sweep across context sizes and resident settings. |
| `stabilite_test.py` | Sends several back-to-back requests and reports whether the server survives. |
| `model_test.py` | Runs the same probe across different model architectures. |

## Notes

- Health checks must use `curl -sf`. A plain `curl -s` returns 0 on a 503 and the script
  then fires a request into a server that is not ready.
- Always drain the port between runs. A leftover `llama-server` silently contaminates the
  next measurement; the scripts here stop the unit, kill stray processes, then wait for
  the port to close.
- Start below 57 C. Above that, clocks move and the throughput numbers stop being
  comparable.
- Documents are seeded (`seed=42`), so two runs see the same text and an A/B is fair.