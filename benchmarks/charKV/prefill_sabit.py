#!/usr/bin/env python3
"""Prefill sabit terim analizi: T(N) = a + b*N.

Amac: T(N) fit'indeki 1,13 s'lik sabit terimin gercek mi, yoksa ilk istege ozgu
warm-up (graph capture / buffer alloc) mi oldugunu ayirmak.

Her uzunluk icin ayni prompt 3 kez gonderilir (cache_prompt=false).
Ilk istek ile sonraki istekler arasindaki fark sabit terimin kaynagini gosterir.
"""
import json, sys, time, urllib.request

sys.path.insert(0, ".")
CUMLE = ("The archive keeper recorded that the eastern vault held three brass keys "
         "and a sealed ledger from the old council. ")


def istek(port, metin, max_token=1):
    govde = {
        "messages": [{"role": "user", "content": metin + "\n\nAnswer with one word."}],
        "max_tokens": max_token,
        "temperature": 0,
        "cache_prompt": False,
    }
    veri = json.dumps(govde).encode()
    istek_ = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=veri, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(istek_, timeout=900) as r:
        c = json.loads(r.read())
    duvar = time.time() - t0
    t = c.get("timings") or {}
    return {
        "prompt_n": t.get("prompt_n") or (c.get("usage") or {}).get("prompt_tokens"),
        "prompt_ms": t.get("prompt_ms") or duvar * 1000,
        "duvar_ms": duvar * 1000,
    }


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8097
    hedefler = [256, 512, 1024, 2048, 4096, 8192]
    satirlar = []
    for hedef in hedefler:
        # cumle ~26 token; hedefe gore tekrarla
        belge = CUMLE * max(1, int(hedef / 26))
        for tekrar in range(3):
            r = istek(port, belge)
            satirlar.append((hedef, tekrar, r["prompt_n"], r["prompt_ms"], r["duvar_ms"]))
            print(f"N~{hedef:5d} tekrar{tekrar} prompt_n={r['prompt_n']:6d} "
                  f"prompt_ms={r['prompt_ms']:9.1f} t/s={r['prompt_n']/(r['prompt_ms']/1000):7.1f}", flush=True)

    # ikinci/ucuncu tekrarlarla dogrusal fit
    import statistics
    xs, ys = [], []
    for hedef, tekrar, pn, pms, _ in satirlar:
        if tekrar > 0 and pn:
            xs.append(pn); ys.append(pms / 1000.0)
    n = len(xs)
    mx, my = sum(xs)/n, sum(ys)/n
    b = sum((x-mx)*(y-my) for x, y in zip(xs, ys)) / sum((x-mx)**2 for x in xs)
    a = my - b*mx
    print(f"\nfit (tekrar>=1): T(N) = {a:.2f} s + {b*1000:.3f} ms * N")

    # ilk tekrarlarla ayni fit
    xs1, ys1 = [], []
    for hedef, tekrar, pn, pms, _ in satirlar:
        if tekrar == 0 and pn:
            xs1.append(pn); ys1.append(pms / 1000.0)
    n1 = len(xs1)
    mx1, my1 = sum(xs1)/n1, sum(ys1)/n1
    b1 = sum((x-mx1)*(y-my1) for x, y in zip(xs1, ys1)) / sum((x-mx1)**2 for x in xs1)
    a1 = my1 - b1*mx1
    print(f"fit (ilk tekrar): T(N) = {a1:.2f} s + {b1*1000:.3f} ms * N")
    print(f"FARK: sabit terim {a1-a:+.2f} s, egim {(b1-b)*1000:+.4f} ms")


if __name__ == "__main__":
    main()