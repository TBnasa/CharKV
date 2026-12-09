#!/usr/bin/env python3
"""Model bagimsizligi testi: her model icin OASIS kapali (stok FlashAttention) vs acik.

Ayni binary, tek degisken OASIS. Her kosu:
  1) kalite: 16K belgeye gomulu 40 kasa kodundan 10'u sorulur (dogru cevap sayisi)
  2) hiz: ayni belgeyle tek gecis -> prefill t/s ve decode t/s

Kullanim:
  model_test.py                        # 4 modelin hepsi
  model_test.py --modeller "Qwen3.5 9B,Gemma4 12B" --ctx 16384
  model_test.py --oasis 0,1 --kasa 10
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kalite_test import belge_uret, health_bekle, sor, sunucu_baslat  # noqa: E402
from prefill_hiz import hiz_olc  # noqa: E402

CIKTI = os.path.expanduser("~/Projeler/CharKV/calisma/olcumler")
EV = os.path.expanduser("~")

MODELLER = {
    "Bonsai 27B": f"{EV}/Applications/Bonsai-demo/models/bonsai25-gguf/27B/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf",
    "Gemma4 12B": f"{EV}/.lmstudio/models/HauhauCS/Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced/Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf",
    "Qwen3.5 9B": f"{EV}/Applications/Qwen35-demo/models/Qwen3.5-9B-Artemis-IQ4_XS.gguf",
    "Qwen3.5 9B MTP": f"{EV}/Applications/Qwen35-demo/models/Qwen3.5-9B-Loop4-MTP-IQ4_XS.gguf",
    "Inkling 2 Mini": f"{EV}/.lmstudio/models/İnkling/İnkling-mn/Inkling-2-Mini-Ora-2.4bpw.gguf",
}

# 8 GB kartta 16K KV'ye yer kalmayan modeller icin baglam kirpma
CTX_UST = {"Gemma4 12B": 4096, "Inkling 2 Mini": 8192}
# compute buffer'i kucultmeden 7 GB'lik model sigmiyor
RESIDENT_UST = {"Gemma4 12B": 512}
# belge_uret'in token tahmini kodlarda sasiyor; dar ctx'lerde pay birak
BELGE_ORAN = {"Gemma4 12B": 1.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modeller", default="Bonsai 27B,Gemma4 12B,Qwen3.5 9B,Inkling 2 Mini")
    ap.add_argument("--oasis", default="0,1")
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--kasa", type=int, default=10)
    ap.add_argument("--resident", type=int, default=2048)
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--cikti", default="model_test.csv")
    a = ap.parse_args()

    secilenler = [x.strip() for x in a.modeller.split(",") if x.strip()]
    oasisler = [int(x) for x in a.oasis.split(",") if x.strip()]
    kasalar = None

    satirlar = []
    for ad in secilenler:
        yol = MODELLER.get(ad)
        if not yol or not os.path.exists(yol):
            print(f"!! {ad}: model bulunamadi ({yol})", flush=True)
            continue
        for oas in oasisler:
            birim = f"mtest-{ad.split()[0].lower()}-o{oas}"
            ctx = min(a.ctx, CTX_UST.get(ad, a.ctx))
            belge, kodlar = belge_uret(int(ctx * BELGE_ORAN.get(ad, 0.7)))
            kasalar = [v for v in sorted(kodlar) if v % 4 == 0][:a.kasa]
            print(f"\n>> {ad}  OASIS={oas}  ctx={ctx}", flush=True)
            t0 = time.time()
            try:
                res = RESIDENT_UST.get(ad, a.resident) or 2048
                sunucu_baslat("wht_int4", ctx, a.port, birim, res,
                              {"MODEL": yol, "OASIS": str(oas)})
                yukleme = health_bekle(a.port, birim)
            except BaseException as e:  # noqa: BLE001 - SystemExit dahil
                print(f"   ATLANDI: {e}", flush=True)
                satirlar.append({"model": ad, "oasis": oas, "hata": str(e)[:120]})
                subprocess.run(["systemctl", "--user", "stop", birim], capture_output=True)
                continue

            dogru = 0
            ornek = []
            try:
                for v in kasalar:
                    r = sor(a.port, belge, f"What is the access code for vault {v}?")
                    metin = f"{r['metin']} {r['dusunme']}".upper()
                    if kodlar[v].upper() in metin:
                        dogru += 1
                    else:
                        ornek.append((v, kodlar[v], (r["metin"] or r["dusunme"])[:40]))
                # tek cagri hem prefill hem decode timings'i verir
                h = hiz_olc(a.port, belge,
                            f"What is the access code for vault {kasalar[0]}?")
                satir = {
                    "model": ad, "oasis": oas, "kasa_dogru": dogru, "kasa_toplam": len(kasalar),
                    "prefill_tps": h.get("prefill_tps", 0.0),
                    "decode_tps": h.get("decode_tps", 0.0),
                    "prompt_n": h.get("prompt_token"),
                    "yukleme_s": round(yukleme, 1),
                }
                print(f"   kalite {dogru}/{len(kasalar)}  prefill {satir['prefill_tps']} t/s  "
                      f"decode {satir['decode_tps']} t/s  (yukleme {yukleme:.0f}s)", flush=True)
                if ornek:
                    print(f"   kacan: {ornek[:3]}", flush=True)
                satirlar.append(satir)
            except BaseException as e:  # noqa: BLE001
                print(f"   HATA: {e}", flush=True)
                satirlar.append({"model": ad, "oasis": oas, "hata": str(e)[:120]})
            finally:
                subprocess.run(["systemctl", "--user", "stop", birim], capture_output=True)
                print(f"   ({time.time() - t0:.0f}s)", flush=True)

    os.makedirs(CIKTI, exist_ok=True)
    yol = os.path.join(CIKTI, a.cikti)
    alanlar = ["model", "oasis", "kasa_dogru", "kasa_toplam", "prefill_tps", "decode_tps",
               "prompt_n", "yukleme_s", "hata"]
    with open(yol, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=alanlar)
        w.writeheader()
        for s in satirlar:
            w.writerow({k: s.get(k, "") for k in alanlar})

    print(f"\n{'model':16s} {'OASIS':>5s} {'kalite':>7s} {'prefill':>8s} {'decode':>7s}")
    for s in satirlar:
        if "hata" in s:
            print(f"{s['model']:16s} {s['oasis']:>5} HATA: {s['hata'][:50]}")
        else:
            print(f"{s['model']:16s} {s['oasis']:>5} {s['kasa_dogru']}/{s['kasa_toplam']:<5} "
                  f"{s['prefill_tps']:>7.1f} {s['decode_tps']:>7.1f}")
    print(f"\n-> {yol}")


if __name__ == "__main__":
    main()