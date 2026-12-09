#!/usr/bin/env python3
"""Spec draft kalitesi: hangi n-gram tipi kod kopyalamada daha iyi draft uretir.

Ayni 4000 token'lik kod, 4 spec konfigi, iki is yuku. Metrikler: decode t/s,
draft_n, kabul edilen, kabul orani, ortalama kabul uzunlugu, prefill t/s.
Her konfig icin sunucu yeniden baslar (resident cache kirlenmesi olmasin).

Kullanim: spec_draft.py [--predict 1024] [--ctx 16384]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
import urllib.request

SRC = os.path.expanduser("~/Applications/basinkv-src/llvm-charKV")
CALISTIR = os.path.expanduser("~/Projeler/CharKV/calisma/calistir-charKV.sh")
CIKTI = os.path.expanduser("~/Projeler/CharKV/calisma/olcumler")

KONFIGLER = [
    ("mtp+ngram-mod", "draft-mtp,ngram-mod"),
    ("mtp+map-k", "draft-mtp,ngram-map-k"),
    ("mtp+simple", "draft-mtp,ngram-simple"),
    ("mtp+cache", "draft-mtp,ngram-cache"),
]


def kod_uret(adet: int = 120) -> str:
    parca = []
    for i in range(adet):
        parca.append(
            f"def islem_{i}(deger, carpan={i}):\n"
            f"    sonuc = deger * carpan + {i}\n"
            f"    if sonuc > {i * 10}:\n"
            f"        sonuc = sonuc % {i + 7}\n"
            f"    return sonuc\n")
    return "\n".join(parca)


KOD = kod_uret()
PROFILLER = {
    "kopyala": f"Asagidaki kodu AYNEN tekrar yaz. Hicbir aciklama ekleme, hicbir seyi degistirme:\n\n{KOD}",
    "serbest": ("Yagmurlu bir aksamda limanda gecen, yasli bir gemici ile kayip bir fener "
                "arasindaki iliskiyi anlatan akici bir hikaye yaz. Betimleme agirlikli olsun."),
    "duzenle": (f"Asagidaki kodu al, sadece `islem_7` fonksiyonunun adini `islem_yedi` yap. "
                f"Geri kalan her seyi karakter karakter AYNEN koru, aciklama ekleme:\n\n{KOD}"),
}

ALANLAR = ["zaman", "konfig", "is", "predicted_n", "decode_ts", "draft_n",
           "draft_kabul", "kabul_orani", "kabul_ort", "ttft_s", "prefill_ts", "durum"]


def sunucu_baslat(spec: str, ctx: int, port: int, birim: str):
    subprocess.run(["systemctl", "--user", "stop", birim], capture_output=True)
    komut = ["systemd-run", "--user", "--unit", birim, "--collect",
             f"--setenv=SPEC={spec}", f"--setenv=CTX={ctx}", f"--setenv=PORT={port}",
             CALISTIR]
    r = subprocess.run(komut, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip())


def bekle(port: int, birim: str, sinir: int = 120) -> None:
    url = f"http://127.0.0.1:{port}/health"
    t0 = time.time()
    while time.time() - t0 < sinir:
        try:
            if urllib.request.urlopen(url, timeout=3).status == 200:
                return
        except Exception:
            pass
        if time.time() - t0 > 12:
            d = subprocess.run(["systemctl", "--user", "is-active", birim],
                               capture_output=True, text=True).stdout.strip()
            if d not in ("active", "activating"):
                raise RuntimeError(f"sunucu oldu ({d})")
        time.sleep(1.5)
    raise RuntimeError(f"sunucu {sinir}s icinde acilmadi")


def olc(port: int, metin: str, predict: int) -> dict:
    govde = {"messages": [{"role": "user", "content": metin}],
             "n_predict": predict, "temperature": 0.0,
             "stream": False, "cache_prompt": False}
    istek = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                   data=json.dumps(govde).encode(),
                                   headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(istek, timeout=1800) as c:
        y = json.loads(c.read())
    return y.get("timings", {})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predict", type=int, default=1024)
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--konfigler", default="", help="virgulle secim, bos = hepsi")
    ap.add_argument("--tekrar", type=int, default=1)
    ap.add_argument("--cikti", default="", help="csv adi (olcumler/ altina)")
    a = ap.parse_args()

    os.makedirs(CIKTI, exist_ok=True)
    secili = KONFIGLER if not a.konfigler else [
        k for k in KONFIGLER if k[0] in a.konfigler.split(",")]
    satirlar = []
    for etiket, spec in secili:
      for tek in range(1, a.tekrar + 1):
        birim = "sd-" + etiket.replace("+", "-")
        print(f"\n=== {etiket} (spec={spec}) tekrar {tek}/{a.tekrar} ===", flush=True)
        try:
            sunucu_baslat(spec, a.ctx, a.port, birim)
            bekle(a.port, birim)
            print("  sunucu hazir", flush=True)
        except Exception as e:
            print(f"  ATLANDI: {e}", flush=True)
            subprocess.run(["systemctl", "--user", "stop", birim], capture_output=True)
            continue

        for is_, metin in PROFILLER.items():
            try:
                t = olc(a.port, metin, a.predict)
            except Exception as e:
                print(f"  {is_:8s} HATA {e}", flush=True)
                continue
            dn = t.get("draft_n", 0) or 0
            dk = t.get("draft_n_accepted", 0) or 0
            pn = t.get("predicted_n", 0) or 0
            kayit = {
                "zaman": time.strftime("%Y-%m-%d %H:%M:%S"),
                "konfig": etiket, "is": is_, "predicted_n": pn,
                "decode_ts": f"{t.get('predicted_per_second', 0):.1f}",
                "draft_n": dn, "draft_kabul": dk,
                "kabul_orani": f"{dk / dn * 100:.0f}%" if dn else "-",
                "kabul_ort": f"{dk / dn:.2f}" if dn else "-",
                "ttft_s": f"{t.get('prompt_ms', 0) / 1000:.1f}",
                "prefill_ts": f"{t.get('prompt_per_second', 0):.1f}",
                "durum": "ok",
            }
            satirlar.append(kayit)
            print(f"  {is_:8s} {kayit['decode_ts']:>5s} t/s | draft {dn} -> kabul {dk} "
                  f"({kayit['kabul_orani']}, ort {kayit['kabul_ort']}) | "
                  f"prefill {kayit['prefill_ts']} t/s", flush=True)
        subprocess.run(["systemctl", "--user", "stop", birim], capture_output=True)
        time.sleep(3)
      # tekrar dongusu sonu

    ad = a.cikti or ("spec_draft_tipleri.csv" if a.tekrar == 1 else "spec_draft_tekrar.csv")
    yol = os.path.join(CIKTI, ad)
    with open(yol, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ALANLAR, extrasaction="ignore")
        w.writeheader()
        w.writerows(satirlar)

    print(f"\n{'konfig':16s} {'is':8s} {'t/s':>6s} {'draft':>6s} {'kabul':>6s} {'oran':>5s} {'ort':>5s}")
    for s in satirlar:
        print(f"{s['konfig']:16s} {s['is']:8s} {s['decode_ts']:>6s} {s['draft_n']:>6d} "
              f"{s['draft_kabul']:>6d} {s['kabul_orani']:>5s} {s['kabul_ort']:>5s}")
    print(f"\n-> {yol}")


if __name__ == "__main__":
    sys.exit(main())