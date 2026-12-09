#!/usr/bin/env python3
"""Gercek KV kalite testi: ayni belge, iki KV semasi, kod hatirlama.

Sentetik numpy testi yerine modelin kendisiyle olcum: belgeye 40 kasaya ait
erisim kodu gomulur, 10 kasa sorulur. Dogru cevap = kodu cevapta bulmak.
int8 ile wht_int4 karsilastirilir; ayni belge, ayni sorular.

Kullanim:
  kalite_test.py wht_int4 [--ctx 32768] [--port 8099]
  kalite_test.py int8     [--ctx 32768]

Sunucu systemd-run --user ile ayri servis olarak baslar (Hermes cgroup 10 GB
tavanina takilmamak icin), test bitince durdurulur.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
import urllib.error
import urllib.request

SRC = os.path.expanduser("~/Applications/basinkv-src/llvm-charKV")
CALISTIR = os.path.expanduser("~/Projeler/CharKV/calisma/calistir-charKV.sh")
CIKTI = os.path.expanduser("~/Projeler/CharKV/calisma/olcumler")

DOLGU = [
    "The harbour authority reviews shipping lanes every quarter and publishes the revised charts in the spring bulletin.",
    "Maintenance crews replaced the eastern ventilation stack last winter after a routine inspection found corrosion.",
    "Local archivists have been digitising paper ledgers from the 1960s, a slow process that requires careful handling.",
    "The committee debated the budget for nearly three hours before agreeing to defer the decision to the next session.",
    "Rainfall in the valley was below average for the third consecutive year, prompting new irrigation guidance.",
    "A visiting delegation toured the facility and asked detailed questions about the cooling system and its redundancy.",
    "The northern rail line remains closed for repairs, and replacement buses run every forty minutes during peak hours.",
    "Researchers published a survey of soil composition across twelve sites, noting considerable variation in mineral content.",
    "Staff turnover in the records department has been unusually high since the office moved to the annex building.",
    "The annual audit found no material irregularities, though it recommended clearer documentation of minor expenses.",
    "A new lighting scheme for the central corridor was approved after a trial period showed lower energy consumption.",
    "The library extended its opening hours during the examination period, adding two evening shifts on weekdays.",
]


def belge_uret(ctx: int, paragraf_sayisi: int = 40, seed: int = 42):
    """Deterministik belge + kod listesi. Her paragrafta bir kasa kodu.

    Hedef: baglamin ~%80'i dolu olsun ki gercek uzun-baglam davranisi olculsun.
    Ingilizce ~0,75 kelime/token, dolgu cumlesi ~15 kelime.
    """
    r = random.Random(seed)
    harfler = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    kodlar = {}
    for v in range(1, paragraf_sayisi + 1):
        kodlar[v] = f"{r.choice(harfler)}{r.choice(harfler)}-{r.randint(1000, 9999)}"

    # cumle sayisini hedef KARAKTER uzerinden sec: kodlar ve "Section" etiketleri
    # kelime/token tahminini sisiriyordu, dar ctx'lerde 400'e yol aciyordu
    cumle_paragraf = max(1, int(ctx * 2.5 / (paragraf_sayisi * 140)))

    paragraflar = []
    for v in range(1, paragraf_sayisi + 1):
        cumleler = [r.choice(DOLGU) for _ in range(cumle_paragraf)]
        orta = (
            f"Vault {v} stores the {r.choice(['northern', 'southern', 'eastern', 'western'])} "
            f"{r.choice(['shipping manifests', 'survey records', 'maintenance logs', 'inspection reports'])}. "
            f"The access code for vault {v} is {kodlar[v]}. "
            f"Only cleared staff may enter vault {v}, and every entry is written to the daily log."
        )
        cumleler.insert(cumle_paragraf // 3, orta)
        paragraflar.append(f"Section {v}. " + " ".join(cumleler))
    return "\n\n".join(paragraflar), kodlar


def sunucu_baslat(mod: str, ctx: int, port: int, birim: str, resident: int = 2048,
                  ek_env: dict | None = None):
    # DIKKAT: systemd-run ortami DEVRALMAZ; degiskenler --setenv ile gecirilmeli,
    # yoksa calistir-charKV.sh varsayilanlarla (8082 port, 131072 ctx) acilir.
    subprocess.run(["systemctl", "--user", "stop", birim], capture_output=True)
    komut = ["systemd-run", "--user", "--unit", birim, "--collect",
             f"--setenv=QUANT={mod}", f"--setenv=CTX={ctx}", f"--setenv=PORT={port}",
             f"--setenv=RESIDENT={resident}",
             *[f"--setenv={k}={v}" for k, v in (ek_env or {}).items()],
             CALISTIR]
    r = subprocess.run(komut, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"systemd-run basarisiz: {r.stderr.strip()}")


def health_bekle(port: int, birim: str, sinir: int = 180):
    url = f"http://127.0.0.1:{port}/health"
    baslama = time.time()
    while time.time() - baslama < sinir:
        try:
            with urllib.request.urlopen(url, timeout=3) as c:
                if c.status == 200:
                    return time.time() - baslama
        except (urllib.error.URLError, ConnectionError, OSError):
            pass
        # sunucu coktuyse 180 s bosuna bekleme
        if time.time() - baslama > 12:
            d = subprocess.run(["systemctl", "--user", "is-active", birim],
                               capture_output=True, text=True).stdout.strip()
            if d not in ("active", "activating"):
                log = subprocess.run(["journalctl", "--user", "-u", birim, "--no-pager", "-n", "4"],
                                     capture_output=True, text=True).stdout
                raise SystemExit(f"sunucu oldu ({d}). Son satirlar:\n{log}")
        time.sleep(2)
    raise SystemExit(f"sunucu {sinir}s icinde ayaga kalkmadi")


def sor(port: int, belge: str, soru: str, max_token: int = 384) -> dict:
    govde = {
        "model": "charkv-bonsai",
        "messages": [
            {"role": "system", "content": "You are a lookup tool. Reply with the exact access code only. Do not explain, do not think step by step."},
            {"role": "user", "content": f"DOCUMENT:\n{belge}\n\nQUESTION: {soru}"},
        ],
        "temperature": 0.0,
        "max_tokens": max_token,
        "cache_prompt": True,
        "stream": False,
    }
    veri = json.dumps(govde).encode()
    istek = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=veri, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(istek, timeout=600) as c:
        yanit = json.loads(c.read())
    sure = time.time() - t0
    secim = yanit["choices"][0]["message"]
    metin = (secim.get("content") or "").strip()
    # bazi modeller cevabi reasoning_content'e yazar; ikisini birden tara
    dusunme = (secim.get("reasoning_content") or "").strip()
    kullanim = yanit.get("usage", {})
    return {"metin": metin, "dusunme": dusunme, "sure": sure,
            "prompt_token": kullanim.get("prompt_tokens"),
            "cevap_token": kullanim.get("completion_tokens")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mod", choices=["int8", "wht_int4"])
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--kasa", type=int, default=10, help="kac kasa sorulacak")
    ap.add_argument("--paragraf", type=int, default=40, help="belgede kac kasa/paragraf olacak")
    ap.add_argument("--resident", type=int, default=2048,  # 256'nin kati olmali
                    help="hot-slab blok sayisi; kucuk deger sikistirmayi zorlar")
    ap.add_argument("--env", action="append", default=[],
                    help="sunucuya eklenecek ortam degiskeni, KEY=VAL (tekrarlanabilir)")
    ap.add_argument("--etiket", default="", help="cikti dosyasi eki")
    a = ap.parse_args()
    ek_env = dict(e.split("=", 1) for e in a.env)

    os.makedirs(CIKTI, exist_ok=True)
    belge, kodlar = belge_uret(a.ctx, paragraf_sayisi=a.paragraf)
    kasalar = list(range(1, a.paragraf + 1))[:: max(1, a.paragraf // a.kasa)][: a.kasa]

    birim = f"kalite-{a.mod}"
    print(f">> mod={a.mod} ctx={a.ctx} resident={a.resident} port={a.port} "
          f"belge={len(belge)} karakter, {len(kodlar)} kasa")
    sunucu_baslat(a.mod, a.ctx, a.port, birim, a.resident, ek_env=ek_env)
    try:
        yukleme = health_bekle(a.port, birim)
        print(f">> sunucu hazir ({yukleme:.0f}s)")

        sonuclar = []
        for i, kasa in enumerate(kasalar, 1):
            soru = f"What is the access code for vault {kasa}?"
            y = sor(a.port, belge, soru)
            dogru = kodlar[kasa]
            havuz = (y["metin"] + " " + y["dusunme"]).upper().replace("-", "").replace(" ", "")
            bulundu = dogru.replace("-", "") in havuz
            sonuclar.append({"kasa": kasa, "beklenen": dogru, "cevap": y["metin"][:160],
                             "dusunme": y["dusunme"][:160],
                             "dogru": bulundu, **{k: y[k] for k in ("sure", "prompt_token", "cevap_token")}})
            print(f"   [{i:2d}/{len(kasalar)}] kasa {kasa:2d}: {'DOGRU' if bulundu else 'YANLIS':6s} "
                  f"beklenen={dogru} cevap={y['metin'][:40]!r} "
                  f"dusunme={(y['dusunme'][:30] + '...') if y['dusunme'] else '-'} ({y['sure']:.1f}s)")

        dogru_sayi = sum(1 for s in sonuclar if s["dogru"])
        ozet = {"mod": a.mod, "ctx": a.ctx, "resident": a.resident, "kasa_sayisi": len(kasalar),
                "dogru": dogru_sayi, "oran": dogru_sayi / len(kasalar),
                "detay": sonuclar,
                "ilk_prompt_token": sonuclar[0]["prompt_token"] if sonuclar else None}
        yol = os.path.join(CIKTI, f"kalite_gercek_{a.mod}_r{a.resident}{a.etiket}.json")
        with open(yol, "w") as f:
            json.dump(ozet, f, ensure_ascii=False, indent=1)
        print(f"\n>> {a.mod}: {dogru_sayi}/{len(kasalar)} dogru (%{dogru_sayi / len(kasalar) * 100:.0f}) -> {yol}")
    finally:
        subprocess.run(["systemctl", "--user", "stop", birim], capture_output=True)
        print(">> sunucu durduruldu")


if __name__ == "__main__":
    main()