#!/usr/bin/env python3
"""Preset menusu icin gercek olcum: her preset kopyalama + sohbet hizi ve VRAM.

Kullanim: python3 preset_olc.py
Sonuc: presets.json + ekrana tablo.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request

CALISMA = "/home/tahir/Projeler/CharKV/calisma"
BONSAI = "/home/tahir/Applications/Bonsai-demo/run-bonsai.sh"
PORT = 8097
CIKTI = "/home/tahir/Projeler/CharKV/calisma/olcumler/presets.json"

# run-bonsai.sh menusundeki bes preset
PRESETLER = [
    {"ad": "1) Hiz 40K",   "ctx": 40960,  "spec": 1, "ub": None, "basinkv": 0},
    {"ad": "2) Orta 64K",  "ctx": 65536,  "spec": 1, "ub": None, "basinkv": 1},
    {"ad": "3) Max 128K",  "ctx": 131072, "spec": 1, "ub": None, "basinkv": 1},
    {"ad": "4) Max+ 196K", "ctx": 200704, "spec": 1, "ub": 256, "basinkv": 1},
    {"ad": "5) Ultra 224K","ctx": 229376, "spec": 0, "ub": None, "basinkv": 1},
]

KOD = "\n".join(
    f"def islem_{i}(deger, carpan={i}):\n"
    f"    sonuc = deger * carpan + {i}\n"
    f"    if sonuc > {i * 10}:\n"
    f"        sonuc = sonuc % {i + 7}\n"
    f"    return sonuc\n"
    for i in range(60)
)
PROMPT_KOPYA = f"Asagidaki kodu AYNEN tekrar yaz, aciklama ekleme:\n\n{KOD}"
PROMPT_SOHBET = "Bir bilgisayarin nasil calistigini uc paragrafta anlat."


def rj(payload, timeout=2400):
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def istek(prompt, max_token):
    g = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_token,
        "temperature": 0,
        "cache_prompt": False,
        "stream": False,
    }
    c = rj(g)
    t = c.get("timings", {}) or {}
    return {
        "prefill_tps": round(t.get("prompt_per_second", 0), 1),
        "decode_tps": round(t.get("predicted_per_second", 0), 1),
        "prompt_token": t.get("prompt_n", 0),
        "cevap_token": t.get("predicted_n", 0),
    }


def vram():
    o = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True,
    ).stdout.strip().split("\n")[0]
    try:
        return int(float(o))
    except ValueError:
        return 0


def durdur():
    subprocess.run(["systemctl", "--user", "stop", "mt"], capture_output=True)
    time.sleep(2)
    for _ in range(60):
        s = subprocess.run(["ss", "-ltn"], capture_output=True, text=True).stdout
        if ":8097" not in s:
            return
        time.sleep(2)


def basla(p):
    env = [
        "--setenv=HOME=/home/tahir",
        f"--setenv=CTX={p['ctx']}",
        "--setenv=NGRAM=1",
        "--setenv=BONSAI_NO_MENU=1",
        f"--setenv=PORT={PORT}",
        f"--setenv=SPEC={p['spec']}",
        f"--setenv=BASINKV={p.get('basinkv', 1)}",
    ]
    if p.get("ub"):
        env.append(f"--setenv=UB={p['ub']}")
    cmd = (
        f"cd {CALISMA} && BASINKV={p.get('basinkv', 1)} CTX={p['ctx']} NGRAM=1 SPEC={p['spec']} "
        f"BONSAI_NO_MENU=1 PORT={PORT} "
        + (f"UB={p['ub']} " if p.get("ub") else "")
        + f"{BONSAI} > /tmp/preset_{p['ctx']}.log 2>&1"
    )
    subprocess.run(
        ["systemd-run", "--user", "--unit=mt", "--collect"] + env + ["/bin/bash", "-c", cmd],
        capture_output=True,
    )
    for _ in range(200):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3)
            time.sleep(2)
            return True
        except Exception:
            time.sleep(3)
    return False


def main():
    sonuc = []
    ATLA = {40960}
    for p in PRESETLER:
        if p["ctx"] in ATLA:
            continue
        print(f"\n=== {p['ad']} (ctx {p['ctx']}, spec {p['spec']}, ub {p.get('ub')})", flush=True)
        durdur()
        if not basla(p):
            print("  ACILMADI, atlandi", flush=True)
            sonuc.append({**p, "hata": "acilmadi"})
            durdur()
            continue
        time.sleep(2)
        v = vram()
        try:
            k = istek(PROMPT_KOPYA, 1200)
        except Exception as e:
            k = {"hata": str(e)[:80]}
        try:
            s = istek(PROMPT_SOHBET, 200)
        except Exception as e:
            s = {"hata": str(e)[:80]}
        print(f"  vram {v} MiB | kopya {k} | sohbet {s}", flush=True)
        sonuc.append({**p, "vram_mib": v, "kopya": k, "sohbet": s})
        durdur()

    os.makedirs(os.path.dirname(CIKTI), exist_ok=True)
    json.dump(sonuc, open(CIKTI, "w"), indent=2, ensure_ascii=False)
    print(f"\nKaydedildi: {CIKTI}")
    for r in sonuc:
        if r.get("hata"):
            print(f"{r['ad']:14s} HATA {r['hata']}")
            continue
        k, s = r["kopya"], r["sohbet"]
        print(
            f"{r['ad']:14s} vram {r['vram_mib']:5d} MiB | "
            f"kopya {k.get('decode_tps', 0):5.1f} t/s (prefill {k.get('prefill_tps', 0):5.1f}) | "
            f"sohbet {s.get('decode_tps', 0):5.1f} t/s"
        )


if __name__ == "__main__":
    main()