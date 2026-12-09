#!/usr/bin/env python3
"""196K/224K icin VRAM + stabilite + isi testleri.

Her kombinasyon: sunucu baslat, VRAM/isi oku, kisa istek at, durdur.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.request

BONSAI = "/home/tahir/Applications/Bonsai-demo/run-bonsai.sh"
PORT = 8097

KOD = "\n".join(
    f"def f{i}(x):\n    return x * {i} + {i}\n" for i in range(40)
)

TESTLER = [
    {"ad": "196K R=0", "ctx": 200704, "spec": 1, "env": {"RESIDENT": "0"}},
    {"ad": "196K R=128", "ctx": 200704, "spec": 1, "env": {"RESIDENT": "128"}},
    {"ad": "196K HSPLIT2 LW2048", "ctx": 200704, "spec": 1,
     "env": {"HSPLIT": "2", "LW": "2048"}},
    {"ad": "224K MTP acik", "ctx": 229376, "spec": 1, "env": {"UB": "128"}},
    {"ad": "224K MTP HSPLIT2", "ctx": 229376, "spec": 1,
     "env": {"UB": "128", "HSPLIT": "2", "LW": "2048"}},
]


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


def vram():
    o = sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits").split("\n")[0]
    try:
        return int(float(o))
    except ValueError:
        return 0


def isi():
    o = sh("nvidia-smi --query-gpu=temperature.gpu,power.draw,clocks.sm --format=csv,noheader")
    return o


def durdur():
    subprocess.run(["systemctl", "--user", "stop", "mt"], capture_output=True)
    time.sleep(2)
    for _ in range(60):
        if ":8097" not in sh("ss -ltn"):
            return
        time.sleep(2)


def basla(t):
    envs = {"CTX": str(t["ctx"]), "SPEC": str(t["spec"]), "NGRAM": "1",
            "BASINKV": "1", "BONSAI_NO_MENU": "1", "PORT": str(PORT), **t["env"]}
    envstr = " ".join(f"{k}={v}" for k, v in envs.items())
    setenv = " ".join(f"--setenv={k}={v}" for k, v in envs.items())
    setenv += " --setenv=HOME=/home/tahir"
    cmd = f"cd /home/tahir/Projeler/CharKV/calisma && {envstr} {BONSAI} > /tmp/vt_{t['ad'].replace(' ','_')}.log 2>&1"
    subprocess.run(["systemd-run", "--user", "--unit=mt", "--collect"] + setenv.split() + ["/bin/bash", "-c", cmd],
                   capture_output=True)
    for _ in range(200):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3)
            return True
        except Exception:
            time.sleep(3)
    return False


def istek(prompt, max_token):
    g = {"messages": [{"role": "user", "content": prompt}],
         "max_tokens": max_token, "temperature": 0, "cache_prompt": False}
    r = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(g).encode(), headers={"Content-Type": "application/json"})
    c = json.loads(urllib.request.urlopen(r, timeout=1200).read())
    t = c.get("timings", {}) or {}
    return {"prefill": round(t.get("prompt_per_second", 0), 1),
            "decode": round(t.get("predicted_per_second", 0), 1),
            "tok": t.get("prompt_n", 0)}


def main():
    sonuc = []
    for t in TESTLER:
        print(f"\n=== {t['ad']}", flush=True)
        durdur()
        t0 = time.time()
        if not basla(t):
            print("  ACILMADI", flush=True)
            sonuc.append({**{k: v for k, v in t.items()}, "hata": "acilmadi"})
            durdur()
            continue
        yukleme = round(time.time() - t0, 1)
        time.sleep(2)
        v = vram()
        once = isi()
        try:
            k = istek(f"Sunu aynen yaz:\n{KOD}", 200)
            s = istek("Bir bilgisayar nasil calisir, iki paragraf.", 150)
            hata = None
        except Exception as e:
            k = s = None
            hata = str(e)[:60]
        sonra = isi()
        print(f"  vram {v} MiB | yukleme {yukleme}s | kopya {k} | sohbet {s}", flush=True)
        print(f"  isi/guc/clk once: {once} | sonra: {sonra}", flush=True)
        if hata:
            print(f"  HATA: {hata}", flush=True)
        sonuc.append({"ad": t["ad"], "ctx": t["ctx"], "spec": t["spec"],
                      "env": t["env"], "vram": v, "yukleme_s": yukleme,
                      "kopya": k, "sohbet": s, "hata": hata,
                      "isi_once": once, "isi_sonra": sonra})
        durdur()
    json.dump(sonuc, open("/home/tahir/Projeler/CharKV/calisma/olcumler/vram_test.json", "w"),
              indent=2, ensure_ascii=False)
    print("\n=== OZET")
    for r in sonuc:
        if r.get("hata"):
            print(f"{r['ad']:22s} HATA ({r['hata']})")
        else:
            print(f"{r['ad']:22s} vram {r['vram']:5d} MiB | kopya {(r['kopya'] or {}).get('decode',0):5.1f} | sohbet {(r['sohbet'] or {}).get('decode',0):5.1f}")


if __name__ == "__main__":
    main()