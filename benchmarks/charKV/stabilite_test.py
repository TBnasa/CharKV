#!/usr/bin/env python3
"""224K + MTP stabilite: hangi VRAM butcesinde cokme olmuyor?

Her kombinasyonda sunucu baslat, ard arda 3 istek at, cokme var mi bak.
"""
from __future__ import annotations

import json
import subprocess
import time
import urllib.request

BONSAI = "/home/tahir/Applications/Bonsai-demo/run-bonsai.sh"
PORT = 8097
KOD = "\n".join(f"def f{i}(x):\n    return x * {i} + {i}" for i in range(40))

KOMBINASYONLAR = [
    {"ad": "R128 ub128 cap4", "env": {"RESIDENT": "128", "UB": "128", "CAP": "4"}},
    {"ad": "R128 ub64 cap4",  "env": {"RESIDENT": "128", "UB": "64",  "CAP": "4"}},
    {"ad": "R64 ub64 cap2",   "env": {"RESIDENT": "64",  "UB": "64",  "CAP": "2"}},
]


def sh(c):
    return subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()


def vram():
    try:
        return int(float(sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits").split("\n")[0]))
    except ValueError:
        return 0


def durdur():
    subprocess.run(["systemctl", "--user", "stop", "mt"], capture_output=True)
    sh("pgrep -f '[l]lama-server' | xargs -r kill")
    time.sleep(3)
    for _ in range(60):
        if ":8097" not in sh("ss -ltn"):
            return
        time.sleep(2)


def basla(env):
    e = {"CTX": "229376", "SPEC": "1", "NGRAM": "1", "BASINKV": "1",
         "BONSAI_NO_MENU": "1", "PORT": str(PORT), **env}
    envstr = " ".join(f"{k}={v}" for k, v in e.items())
    setenv = " ".join(f"--setenv={k}={v}" for k, v in e.items()) + " --setenv=HOME=/home/tahir"
    cmd = f"cd /home/tahir/Projeler/CharKV/calisma && {envstr} {BONSAI} > /tmp/st_{env['RESIDENT']}_{env['UB']}.log 2>&1"
    subprocess.run(["systemd-run", "--user", "--unit=mt", "--collect"] + setenv.split() + ["/bin/bash", "-c", cmd],
                   capture_output=True)
    for _ in range(120):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3)
            return True
        except Exception:
            time.sleep(3)
    return False


def istek(p, mt):
    g = {"messages": [{"role": "user", "content": p}], "max_tokens": mt,
         "temperature": 0, "cache_prompt": False}
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                               data=json.dumps(g).encode(),
                               headers={"Content-Type": "application/json"})
    c = json.loads(urllib.request.urlopen(r, timeout=1200).read())
    t = c.get("timings", {}) or {}
    return round(t.get("predicted_per_second", 0), 1)


def ana():
    for k in KOMBINASYONLAR:
        print(f"\n=== {k['ad']}", flush=True)
        durdur()
        if not basla(k["env"]):
            print("  ACILMADI", flush=True)
            continue
        time.sleep(2)
        v = vram()
        print(f"  vram {v} MiB", flush=True)
        adimlar = []
        try:
            adimlar.append(("kopya", istek("Sunu aynen yaz:\n" + KOD, 400)))
            adimlar.append(("sohbet", istek("Bir bilgisayar nasil calisir, iki paragraf.", 250)))
            adimlar.append(("sohbet2", istek("CharKV nedir? Kisa anlat.", 150)))
            adimlar.append(("kopya2", istek("Sunu aynen yaz:\n" + KOD, 400)))
            durum = "STABIL"
        except Exception as e:
            durum = f"COKTU: {str(e)[:40]}"
        print(f"  adimlar {adimlar} -> {durum}", flush=True)
        durdur()


if __name__ == "__main__":
    ana()