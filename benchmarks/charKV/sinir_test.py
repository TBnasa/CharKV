#!/usr/bin/env python3
"""Prefill OOM sinirini bul: hangi token sayisinda cokuyor, hangi ayar kurtariyor?

Her kosu: sunucu baslat (verilen ub/cap/resident), tek uzun belge gonder,
OOM var mi bak. VRAM ve isi kaydet.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, "/home/tahir/Projeler/CharKV/calisma")
from kalite_test import belge_uret  # noqa: E402

BONSAI = "/home/tahir/Applications/Bonsai-demo/run-bonsai.sh"
PORT = 8097
CTX = 229376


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
    time.sleep(4)
    for _ in range(60):
        if ":8097" not in sh("ss -ltn"):
            return
        time.sleep(2)


def basla(ub, cap, res, log):
    e = {"CTX": str(CTX), "SPEC": "1", "NGRAM": "1", "BASINKV": "1", "BONSAI_NO_MENU": "1",
         "PORT": str(PORT), "RESIDENT": str(res), "UB": str(ub), "CAP": str(cap)}
    es = " ".join(f"{k}={v}" for k, v in e.items())
    se = " ".join(f"--setenv={k}={v}" for k, v in e.items()) + " --setenv=HOME=/home/tahir"
    cmd = f"cd /home/tahir/Projeler/CharKV/calisma && {es} {BONSAI} > {log} 2>&1"
    subprocess.run(["systemd-run", "--user", "--unit=mt", "--collect"] + se.split() + ["/bin/bash", "-c", cmd],
                   capture_output=True)
    for _ in range(150):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3)
            return True
        except Exception:
            time.sleep(3)
    return False


def dene(ub, cap, res, paragraf, log):
    belge, kodlar = belge_uret(262144, paragraf_sayisi=paragraf)
    durdur()
    if not basla(ub, cap, res, log):
        return {"ub": ub, "cap": cap, "res": res, "paragraf": paragraf, "durum": "ACILMADI"}
    time.sleep(2)
    v0 = vram()
    g = {"messages": [{"role": "user", "content": f"DOCUMENT:\n{belge}\n\nQUESTION: What is the access code for vault 1?"}],
         "max_tokens": 300, "temperature": 0, "cache_prompt": False}
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                               data=json.dumps(g).encode(),
                               headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        c = json.loads(urllib.request.urlopen(r, timeout=3600).read())
        t = c.get("timings", {}) or {}
        metin = (c.get("choices", [{}])[0].get("message", {}) or {}).get("content", "")
        kayit = {"ub": ub, "cap": cap, "res": res, "paragraf": paragraf, "durum": "OK",
                 "token": t.get("prompt_n", 0), "prefill_tps": round(t.get("prompt_per_second", 0), 1),
                 "decode_tps": round(t.get("predicted_per_second", 0), 1),
                 "sure_s": round(time.time() - t0, 1), "vram_acilis": v0, "vram_zirve": vram(),
                 "dogru": kodlar[1] in metin, "cevap": metin[-200:]}
    except Exception as e:
        kayit = {"ub": ub, "cap": cap, "res": res, "paragraf": paragraf,
                 "durum": f"COKTU: {str(e)[:50]}", "vram_acilis": v0, "vram_zirve": vram(),
                 "log_hatasi": sh(f"grep -iE 'out of memory|failed' {log} | tail -2")}
    durdur()
    return kayit


if __name__ == "__main__":
    plan = json.loads(sys.argv[1]) if len(sys.argv) > 1 else [
        {"ub": 64, "cap": 2, "res": 128, "paragraf": 400},
    ]
    sonuc = []
    for p in plan:
        log = f"/tmp/sinir_{p['ub']}_{p['cap']}_{p['paragraf']}.log"
        print(f"deniyor: {p}", flush=True)
        k = dene(p["ub"], p["cap"], p["res"], p["paragraf"], log)
        print(f"  -> {k.get('durum')} token={k.get('token')} prefill={k.get('prefill_tps')} "
              f"vr={k.get('vram_zirve')} MiB", flush=True)
        sonuc.append(k)
        json.dump(sonuc, open("/home/tahir/Projeler/CharKV/calisma/olcumler/sinir.json", "w"),
                  indent=2, ensure_ascii=False)