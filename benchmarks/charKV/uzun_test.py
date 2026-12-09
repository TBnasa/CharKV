#!/usr/bin/env python3
"""224K stabilite + uzun baglam testi: ~100K tokenlik belge, basi/ortasi/sonu.

Amac: "224K calisiyor" iddiasini kisa promptla degil, gercek uzun belgeyle sinamak.
Olcer: prefill suresi, decode hizi, VRAM zirvesi, isi, cevabin dogrulugu.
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
BELGE_CTX = 262144      # ~105K tokenlik belge
PARAGRAF = 400          # 400 kasa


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


def basla():
    e = {"CTX": os.environ.get("CTX", str(CTX)), "SPEC": "1", "NGRAM": "1", "BASINKV": "1",
         "BONSAI_NO_MENU": "1", "PORT": str(PORT), "RESIDENT": os.environ.get("RESIDENT","256"), "UB": os.environ.get("UB","64"),
         "CAP": "4"}
    es = " ".join(f"{k}={v}" for k, v in e.items())
    se = " ".join(f"--setenv={k}={v}" for k, v in e.items()) + " --setenv=HOME=/home/tahir"
    cmd = f"cd /home/tahir/Projeler/CharKV/calisma && {es} {BONSAI} > /tmp/uzun224.log 2>&1"
    subprocess.run(["systemd-run", "--user", "--unit=mt", "--collect"] + se.split() + ["/bin/bash", "-c", cmd],
                   capture_output=True)
    for _ in range(150):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3)
            return True
        except Exception:
            time.sleep(3)
    return False


def sor(belge, soru, max_token=600):
    g = {"messages": [{"role": "user", "content": f"DOCUMENT:\n{belge}\n\nQUESTION: {soru}"}],
         "max_tokens": max_token, "temperature": 0, "cache_prompt": False}
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                               data=json.dumps(g).encode(),
                               headers={"Content-Type": "application/json"})
    t0 = time.time()
    c = json.loads(urllib.request.urlopen(r, timeout=3600).read())
    return c, time.time() - t0


def ana():
    belge, kodlar = belge_uret(BELGE_CTX, paragraf_sayisi=PARAGRAF)
    print(f"belge: {len(belge)} karakter, {PARAGRAF} kasa", flush=True)
    durdur()
    if not basla():
        print("ACILMADI", flush=True)
        return
    time.sleep(2)
    v0 = vram()
    print(f"acilis VRAM: {v0} MiB", flush=True)

    sonuc = {"vram_acilis": v0, "belge_karakter": len(belge), "sorular": []}
    for kasa in (1, PARAGRAF // 2, PARAGRAF):
        try:
            c, gecen = sor(belge, f"What is the access code for vault {kasa}?")
            t = c.get("timings", {}) or {}
            metin = (c.get("choices", [{}])[0].get("message", {}) or {}).get("content", "")
            dogru = kodlar[kasa]
            bulundu = dogru in metin
            kayit = {
                "kasa": kasa, "beklenen": dogru, "bulundu": bulundu, "cevap": metin[-300:],
                "prefill_tps": round(t.get("prompt_per_second", 0), 1),
                "decode_tps": round(t.get("predicted_per_second", 0), 1),
                "prompt_token": t.get("prompt_n", 0),
                "sure_s": round(gecen, 1),
                "vram": vram(),
                "isi": sh("nvidia-smi --query-gpu=temperature.gpu,power.draw --format=csv,noheader"),
            }
            print(f"  kasa {kasa:3d}: {'DOGRU' if bulundu else 'YANLIS'} | "
                  f"{kayit['prompt_token']} token prefill | {kayit['prefill_tps']} t/s | "
                  "decode {} t/s | {} s | VRAM {} MiB".format(
                      kayit["decode_tps"], kayit["sure_s"], kayit["vram"]), flush=True)
            sonuc["sorular"].append(kayit)
        except Exception as e:
            print(f"  kasa {kasa}: COKTU {str(e)[:60]}", flush=True)
            sonuc["sorular"].append({"kasa": kasa, "hata": str(e)[:80]})
            break

    sonuc["vram_kapanis"] = vram()
    json.dump(sonuc, open("/home/tahir/Projeler/CharKV/calisma/olcumler/uzun224.json", "w"),
              indent=2, ensure_ascii=False)
    durdur()
    dogru_sayi = sum(1 for s in sonuc["sorular"] if s.get("bulundu"))
    print(f"\nSONUC: {dogru_sayi}/{len(sonuc['sorular'])} dogru, VRAM zirve "
          f"{max([s.get('vram', 0) for s in sonuc['sorular']] + [v0])} MiB", flush=True)


if __name__ == "__main__":
    ana()