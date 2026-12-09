#!/usr/bin/env python3
"""Prefill hizi vs sikistirma zamanlamasi.

Hipotez: prefill sirasinda token basina KV sikistirma (wht_int4/int8 quantize) yapiliyor;
bu is prefill sonuna ertelenebilirse prefill hizlanir. Kodu degistirmeden ust siniri olcmek
icin ayni prompt farkli `--oasiskv-resident` degerleriyle calistirilir:

  resident kucuk -> hot slab cabuk dolar -> prefill boyunca sikistirma devrede
  resident buyuk -> tum baglam hot slab'e sigar -> prefill'de sikistirma YOK

Her kosu yeni sunucu (resident cache kirlenmesi olmasin). Metrik: /completion timings.

Kullanim: prefill_hiz.py [--ctx 32768] [--mod wht_int4] [--residentlar 256,512,1024,2048]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kalite_test import belge_uret, health_bekle, sunucu_baslat  # noqa: E402

CIKTI = os.path.expanduser("~/Projeler/CharKV/calisma/olcumler")


def prefill_olc(port: int, belge: str, n_predict: int = 1,
                prompt_eki: str = "\n\nAnswer:") -> dict:
    govde = {
        "prompt": belge + prompt_eki,
        "n_predict": n_predict,
        "temperature": 0.0,
        "cache_prompt": False,
        "stream": False,
    }
    istek = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=json.dumps(govde).encode(),
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(istek, timeout=1800) as c:
        y = json.loads(c.read())
    t = y.get("timings", {}) or {}
    if not t.get("predicted_per_second") and t.get("predicted_ms"):
        t["predicted_per_second"] = (t.get("predicted_n") or 0) / (t["predicted_ms"] / 1000.0)
    duvar = time.time() - t0
    # timings guvenilmezse duvar saatinden turet
    if not t.get("prompt_per_second") and t.get("prompt_n"):
        t["prompt_per_second"] = t["prompt_n"] / max(duvar - 0.05, 0.001)
    if not t.get("predicted_per_second") and t.get("predicted_n"):
        t["predicted_per_second"] = t["predicted_n"] / max(duvar - (t.get("prompt_n") or 0) / max(t.get("prompt_per_second") or 1, 0.001), 0.001)
    return {"duvar_s": duvar, "timings": t}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--mod", default="wht_int4", choices=["int8", "wht_int4"])
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--residentlar", default="256,512,1024,2048")
    ap.add_argument("--ublar", default="", help="ubatch taramasi, or. 256,512,1024")
    ap.add_argument("--b", type=int, default=2048, help="mantiksal batch (ub taramasinda)")
    a = ap.parse_args()

    residentlar = [int(x) for x in a.residentlar.split(",") if x.strip()]
    belge, _ = belge_uret(a.ctx)
    satirlar = []

    for res in residentlar:
        birim = f"prefill-r{res}"
        print(f"\n>> resident={res} mod={a.mod} ctx={a.ctx} belge={len(belge)} karakter")
        try:
            sunucu_baslat(a.mod, a.ctx, a.port, birim, res,
                          {"B": a.b, "UB": res if a.ublar else 512})
            yukleme = health_bekle(a.port, birim)
            print(f"   sunucu hazir ({yukleme:.0f}s), prefill basliyor...")
            r = prefill_olc(a.port, belge)
        except SystemExit as e:
            print(f"   ATLANDI: {e}")
            subprocess.run(["systemctl", "--user", "stop", birim], capture_output=True)
            satirlar.append({"resident": res, "hata": str(e)[:200]})
            continue
        finally:
            subprocess.run(["systemctl", "--user", "stop", birim], capture_output=True)

        t = r["timings"]
        kayit = {
            "resident": res,
            "prompt_n": t.get("prompt_n"),
            "prompt_ms": t.get("prompt_ms"),
            "prompt_tps": t.get("prompt_per_second"),
            "duvar_s": r["duvar_s"],
        }
        satirlar.append(kayit)
        print(f"   prompt {kayit['prompt_n']} token, "
              f"{kayit['prompt_ms'] / 1000:.1f}s, "
              f"{kayit['prompt_tps']:.1f} t/s")

    os.makedirs(CIKTI, exist_ok=True)
    yol = os.path.join(CIKTI, f"prefill_sikistirma_{a.mod}.json")
    with open(yol, "w") as f:
        json.dump(satirlar, f, ensure_ascii=False, indent=1)

    print(f"\n{'resident':>9s} {'token':>7s} {'sure':>8s} {'prefill t/s':>12s}")
    for s in satirlar:
        if "hata" in s:
            print(f"{s['resident']:>9d} {'-':>7s} {'-':>8s} HATA: {s['hata'][:60]}")
        else:
            print(f"{s['resident']:>9d} {s['prompt_n']:>7d} {s['prompt_ms'] / 1000:>7.1f}s "
                  f"{s['prompt_tps']:>12.1f}")
    print(f"\n-> {yol}")


if __name__ == "__main__":
    main()

def _chat(port: int, mesajlar: list, max_token: int) -> tuple:
    govde = {"model": "charkv", "messages": mesajlar, "temperature": 0.0,
             "max_tokens": max_token, "cache_prompt": False, "stream": False}
    istek = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(govde).encode(),
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(istek, timeout=900) as c:
        y = json.loads(c.read())
    return y, time.time() - t0


def hiz_olc(port: int, belge: str, soru: str, max_token: int = 64) -> dict:
    """Tek chat istegi; prefill ve decode'u llama-server timings'inden okur."""
    sistem = {"role": "system",
              "content": "You are a lookup tool. Reply with the exact access code only."}
    y, sure = _chat(port, [sistem, {"role": "user",
                                    "content": f"DOCUMENT:\n{belge}\n\nQUESTION: {soru}"}],
                    max_token)
    t = y.get("timings") or {}
    u = y.get("usage") or {}
    prefill = t.get("prompt_per_second") or ((u.get("prompt_tokens") or 0) / max(sure, 1e-6))
    decode = t.get("predicted_per_second") or 0.0
    return {"prefill_tps": round(prefill, 1), "decode_tps": round(decode, 1),
            "prompt_token": u.get("prompt_tokens") or t.get("prompt_n"),
            "cevap_token": u.get("completion_tokens") or t.get("predicted_n")}
