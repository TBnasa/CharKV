#!/usr/bin/env python3
"""CharKV: iki grup kafa (retrieval + local-only) kontagini llama.cpp'ye baglar.

Cekirdek yetenekleri (oasiskv_ggml.h -> OasisGgmlConfig):
  layer_retrieval_head_masks  -> her katman icin retrieval kafa bitmasi
  local_only_window           -> local-only kafalarin token ringi
C++ katmaninda VAR ve birim testleri geciyor, ama:
  - C API struct'i (ggml_oasiskv_config) bu iki alani tasimiyordu,
  - llama.cpp uygulama katmani (llama-kv-cache) bunlari doldurmuyordu.
Sonuc: tum KV kafalari ayni pencereyi goruyordu; ozellik olu koddu.

Bu yama zinciri tamamlar (hepsi idempotent):
  include/llama.h              -> llama_context_params'a 2 alan
  src/llama-cparams.h          -> llama_oasiskv_params'a 2 alan
  src/llama-context.cpp        -> default params + params->cparams
  common/common.h              -> common_params'a 2 alan
  common/arg.cpp               -> --oasiskv-head-split / --oasiskv-local-window
  common/common.cpp            -> params -> llama_context_params
  ggml/include/ggml-oasiskv.h  -> ggml_oasiskv_config'e pointer + uzunluk
  ggml/src/ggml-cuda/oasiskv.cu-> to_cpp_config kopyalamasi
  src/llama-kv-cache.h         -> maskeyi tutan vector
  src/llama-kv-cache.cpp       -> cfg doldurma

Kullanim:
    python3 integrations/llamacpp/two_group_patch.py --src ~/Applications/basinkv-src/llvm-charKV
    python3 integrations/llamacpp/two_group_patch.py --src ... --revert
"""
from __future__ import annotations

import argparse
import pathlib
import sys

DUZENLEMELER = [
    # 1) genel API
    (
        "include/llama.h",
        "        float   oasiskv_beta;     // SphereIndex radius weight beta >= 0 (default: 0.10)\n",
        "        float   oasiskv_beta;     // SphereIndex radius weight beta >= 0 (default: 0.10)\n"
        "        int32_t oasiskv_retrieval_heads; // CharKV two-group: first N KV heads retrieval (0 = uniform)\n"
        "        int32_t oasiskv_local_window;    // CharKV two-group: token ring for local-only heads (0 = 256)\n",
    ),
    # 2) ic parametre struct'i
    (
        "src/llama-cparams.h",
        "    float   sphere_beta     = 0.10f; // SphereIndex radius weight beta >= 0\n};",
        "    float   sphere_beta     = 0.10f; // SphereIndex radius weight beta >= 0\n"
        "    // CharKV two-group head-aware windows\n"
        "    int32_t retrieval_heads = 0;     // 0 = uniform; N>0 = ilk N KV kafa retrieval grubu\n"
        "    int32_t local_window    = 0;     // local-only kafalarin token ringi (0 = 256)\n};",
    ),
    # 3) default params
    (
        "src/llama-context.cpp",
        "        /*.oasiskv_beta                =*/ 0.10f,\n",
        "        /*.oasiskv_beta                =*/ 0.10f,\n"
        "        /*.oasiskv_retrieval_heads     =*/ 0,\n"
        "        /*.oasiskv_local_window        =*/ 0,\n",
    ),
    # 4) params -> ic cparams
    (
        "src/llama-context.cpp",
        "    cparams.oasiskv.sphere_beta     = params.oasiskv_beta;\n",
        "    cparams.oasiskv.sphere_beta     = params.oasiskv_beta;\n"
        "    cparams.oasiskv.retrieval_heads = params.oasiskv_retrieval_heads; // CharKV two-group\n"
        "    cparams.oasiskv.local_window    = params.oasiskv_local_window;    // CharKV two-group\n",
    ),
    # 5) CLI alanlari
    (
        "common/common.h",
        "    float                oasiskv_beta          = 0.10f;\n",
        "    float                oasiskv_beta          = 0.10f;\n"
        "    int32_t              oasiskv_retrieval_heads = 0; // CharKV two-group\n"
        "    int32_t              oasiskv_local_window    = 0; // CharKV two-group\n",
    ),
    # 6) CLI argumanlari
    (
        "common/arg.cpp",
        '    ).set_env("LLAMA_ARG_OASISKV_RESIDENT"));\n',
        '    ).set_env("LLAMA_ARG_OASISKV_RESIDENT"));\n'
        "    add_opt(common_arg(\n"
        '        {"--oasiskv-head-split"}, "N",\n'
        '        "CharKV: ilk N KV kafayi retrieval grubuna al, kalanlari local-only yap (0 = kapali). '
        'Ayni VRAM\'de retrieval kafalara daha genis pencere verir.",\n'
        "        [](common_params & params, int value) {\n"
        "            params.oasiskv_retrieval_heads = value;\n"
        "        }\n"
        '    ).set_env("LLAMA_ARG_OASISKV_HEAD_SPLIT"));\n'
        "    add_opt(common_arg(\n"
        '        {"--oasiskv-local-window"}, "N",\n'
        '        "CharKV: local-only KV kafalarin token ringi (blok boyunun kati, varsayilan 256)",\n'
        "        [](common_params & params, int value) {\n"
        "            params.oasiskv_local_window = value;\n"
        "        }\n"
        '    ).set_env("LLAMA_ARG_OASISKV_LOCAL_WINDOW"));\n',
    ),
    # 7) CLI -> llama_context_params
    (
        "common/common.cpp",
        "    cparams.oasiskv_beta      = params.oasiskv_beta;\n",
        "    cparams.oasiskv_beta      = params.oasiskv_beta;\n"
        "    cparams.oasiskv_retrieval_heads = params.oasiskv_retrieval_heads; // CharKV two-group\n"
        "    cparams.oasiskv_local_window    = params.oasiskv_local_window;    // CharKV two-group\n",
    ),
    # 8) C API struct'i
    (
        "ggml/include/ggml-oasiskv.h",
        "    int32_t         n_layer_kv_source;\n};",
        "    int32_t         n_layer_kv_source;\n"
        "    // CharKV two-group: optional length n_full_layers bitmasks; NULL => all KV heads retrieval\n"
        "    const uint64_t * layer_retrieval_head_masks;\n"
        "    int32_t          n_layer_retrieval_head_masks;\n"
        "    int32_t          local_only_window;  // token ring for local-only heads (0 = local_blocks * block_size)\n};",
    ),
    # 9) C -> C++ kopyalama
    (
        "ggml/src/ggml-cuda/oasiskv.cu",
        "    if (c.layer_kv_source != nullptr && c.n_layer_kv_source > 0) {\n"
        "        cfg.layer_kv_source.assign(c.layer_kv_source, c.layer_kv_source + c.n_layer_kv_source);\n"
        "    }\n",
        "    if (c.layer_kv_source != nullptr && c.n_layer_kv_source > 0) {\n"
        "        cfg.layer_kv_source.assign(c.layer_kv_source, c.layer_kv_source + c.n_layer_kv_source);\n"
        "    }\n"
        "    // CharKV two-group\n"
        "    if (c.layer_retrieval_head_masks != nullptr && c.n_layer_retrieval_head_masks > 0) {\n"
        "        cfg.layer_retrieval_head_masks.assign(c.layer_retrieval_head_masks,\n"
        "                                              c.layer_retrieval_head_masks + c.n_layer_retrieval_head_masks);\n"
        "    }\n"
        "    cfg.local_only_window = c.local_only_window;\n",
    ),
    # 10) maskeyi tutan depolama (cfg sadece pointer tasiyor)
    (
        "src/llama-kv-cache.h",
        "        std::vector<int32_t>       layer_kv_source;\n",
        "        std::vector<int32_t>       layer_kv_source;\n"
        "        std::vector<uint64_t>      retrieval_masks; // CharKV two-group\n",
    ),
    # 11) cfg doldurma
    (
        "src/llama-kv-cache.cpp",
        "            g.api->estimate_footprint(&dp->cfg, &dp->footprint);\n",
        "            // CharKV two-group: cekirdegin bekledigi bitmask + local ring penceresi\n"
        "            if (oasiskv.retrieval_heads > 0) {\n"
        "                if (oasiskv.retrieval_heads >= g.n_head_kv) {\n"
        '                    throw std::runtime_error(format("OasisKV --oasiskv-head-split %d gecersiz: '
        'n_head_kv=%d (hepsi local-only olamaz)", oasiskv.retrieval_heads, g.n_head_kv));\n'
        "                }\n"
        "                const uint64_t mask = (oasiskv.retrieval_heads >= 64)\n"
        "                    ? ~0ULL\n"
        "                    : ((1ULL << oasiskv.retrieval_heads) - 1ULL);\n"
        "                dp->retrieval_masks.assign((size_t) dp->cfg.n_full_layers, mask);\n"
        "                dp->cfg.layer_retrieval_head_masks = dp->retrieval_masks.data();\n"
        "                dp->cfg.n_layer_retrieval_head_masks = (int32_t) dp->retrieval_masks.size();\n"
        "                int32_t lw = oasiskv.local_window > 0 ? oasiskv.local_window : 256;\n"
        "                if ((lw % B) != 0 || lw <= 0) {\n"
        '                    throw std::runtime_error(format("OasisKV --oasiskv-local-window %d gecersiz: '
        'blok boyu %d\'nin kati olmali", lw, B));\n'
        "                }\n"
        "                dp->cfg.local_only_window = lw;\n"
        '                LLAMA_LOG_INFO("%s: CharKV two-group | %d/%d kafa retrieval, '
        'retrieval pencere %d token, local pencere %d token\\n",\n'
        "                        __func__, oasiskv.retrieval_heads, g.n_head_kv,\n"
        "                        dp->cfg.local_blocks * dp->cfg.block_size, lw);\n"
        "            }\n"
        "            g.api->estimate_footprint(&dp->cfg, &dp->footprint);\n",
    ),
]


def geri_al(src: pathlib.Path) -> int:
    kalan = 0
    for rel, eski, yeni in DUZENLEMELER:
        p = src / rel
        if not p.exists():
            print(f"yok atlandi: {rel}")
            continue
        t = p.read_text(encoding="utf-8")
        if yeni in t:
            p.write_text(t.replace(yeni, eski), encoding="utf-8")
            print(f"geri alindi: {rel}")
        else:
            kalan += 1
            print(f"yama izi yok: {rel}")
    return 0 if kalan == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--revert", action="store_true")
    a = ap.parse_args()
    src = pathlib.Path(a.src).expanduser().resolve()
    if not (src / "src" / "llama-cparams.h").exists():
        print(f"HATA: llama.cpp agaci degil: {src}")
        return 1
    if a.revert:
        return geri_al(src)

    hata = 0
    for rel, eski, yeni in DUZENLEMELER:
        p = src / rel
        if not p.exists():
            print(f"HATA yok: {rel}")
            hata += 1
            continue
        t = p.read_text(encoding="utf-8")
        if yeni in t:
            print(f"zaten yamali: {rel}")
            continue
        n = t.count(eski)
        if n != 1:
            print(f"HATA capa {n} kez geciyor: {rel}")
            hata += 1
            continue
        p.write_text(t.replace(eski, yeni, 1), encoding="utf-8")
        print(f"yamalandi: {rel}")

    print("\nsonuc:", "HATA VAR" if hata else "tamam")
    return 1 if hata else 0


if __name__ == "__main__":
    sys.exit(main())