#!/usr/bin/env python3
"""analisis.py: tablas, figuras y costos.xlsx a partir de los logs crudos.

Lee logs/metricas.jsonl (verifica la cadena de hashes), logs/raw/*/ y logs/red/,
y escribe:
  resultados/tabla_resumen.{csv,md}, resultados/*.json
  informe/figuras/*.png
  costos.xlsx (con fórmulas de Excel vivas)
Uso: python codigo/analisis.py
"""
import csv
import glob
import json
import os
import re
import statistics as st
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LOGS = os.path.join(ROOT, "logs")
RES = os.path.join(ROOT, "resultados")
FIG = os.path.join(ROOT, "informe", "figuras")
os.makedirs(RES, exist_ok=True)
os.makedirs(FIG, exist_ok=True)
sys.path.insert(0, HERE)
from collect import verify_chain  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 150,
                     "axes.spines.top": False, "axes.spines.right": False})
COL = {"A": "#2b6cb0", "B": "#c05621"}
CFG_ORDER = ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8"]

# ----------------------------------------------------------------------------- supuestos de costo
TRM = 3326.96  # COP/USD, TRM 19-nov-2026 (Superfinanciera vía Noticias RCN)
H_DIA, DIAS = 8, 250
TARIFA = 800  # COP/kWh
INTERNET_MES = 120_000
MANT = 0.05
VIDA_UTIL = 5
DEMANDA = 500 * 300 * 250  # tokens/año = 37,5 M
CAPEX_ITEMS = [  # (ítem, cantidad, unitario, fuente)
    ("Master: Ryzen 7, 32 GB DDR5, 1 TB NVMe, RTX 3060", 1, 4_500_000,
     "BOM de referencia del examen (Anexo C). Control: RTX 3060 12 GB MSI Ventus a 1 999 999 COP, Mercado Libre CO, 25-nov-2026"),
    ("Worker: i5-4590, 16 GB DDR3, 512 GB SSD, GTX 1050 Ti", 3, 1_600_000,
     "BOM de referencia (Anexo C); no se hallaron cotizaciones locales de equipos usados equivalentes (búsqueda 25-nov-2026)"),
    ("Switch Gigabit 8 puertos", 1, 150_000, "BOM de referencia (Anexo C); sin precio COP verificable en línea"),
    ("Cableado Cat6 + patch panel", 1, 120_000, "BOM de referencia (Anexo C)"),
    ("UPS 1000 VA (Forza NT-1011, 500 W)", 1, 399_900,
     "Ktronix.com, https://www.ktronix.com/ups-interactiva-forza-1000va-500w-6-salidas-nt-1011/p/798302107694, 25-nov-2026"),
    ("Mano de obra / ensamble", 1, 800_000, "BOM de referencia (Anexo C)"),
]
W_MASTER, W_WORKER = 285, 155  # W nominales; 285 + 3x155 = 750 W (Anexo C)
# Opción B: servidor GPU único (estimado por roofline)
GPU_CAPEX = [
    ("Equipo base (master sin RTX 3060)", 1, 4_500_000 - 1_999_999, "BOM master − precio RTX 3060 cotizado"),
    ("RTX 4090 24 GB", 1, 7_800_000, "Stack PC, https://www.stackpc.com.co/productos/nvidia-rtx-4090-24gb, 25-nov-2026"),
    ("UPS 1000 VA (Forza NT-1011)", 1, 399_900, "Ktronix, 25-nov-2026"),
    ("Mano de obra / instalación", 1, 400_000, "Supuesto: 50 % de la del clúster (un solo equipo)"),
]
GPU_W = 600
GPU_BW = 1008e9  # B/s, RTX 4090 (ficha NVIDIA)
GPU_ETA = 0.70
APIS = [  # proveedor, USD/1M in, USD/1M out, fuente
    ("DeepSeek V4 Flash", 0.30, 1.20, "benchlm.ai/deepseek/api-pricing y nxcode.io (tarifa pico), consultado 25-nov-2026"),
    ("OpenAI GPT-5 mini", 0.25, 2.00, "silicondata.com/use-cases/openai-api-pricing-per-1m-tokens, consultado 25-nov-2026"),
    ("Anthropic Claude Haiku 4.5", 1.00, 5.00, "platform.claude.com (vía pricepertoken.com), consultado 25-nov-2026"),
]


# ----------------------------------------------------------------------------- roofline
def roofline_params():
    mb = [json.loads(l) for l in open(os.path.join(LOGS, "roofline", "membench.jsonl"), encoding="utf-8") if l.strip()]
    r6 = next(m for m in mb if m["hilos"] == 6)
    return {"bw": r6["bw_lectura_GBs"] * 1e9, "peak": r6["pico_fp32_GFLOPs"] * 1e9, "tabla": mb}


W_BYTES = 3_616_088_480 - 315.30 * 2**20  # bytes leídos por token: todo el GGUF menos token_embd (solo se lee 1 fila)
N_PARAMS = 3.40e9
KV_TOKEN = {"f16": 36864, "q8_0": 36864 * 1.0625 / 2}


def techo(ctx, kv, rp, B=1):
    return min(rp["bw"] / (W_BYTES + B * KV_TOKEN[kv] * ctx), rp["peak"] / (2 * N_PARAMS))


def capex_cluster(workers=3):
    tot = 0
    for name, q, u, _ in CAPEX_ITEMS:
        if name.startswith("Worker"):
            q = workers
        tot += q * u
    return tot


def watts(workers=3):
    return W_MASTER + workers * W_WORKER


def opex(capex, w, tarifa=TARIFA):
    return w * H_DIA * DIAS * tarifa / 1000 + INTERNET_MES * 12 + MANT * capex


def tco(capex, w, tarifa=TARIFA):
    return capex + 3 * opex(capex, w, tarifa)


def tokens_anio(tps, util):
    return tps * 3600 * H_DIA * DIAS * util


def cop_1m(tco3, tok_anio):
    return tco3 / (3 * tok_anio / 1e6)


def api_cop_1m(pin, pout):
    # carga 1:1 (300 in / 300 out): por cada millón de tokens generados se pagan 1M in + 1M out
    return (pin + pout) * TRM


# ----------------------------------------------------------------------------- datos
def load_records():
    path = os.path.join(LOGS, "metricas.jsonl")
    ok, n, msg = verify_chain(path)
    print(f"cadena de hashes metricas.jsonl: {ok} ({n} registros, {msg})")
    recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    return recs, {"ok": ok, "registros": n, "detalle": msg}


def med_iqr(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None
    q = np.percentile(xs, [25, 50, 75])
    return float(q[1]), float(q[2] - q[0])


def parse_buffers(label):
    p = os.path.join(LOGS, "raw", f"llama-server_{label}.log")
    out = {}
    if not os.path.exists(p):
        return out
    txt = open(p, encoding="utf-8", errors="replace").read()
    pat = re.compile(r"(load_tensors|llama_kv_cache|sched_reserve):\s+(?:RPC0\[(worker-\d):50052\]|(CPU)(?:_Mapped)?)\s+"
                     r"(model|KV|compute|output) buffer size =\s+([\d.]+) MiB")
    for m in pat.finditer(txt):
        node = m[2] or "master"
        kind = {"model": "pesos", "KV": "kv", "compute": "computo", "output": "computo"}[m[4]]
        out.setdefault(node, {}).setdefault(kind, 0.0)
        out[node][kind] += float(m[5])
    return out


def main():
    recs, chain = load_records()
    conf = json.load(open(os.path.join(HERE, "config.json"), encoding="utf-8"))["configuraciones"]
    meas = [r for r in recs if r.get("tipo") == "medida" and "metricas" in r]
    warm = {r["label"].rsplit("-", 1)[0]: r for r in recs if r.get("tipo") == "calentamiento" and "metricas" in r}
    loads = {r["label"]: r for r in recs if r.get("tipo") == "carga"}
    fails = [r for r in recs if r.get("tipo", "").startswith("fallo")]

    groups = {}
    for r in meas:
        groups.setdefault((r["configuracion"], r["escenario"]), []).append(r)
    cases = sorted(groups, key=lambda k: (CFG_ORDER.index(k[0]) if k[0] in CFG_ORDER else 99, k[1]))

    rp = roofline_params()
    rows = []
    for (cid, sc) in cases:
        g = groups[(cid, sc)]
        cfg = conf.get(cid, g[0].get("config", {}))
        M = lambda key: med_iqr([x["metricas"].get(key) for x in g])  # noqa: E731
        ttft, ttft_i = M("ttft_s")
        pp, pp_i = M("prompt_eval_tok_s")
        gen, gen_i = M("gen_tok_s")
        tpot, tpot_i = M("tpot_ms")
        tot, _ = M("tiempo_total_s")
        byt, _ = med_iqr([x["metricas"]["bytes_red_total"] for x in g])
        drops, _ = med_iqr([x["metricas"]["paquetes_perdidos"] for x in g])
        retr, _ = med_iqr([sum(v["tcp_retrans"] for v in x["red_nodos"].values()) for x in g])
        ram = {}
        for x in g:
            for n, v in x.get("memoria_nodos", {}).items():
                ram[n] = max(ram.get(n, 0), v["mem_pico_bytes"])
        anon = {}
        for x in g:
            for n, v in x.get("memoria_nodos", {}).items():
                anon[n] = max(anon.get(n, 0), v["anon_pico_bytes"])
        workers = cfg.get("workers", 3)
        slo = (ttft is not None and ttft <= 6.0) and (tpot is not None and tpot <= 150)
        capex = capex_cluster(workers)
        t3 = tco(capex, watts(workers))
        row = {
            "config": cid, "escenario": sc, "workers": workers, "ctx": cfg.get("ctx"), "split": cfg.get("tensor_split"),
            "kv": cfg.get("kv"), "n": len(g),
            "ttft_s": ttft, "ttft_iqr": ttft_i, "pp_tok_s": pp, "pp_iqr": pp_i, "gen_tok_s": gen, "gen_iqr": gen_i,
            "tpot_ms": tpot, "tpot_iqr": tpot_i, "total_s": tot,
            "bytes_red_MB": byt / 1e6 if byt is not None else None, "drops": drops, "tcp_retrans": retr,
            "ram_pico_workers_MiB": max((v for n, v in anon.items() if n != "master"), default=0) / 2**20,
            "ram_master_anon_MiB": anon.get("master", 0) / 2**20,
            "ram_pico_por_nodo_MiB": {n: round(v / 2**20, 1) for n, v in ram.items()},
            "anon_pico_por_nodo_MiB": {n: round(v / 2**20, 1) for n, v in anon.items()},
            "vram": "n/a (sin GPU)",
            "slo": "sí" if slo else "no",
            "t_carga_s": loads.get(f"{cid}-{sc}", {}).get("metricas", {}).get("t_cold_start_s"),
            "ttft_cold_s": warm.get(f"{cid}-{sc}", {}).get("metricas", {}).get("ttft_s"),
            "capex": capex, "tco3": t3,
            "cop_1m_100": cop_1m(t3, tokens_anio(gen, 1.0)),
            "cop_1m_50": cop_1m(t3, tokens_anio(gen, 0.5)),
            "cop_1m_25": cop_1m(t3, tokens_anio(gen, 0.25)),
            "cop_1m_demanda": t3 / (3 * DEMANDA / 1e6),
            "capacidad_tok_anio": tokens_anio(gen, 1.0),
            "techo_tok_s": techo(cfg.get("ctx", 4096), cfg.get("kv", "f16"), rp),
        }
        row["eta"] = gen / row["techo_tok_s"]
        row["bonus_rend"] = 5 * min(max((row["eta"] - 0.30) / 0.40, 0), 1)
        rows.append(row)

    # --- tabla resumen
    keys = ["config", "escenario", "workers", "ctx", "split", "kv", "n", "ttft_s", "ttft_iqr", "pp_tok_s", "gen_tok_s",
            "gen_iqr", "tpot_ms", "tpot_iqr", "total_s", "bytes_red_MB", "drops", "tcp_retrans", "ram_pico_workers_MiB",
            "ram_master_anon_MiB", "slo", "t_carga_s", "ttft_cold_s", "capex", "tco3", "cop_1m_100", "cop_1m_50",
            "cop_1m_25", "capacidad_tok_anio", "techo_tok_s", "eta"]
    with open(os.path.join(RES, "tabla_resumen.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for r in rows:
            w.writerow([r[k] for k in keys])
    json.dump({"filas": rows, "roofline": {"bw": rp["bw"], "peak": rp["peak"], "W_bytes": W_BYTES, "membench": rp["tabla"]}, "cadena": chain, "fallos": [{k: f.get(k) for k in ("label", "tipo", "estado_nodos")} for f in fails]},
              open(os.path.join(RES, "resumen.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=str)
    fmt = lambda v, d=2: "—" if v is None else (f"{v:,.{d}f}".replace(",", " "))  # noqa: E731
    md = ["| Config | Esc. | TTFT s (IQR) | Prefill tok/s | Gen tok/s (IQR) | TPOT ms | RAM pico worker MiB | VRAM | Red MB/req | Drops | SLO |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['config']} | {r['escenario']} | {fmt(r['ttft_s'])} ({fmt(r['ttft_iqr'])}) | {fmt(r['pp_tok_s'],1)} | "
                  f"{fmt(r['gen_tok_s'])} ({fmt(r['gen_iqr'])}) | {fmt(r['tpot_ms'],1)} | {fmt(r['ram_pico_workers_MiB'],0)} | n/a | "
                  f"{fmt(r['bytes_red_MB'],1)} | {fmt(r['drops'],0)} | {r['slo']} |")
    open(os.path.join(RES, "tabla_resumen.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))

    figures(rows, groups, conf)
    red = red_summary()
    costs = build_xlsx(rows, red)
    json.dump({"red": red, "costos": costs}, open(os.path.join(RES, "red_costos.json"), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False, default=str)


# ----------------------------------------------------------------------------- red
def red_summary():
    out = {}
    for sc in ("A", "B"):
        d = {}
        p = os.path.join(LOGS, "red", f"ping_{sc}.txt")
        if os.path.exists(p):
            txt = open(p, encoding="utf-8").read()
            m = re.search(r"(\d+) packets transmitted, (\d+) received, ([\d.]+)% packet loss", txt)
            m2 = re.search(r"= ([\d.]+)/([\d.]+)/([\d.]+)/([\d.]+) ms", txt)
            if m and m2:
                d.update(ping_tx=int(m[1]), ping_rx=int(m[2]), perdida_pct=float(m[3]), rtt_min=float(m2[1]),
                         rtt_avg=float(m2[2]), rtt_max=float(m2[3]), rtt_mdev=float(m2[4]))
        for suf, key in (("", "iperf"), ("_reverso", "iperf_rev")):
            p = os.path.join(LOGS, "red", f"iperf3_{sc}{suf}.json")
            if os.path.exists(p):
                e = json.load(open(p, encoding="utf-8"))["end"]
                d[key] = {"enviado_Mbps": e["sum_sent"]["bits_per_second"] / 1e6,
                          "recibido_Mbps": e["sum_received"]["bits_per_second"] / 1e6,
                          "retransmisiones": e["sum_sent"].get("retransmits")}
        out[sc] = d
    return out


# ----------------------------------------------------------------------------- figuras
def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name), bbox_inches="tight")
    plt.close(fig)


def topology(label, rows):
    """F1: topología con IPs, roles, shards (del log de llama.cpp) y flujo por token."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    buf = parse_buffers(label)
    r = next((x for x in rows if f"{x['config']}-{x['escenario']}" == label), None)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")

    def box(x, y, w, h, title, lines, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=color, ec="#1a365d", lw=1))
        ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top", fontsize=8.5, weight="bold")
        ax.text(x + w / 2, y + h - 0.55, "\n".join(lines), ha="center", va="top", fontsize=7)

    m = buf.get("master", {})
    box(3.6, 4.0, 2.8, 1.8, "master · 10.0.50.11", ["llama-server :8080 (HTTP + coordinador)", "límite 3 GiB · 6 hilos",
        f"pesos (mmap): {m.get('pesos', 0):.0f} MiB" + (" (embd + output)" if m.get("pesos", 0) > 500 else " (token_embd)"), "muestreo de logits"], "#ebf4ff")
    ax.add_patch(FancyBboxPatch((4.3, 2.75), 1.4, 0.55, boxstyle="round,pad=0.05", fc="#fefcbf", ec="#975a16"))
    ax.text(5.0, 3.02, "switch / bridge\n1 Gbps (A) · 100 Mbps (B)", ha="center", va="center", fontsize=6.5)
    xs = [0.3, 3.6, 6.9]
    workers = [k for k in ("worker-1", "worker-2", "worker-3") if k in buf]
    for i, w in enumerate(("worker-1", "worker-2", "worker-3")):
        b = buf.get(w, {})
        used = w in workers
        lines = [f"rpc-server :50052 · 2 GiB", f"pesos {b.get('pesos', 0):.0f} MiB · KV {b.get('kv', 0):.0f} MiB",
                 f"cómputo {b.get('computo', 0):.0f} MiB"] if used else ["(no usado en esta config.)"]
        box(xs[i], 0.3, 2.8, 1.6, f"{w} · 10.0.50.{12 + i}", lines, "#f0fff4" if used else "#f7fafc")
        if used:
            ax.add_patch(FancyArrowPatch((5.0, 2.75), (xs[i] + 1.4, 1.95), arrowstyle="<|-|>", mutation_scale=9, color="#2b6cb0", lw=1))
    ax.add_patch(FancyArrowPatch((5.0, 4.0), (5.0, 3.3), arrowstyle="<|-|>", mutation_scale=9, color="#2b6cb0", lw=1.5))
    salida_en_master = m.get("pesos", 0) > 500
    if salida_en_master:
        flujo = ("Por token (decode):\n① master → w1: embedding (8 KB)\n② w1 → w2 → w3: activaciones\n    (relevo vía master, 8 KB/salto)\n"
                 "③ w3 → master: estado oculto 8 KB\n④ master calcula output.weight\n    (logits locales: no cruzan la red)")
        ec, fc = "#276749", "#f0fff4"
    else:
        flujo = ("Por token (decode):\n① master → w1: embedding (8 KB)\n② w1 → w2 → w3: activaciones\n    (relevo vía master, 8 KB/salto)\n"
                 "③ w3 → master: logits\n    151 936 × 4 B ≈ 608 KB  ← cuello\n    de botella en el escenario B")
        ec, fc = "#c53030", "#fff5f5"
    ax.text(8.6, 4.9, flujo, fontsize=6.8, va="top", ha="center", bbox=dict(fc=fc, ec=ec))
    ax.text(1.7, 4.9, "Pipeline parallelism (por capas)\nEtapas secuenciales: con batch 1\nsolo un nodo calcula a la vez", fontsize=6.8,
            va="top", ha="center", bbox=dict(fc="#f7fafc", ec="#a0aec0"))
    ttl = f"Topología {label}" + (f" · {r['gen_tok_s']:.1f} tok/s, TTFT {r['ttft_s']:.1f} s" if r else "")
    ax.set_title(ttl, fontsize=9)
    save(fig, f"f1_topologia_{label}.png")


def figures(rows, groups, conf):
    cfgs = [c for c in CFG_ORDER if any(r["config"] == c for r in rows)]
    R = {(r["config"], r["escenario"]): r for r in rows}
    for lab in ("C2-A",):
        if lab.split("-")[0] in cfgs:
            topology(lab, rows)

    # F2: barras A vs B (sin C6, el anti-patrón, que aplastaría la escala; sus valores están en la Tabla 5.1)
    cf = [c for c in cfgs if c != "C6"]
    fig, ax = plt.subplots(1, 3, figsize=(10, 2.9))
    x = np.arange(len(cf))
    specs = [("ttft_s", "ttft_iqr", "TTFT (s) · menor es mejor", 6.0, "SLO ≤ 6 s"),
             ("gen_tok_s", "gen_iqr", "Generación (tok/s) · mayor es mejor", 6.7, "SLO ≥ 6,7"),
             ("tpot_ms", "tpot_iqr", "TPOT (ms) · menor es mejor", 150, "SLO ≤ 150 ms")]
    for j, (key, iq, lab, lim, txt) in enumerate(specs):
        for k, sc in enumerate("AB"):
            v = [R[(c, sc)][key] for c in cf]
            e = [R[(c, sc)][iq] for c in cf]
            ax[j].bar(x + (k - 0.5) * 0.38, v, 0.38, yerr=e, capsize=2, color=COL[sc],
                      label=("Red A (1 Gbps, 0,5 ms)" if sc == "A" else "Red B (100 Mbps, 2 ms, 0,1 % pérdida)"))
        ax[j].axhline(lim, color="k", ls="--", lw=0.9)
        ax[j].annotate(txt, (len(cf) - 0.5, lim), xytext=(0, 3), textcoords="offset points", ha="right", fontsize=7,
                       bbox=dict(fc="white", ec="none", pad=0.5))
        ax[j].set_xticks(x, cf)
        ax[j].set_title(lab, fontsize=8.5)
    ax[0].set_ylim(0, 9)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, 1.07))
    save(fig, "f2_barras_A_vs_B.png")

    # F3: serie temporal (C2 r1 A vs B; o la primera config disponible)
    ref = next((c for c in ("C2", "C1") + tuple(cfgs) if (c, "A") in groups and (c, "B") in groups), None)
    if ref:
        fig, ax = plt.subplots(1, 2, figsize=(10, 3))
        for sc in "AB":
            r = sorted(groups[(ref, sc)], key=lambda z: z["repeticion"])[0]
            t = np.array(r["serie_tokens_s"])
            if len(t) > 10:
                win = 10
                rate = win / (t[win:] - t[:-win])
                ax[0].plot(t[win:], rate, color=COL[sc], lw=1, label=f"{sc} (TTFT {r['metricas']['ttft_s']:.1f} s)")
            s = np.array(r["serie_red_master"], dtype=float)
            if len(s) > 2:
                ax[1].plot(s[:, 0], (s[:, 1] - s[0, 1]) / 1e6, color=COL[sc], lw=1.2, label=f"{ref}-{sc} (logits en la red)")
            if (ref2 := "C8") and (ref2, sc) in groups:
                r2 = sorted(groups[(ref2, sc)], key=lambda z: z["repeticion"])[0]
                s2 = np.array(r2["serie_red_master"], dtype=float)
                ax[1].plot(s2[:, 0], (s2[:, 1] - s2[0, 1]) / 1e6, color=COL[sc], lw=1.2, ls="--", label=f"C8-{sc} (logits locales)")
        ax[0].set(title=f"Tokens/s durante una generación ({ref}, ventana 10 tokens)", xlabel="t desde el POST (s)", ylabel="tok/s")
        ax[1].set(title="Bytes recibidos por el master (acumulado)", xlabel="t desde el POST (s)", ylabel="MB")
        ax[0].legend(fontsize=7)
        ax[1].legend(fontsize=7)
        save(fig, "f3_serie_temporal.png")

    # F4: descomposición de memoria por nodo
    sel = [c for c in ("C2", "C5", "C8") if (c, "A") in R][:3] or cfgs[:2]
    fig, axs = plt.subplots(1, len(sel), figsize=(3.6 * len(sel), 3.2), squeeze=False)
    for ax, c in zip(axs[0], sel):
        buf = parse_buffers(f"{c}-A")
        anon = R[(c, "A")]["anon_pico_por_nodo_MiB"]
        nodes = ["master"] + [f"worker-{i}" for i in range(1, conf[c]["workers"] + 1)]
        lims = {"master": 3072, "worker-1": 2048, "worker-2": 2048, "worker-3": 2048}
        bottom = np.zeros(len(nodes))
        parts = {"pesos": [], "kv": [], "computo": [], "runtime": [], "libre": []}
        for n in nodes:
            b = buf.get(n, {})
            pes, kv, comp = b.get("pesos", 0), b.get("kv", 0), b.get("computo", 0)
            if n == "master":
                rt = anon.get(n, 0)  # embeddings en mmap (page cache) + anon del proceso
            else:
                rt = max(anon.get(n, 0) - pes - kv - comp, 0)
            parts["pesos"].append(pes)
            parts["kv"].append(kv)
            parts["computo"].append(comp)
            parts["runtime"].append(rt)
            parts["libre"].append(max(lims[n] - pes - kv - comp - rt, 0))
        colors = {"pesos": "#2b6cb0", "kv": "#dd6b20", "computo": "#38a169", "runtime": "#718096", "libre": "#e2e8f0"}
        for k, v in parts.items():
            ax.bar(nodes, v, bottom=bottom, color=colors[k], label=k, edgecolor="white", lw=0.5)
            bottom += np.array(v)
        ax.set_title(f"{c} (escenario A)")
        ax.set_ylabel("MiB")
        ax.tick_params(axis="x", labelsize=7)
    axs[0][0].legend(fontsize=7, loc="upper right")
    save(fig, "f4_memoria_por_nodo.png")

    # F5: Pareto. Con TCO fijo, COP/1M = TCO / (3·tok/s·3600·8·250): cada config cae sobre la curva de su número de nodos
    fig, ax = plt.subplots(figsize=(6.4, 3.7))
    xs = np.linspace(5.3, 11.4, 200)
    for w, ls in ((3, "-"), (2, "--")):
        t3 = tco(capex_cluster(w), watts(w))
        ax.plot(xs, [cop_1m(t3, tokens_anio(v, 1.0)) for v in xs], color="#a0aec0", ls=ls, lw=1.1,
                label=f"costo fijo: master + {w} workers (TCO {t3/1e6:.1f} M)")
    vis = [r for r in rows if r["config"] != "C6"]
    for r in vis:
        ax.scatter(r["gen_tok_s"], r["cop_1m_100"], color=COL[r["escenario"]],
                   marker="o" if r["slo"] == "sí" else "x", s=46, zorder=3)
    grupos = []
    for r in sorted(vis, key=lambda z: (z["escenario"], z["gen_tok_s"])):
        for g in grupos:
            if (g[0]["escenario"] == r["escenario"] and abs(g[0]["gen_tok_s"] - r["gen_tok_s"]) < 0.3
                    and abs(g[0]["cop_1m_100"] - r["cop_1m_100"]) < 4000):
                g.append(r)
                break
        else:
            grupos.append([r])
    for g in grupos:
        nm = "/".join(sorted(z["config"] for z in g)) + "-" + g[0]["escenario"]
        xm = np.mean([z["gen_tok_s"] for z in g])
        ym = np.mean([z["cop_1m_100"] for z in g])
        ax.annotate(nm, (xm, ym), xytext=(6, 4), textcoords="offset points", fontsize=7)
    best = min((r for r in rows if r["slo"] == "sí"), key=lambda r: r["cop_1m_100"])
    txt = f"ganadora {best['config']}-{best['escenario']}\n{best['gen_tok_s']:.2f} tok/s · {best['cop_1m_100']:,.0f} COP/1M".replace(",", " ")
    ax.annotate(txt, (best["gen_tok_s"], best["cop_1m_100"]), xytext=(-150, -2), textcoords="offset points", fontsize=7,
                arrowprops=dict(arrowstyle="->", lw=0.7), va="center")
    ax.scatter([], [], color=COL["A"], marker="o", label="red A, cumple SLO")
    ax.scatter([], [], color=COL["A"], marker="x", label="red A, no cumple")
    ax.scatter([], [], color=COL["B"], marker="x", label="red B, no cumple")
    ax.legend(fontsize=6.8, loc="upper right")
    ax.set(xlabel="Generación (tok/s, mediana de 3)", ylabel="COP por 1M tokens (100 % de la jornada)",
           title="Costo vs. rendimiento: abajo a la derecha es mejor")
    ax.set_ylim(60000, 200000)
    save(fig, "f5_pareto.png")

    # F6: cold vs. warm. Izq.: TTFT del primer request tras reiniciar vs. mediana warm (sobre la diagonal = sin diferencia).
    #     Der.: cold start de C5 calculado (disco NVMe + distribución RPC) vs. medido.
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.1), gridspec_kw={"width_ratios": [1, 1.25]})
    for r in rows:
        if r["config"] == "C6" or r["ttft_cold_s"] is None:
            continue
        ax[0].scatter(r["ttft_s"], r["ttft_cold_s"], color=COL[r["escenario"]], s=30, zorder=3)
    lim = (5, 8)
    ax[0].plot(lim, lim, "k--", lw=0.8)
    ax[0].text(7.0, 7.25, "cold = warm", rotation=35, fontsize=7)
    ax[0].scatter([], [], color=COL["A"], label="red A")
    ax[0].scatter([], [], color=COL["B"], label="red B")
    ax[0].legend(fontsize=7, loc="upper left")
    ax[0].set(xlim=lim, ylim=lim, xlabel="TTFT warm (s, mediana)", ylabel="TTFT 1.er request tras reinicio (s)",
              title="El TTFT es cómputo, no carga")
    red = red_summary()
    buf = parse_buffers("C5-A")
    shard = sum(v.get("pesos", 0) for n, v in buf.items() if n != "master") * 2**20
    disco = 3_616_088_480 / 3.5e9
    barras = []
    for sc in "AB":
        bw = red[sc]["iperf"]["recibido_Mbps"] * 1e6 / 8
        barras.append((f"Red {sc}\ncalculado", disco, shard / bw, None))
        barras.append((f"Red {sc}\nmedido", None, None, R[("C5", sc)]["t_carga_s"]))
    for i, (nm, d, n, m) in enumerate(barras):
        if m is None:
            ax[1].bar(i, d, color="#718096", label="lectura del disco (NVMe)" if i == 0 else None)
            ax[1].bar(i, n, bottom=d, color="#90cdf4", label="envío de pesos a los workers" if i == 0 else None)
            ax[1].text(i, d + n, f"{d+n:.0f} s", ha="center", va="bottom", fontsize=7)
        else:
            ax[1].bar(i, m, color="#2c5282", label="medido (hasta /health)" if i == 1 else None)
            ax[1].text(i, m, f"{m:.0f} s", ha="center", va="bottom", fontsize=7)
    ax[1].set_xticks(range(len(barras)), [b[0] for b in barras], fontsize=7)
    ax[1].set(ylabel="s", title="Cold start de C5: calculado vs. medido")
    ax[1].legend(fontsize=6.8, loc="upper left")
    save(fig, "f6_cold_warm.png")


# ----------------------------------------------------------------------------- costos.xlsx
def build_xlsx(rows, red):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    best = min((r for r in rows if r["slo"] == "sí"), key=lambda r: r["cop_1m_100"], default=None)
    ref = best or min(rows, key=lambda r: r["cop_1m_100"])
    wb = Workbook()
    H = Font(bold=True, color="FFFFFF")
    HF = PatternFill("solid", fgColor="2B4C7E")
    IN = PatternFill("solid", fgColor="FFF5D6")

    def header(ws, row, vals):
        for j, v in enumerate(vals, 1):
            c = ws.cell(row=row, column=j, value=v)
            c.font, c.fill = H, HF
            c.alignment = Alignment(wrap_text=True, vertical="center")

    def widths(ws, ws_w):
        for j, w in enumerate(ws_w, 1):
            ws.column_dimensions[get_column_letter(j)].width = w

    # --- Supuestos
    s = wb.active
    s.title = "Supuestos"
    sup = [("Tarifa energía (COP/kWh)", TARIFA), ("Internet (COP/mes)", INTERNET_MES), ("Horas/día", H_DIA),
           ("Días/año", DIAS), ("Mantenimiento (% CAPEX)", MANT), ("Vida útil (años)", VIDA_UTIL),
           ("TRM (COP/USD) 19-nov-2026", TRM), ("Demanda (tokens/año)", DEMANDA),
           (f"tok/s clúster medido ({ref['config']}-{ref['escenario']}, mediana)", round(ref["gen_tok_s"], 3)),
           ("W nominal master", W_MASTER), ("W nominal por worker", W_WORKER),
           ("Workers en la config. ganadora", ref["workers"]),
           ("tok/s GPU única (roofline: η·BW/bytes pesos)", round(GPU_ETA * GPU_BW / 3_616_088_480, 1)),
           ("W servidor GPU", GPU_W)]
    header(s, 1, ["Supuesto", "Valor", "Nota"])
    for i, (k, v) in enumerate(sup, 2):
        s.cell(row=i, column=1, value=k)
        c = s.cell(row=i, column=2, value=v)
        c.fill = IN
    s.cell(row=10, column=3, value="Medido: logs/metricas.jsonl (ver resultados/tabla_resumen.csv)")
    s.cell(row=14, column=3, value="Estimado (no medido): 0,70 × 1008 GB/s / 3,616 GB (Qwen2.5-3B Q8_0)")
    widths(s, [52, 18, 70])
    N = {k: f"Supuestos!$B${i}" for i, (k, _) in enumerate(sup, 2)}
    TAR, INT, HD, DA, MA, VU, TR, DEM, TPS, WM, WW, NW, TPSG, WG = [f"Supuestos!$B${i}" for i in range(2, 16)]

    # --- CAPEX
    c = wb.create_sheet("CAPEX")
    header(c, 1, ["Ítem", "Cantidad", "Precio unitario COP", "Total COP", "Fuente (tienda, URL, fecha)"])
    for i, (name, q, u, src) in enumerate(CAPEX_ITEMS, 2):
        c.cell(row=i, column=1, value=name)
        c.cell(row=i, column=2, value=(f"={NW}" if name.startswith("Worker") else q))
        c.cell(row=i, column=3, value=u).fill = IN
        c.cell(row=i, column=4, value=f"=B{i}*C{i}")
        c.cell(row=i, column=5, value=src)
    tr = len(CAPEX_ITEMS) + 2
    c.cell(row=tr, column=1, value="Total CAPEX").font = Font(bold=True)
    c.cell(row=tr, column=4, value=f"=SUM(D2:D{tr-1})").font = Font(bold=True)
    c.cell(row=tr + 2, column=1, value="Nota: Andina AI ya posee el hardware (costo hundido). Se valora a precio de mercado para comparar "
                                       "opciones; la inversión incremental real del clúster es UPS + mano de obra.")
    widths(c, [52, 10, 20, 16, 110])
    CAPEX = f"CAPEX!$D${tr}"

    # --- OPEX
    o = wb.create_sheet("OPEX")
    header(o, 1, ["Concepto", "Cálculo", "COP/año"])
    o.append(["Energía", "W × h/día × días/año × COP/kWh / 1000", f"=({WM}+{NW}*{WW})*{HD}*{DA}*{TAR}/1000"])
    o.append(["Internet", "COP/mes × 12", f"={INT}*12"])
    o.append(["Mantenimiento", "% × CAPEX", f"={MA}*{CAPEX}"])
    o.append(["Total OPEX (para TCO)", "", "=SUM(C2:C4)"])
    o.append(["Depreciación (informativa)", "CAPEX / vida útil", f"={CAPEX}/{VU}"])
    o.append(["Nota", "La depreciación no se suma al TCO: el CAPEX ya está contado una vez.", ""])
    widths(o, [30, 60, 18])
    OPEX = "OPEX!$C$5"

    # --- TCO y costo por token
    t = wb.create_sheet("TCO")
    header(t, 1, ["Utilización", "tok/s", "tokens/año", "TCO 3 años (COP)", "COP por 1M tokens"])
    t.cell(row=2, column=6, value="TCO(3a) = CAPEX + 3 × OPEX")
    for i, u in enumerate([0.25, 0.50, 1.00], 2):
        t.cell(row=i, column=1, value=u).number_format = "0%"
        t.cell(row=i, column=2, value=f"={TPS}")
        t.cell(row=i, column=3, value=f"=B{i}*3600*{HD}*{DA}*A{i}")
        t.cell(row=i, column=4, value=f"={CAPEX}+3*{OPEX}")
        t.cell(row=i, column=5, value=f"=D{i}/(3*C{i}/1000000)")
    t.cell(row=5, column=1, value="Demanda real")
    t.cell(row=5, column=3, value=f"={DEM}")
    t.cell(row=5, column=4, value=f"={CAPEX}+3*{OPEX}")
    t.cell(row=5, column=5, value="=D5/(3*C5/1000000)")
    t.cell(row=6, column=1, value="Utilización real (demanda / capacidad 100 %)")
    t.cell(row=6, column=5, value="=C5/C4").number_format = "0.0%"
    t.cell(row=8, column=1, value="Por configuración (100 % de la jornada; tok/s medido, mediana)")
    header(t, 9, ["Config", "Escenario", "Workers", "tok/s", "CAPEX", "TCO 3a", "COP/1M (100 %)", "COP/1M (50 %)", "COP/1M (25 %)", "SLO"])
    for i, r in enumerate(rows, 10):
        t.cell(row=i, column=1, value=r["config"])
        t.cell(row=i, column=2, value=r["escenario"])
        t.cell(row=i, column=3, value=r["workers"])
        t.cell(row=i, column=4, value=round(r["gen_tok_s"], 3))
        t.cell(row=i, column=5, value=f"={CAPEX}-({NW}-C{i})*CAPEX!$C$3")
        t.cell(row=i, column=6, value=f"=E{i}+3*(({WM}+C{i}*{WW})*{HD}*{DA}*{TAR}/1000+{INT}*12+{MA}*E{i})")
        for j, u in ((7, 1.0), (8, 0.5), (9, 0.25)):
            t.cell(row=i, column=j, value=f"=F{i}/(3*D{i}*3600*{HD}*{DA}*{u}/1000000)")
        t.cell(row=i, column=10, value=r["slo"])
    widths(t, [40, 12, 16, 20, 18, 18, 18, 16, 16, 8])

    # --- Comparación
    k = wb.create_sheet("Comparacion")
    header(k, 1, ["Opción", "CAPEX", "OPEX/año", "TCO 3 años", "tok/s", "COP/1M (demanda real)", "COP/1M (100 %)",
                  "Latencia (TTFT / TPOT)", "Privacidad", "Riesgo", "Fuente / método"])
    gpu_capex = sum(q * u for _, q, u, _ in GPU_CAPEX)
    k.append([f"A. Clúster 4 nodos (medido, {ref['config']}-{ref['escenario']})", f"={CAPEX}", f"={OPEX}", f"=B2+3*C2", f"={TPS}",
              f"=D2/(3*{DEM}/1000000)", f"=D2/(3*E2*3600*{HD}*{DA}/1000000)",
              f"{ref['ttft_s']:.2f} s / {ref['tpot_ms']:.0f} ms (medido)", "Sí",
              "Medio: 4 equipos viejos, punto único en el master; licencia Qwen 3B no comercial", "logs/metricas.jsonl"])
    k.append(["B. Servidor GPU único (RTX 4090 24 GB)", gpu_capex,
              f"={WG}*{HD}*{DA}*{TAR}/1000+{INT}*12+{MA}*B3", "=B3+3*C3", f"={TPSG}",
              f"=D3/(3*{DEM}/1000000)", f"=D3/(3*E3*3600*{HD}*{DA}/1000000)",
              "≈0,1 s / ≈5 ms (estimado)", "Sí", "Bajo-medio: un solo equipo (sin redundancia)",
              "Estimado por roofline; CAPEX: " + "; ".join(f"{n} {u:,} ({s})" for n, _, u, s in GPU_CAPEX)])
    for j, (name, pin, pout, src) in enumerate(APIS, 4):
        k.append([f"C. API: {name}", 0, f"={INT}*12+{DEM}/1000000*({pin}+{pout})*{TR}", f"=3*C{j}", "—",
                  f"=D{j}/(3*{DEM}/1000000)", f"=({pin}+{pout})*{TR}", "≈0,5–1 s (red)", "No",
                  "Alto: los datos salen de la oficina (viola la restricción)",
                  f"USD {pin}/1M in, {pout}/1M out; {src}. Costo por 1M generados = (in+out) × TRM (carga 1:1)"])
    widths(k, [44, 14, 14, 16, 10, 18, 16, 26, 10, 50, 90])

    # --- Break-even
    b = wb.create_sheet("BreakEven")
    header(b, 1, ["tokens/año (M)", "Clúster COP/1M", "GPU única COP/1M", "API DeepSeek COP/1M", "API GPT-5 mini COP/1M",
                  "API Haiku 4.5 COP/1M"])
    vols = [5, 10, 20, 37.5, 50, 72, 100, 200, 500, 1000, 2000, 5000]
    for i, v in enumerate(vols, 2):
        b.cell(row=i, column=1, value=v)
        b.cell(row=i, column=2, value=f"=Comparacion!$D$2/(3*A{i})")
        b.cell(row=i, column=3, value=f"=Comparacion!$D$3/(3*A{i})")
        for j, (name, pin, pout, _) in enumerate(APIS, 4):
            b.cell(row=i, column=j, value=f"={INT}*12/A{i}+({pin}+{pout})*{TR}")
    r0 = len(vols) + 3
    b.cell(row=r0, column=1, value="Break-even clúster vs. API (tokens/año)").font = Font(bold=True)
    for j, (name, pin, pout, _) in enumerate(APIS):
        b.cell(row=r0 + 1 + j, column=1, value=name)
        b.cell(row=r0 + 1 + j, column=2, value=f"=(Comparacion!$D$2/3-{INT}*12)/(({pin}+{pout})*{TR})*1000000")
        b.cell(row=r0 + 1 + j, column=3, value="capacidad máx. del clúster (100 %):")
        b.cell(row=r0 + 1 + j, column=4, value="=TCO!$C$4")
        b.cell(row=r0 + 1 + j, column=5, value=f"=IF(B{r0+1+j}<=D{r0+1+j},\"alcanzable\",\"NO alcanzable\")")
    b.cell(row=r0 + 5, column=1, value="Break-even clúster vs. GPU única (misma privacidad)").font = Font(bold=True)
    b.cell(row=r0 + 6, column=1, value="Diferencia de TCO 3a (GPU − clúster), COP")
    b.cell(row=r0 + 6, column=2, value="=Comparacion!$D$3-Comparacion!$D$2")
    widths(b, [44, 18, 18, 20, 20, 20])

    # --- Sensibilidad
    z = wb.create_sheet("Sensibilidad")
    header(z, 1, ["Variable", "Valor bajo", "Valor base", "Valor alto", "COP/1M bajo", "COP/1M base", "COP/1M alto", "Nota"])
    base_u = 0.5
    tps = ref["gen_tok_s"]
    cap, w_ = capex_cluster(ref["workers"]), watts(ref["workers"])

    def c1m(tarifa=TARIFA, util=base_u, tp=tps):
        return cop_1m(tco(cap, w_, tarifa), tokens_anio(tp, util))

    sens = [
        ("Energía (COP/kWh)", 600, 800, 1000, c1m(tarifa=600), c1m(), c1m(tarifa=1000), "Clúster, utilización base 50 %"),
        ("Utilización", 0.25, 0.50, 1.00, c1m(util=0.25), c1m(), c1m(util=1.0), "Domina el costo por token"),
        ("Throughput (± 30 %)", round(tps * 0.7, 2), round(tps, 2), round(tps * 1.3, 2), c1m(tp=tps * 0.7), c1m(), c1m(tp=tps * 1.3), ""),
    ]
    p0 = api_cop_1m(APIS[0][1], APIS[0][2])
    sens.append(("Precio API DeepSeek (± 50 %)", 0.5, 1.0, 1.5, p0 * 0.5, p0, p0 * 1.5,
                 "Mueve la referencia; el break-even escala 1/precio"))
    for i, row in enumerate(sens, 2):
        for j, v in enumerate(row, 1):
            z.cell(row=i, column=j, value=round(v, 1) if isinstance(v, float) and j >= 5 else v)
    widths(z, [30, 12, 12, 12, 16, 16, 16, 50])

    # --- Red (verificación)
    rr = wb.create_sheet("Red")
    header(rr, 1, ["Escenario", "RTT medio ms", "mdev ms", "Pérdida ping %", "iperf3 Mbps (master→w1)", "iperf3 Mbps (w1→master)", "Retrans."])
    for sc, d in red.items():
        rr.append([sc, d.get("rtt_avg"), d.get("rtt_mdev"), d.get("perdida_pct"), d.get("iperf", {}).get("recibido_Mbps"),
                   d.get("iperf_rev", {}).get("recibido_Mbps"), d.get("iperf", {}).get("retransmisiones")])
    widths(rr, [12, 14, 10, 14, 24, 24, 10])

    out = os.path.join(ROOT, "costos.xlsx")
    wb.save(out)
    print("costos.xlsx escrito")

    # valores numéricos (Python) para el informe y las figuras de costo
    t_cl = tco(cap, w_)
    t_gpu = gpu_capex + 3 * (GPU_W * H_DIA * DIAS * TARIFA / 1000 + INTERNET_MES * 12 + MANT * gpu_capex)
    gpu_tps = GPU_ETA * GPU_BW / 3_616_088_480
    apis = []
    for name, pin, pout, src in APIS:
        p = api_cop_1m(pin, pout)
        t_api = 3 * (INTERNET_MES * 12 + DEMANDA / 1e6 * p)
        be = (t_cl / 3 - INTERNET_MES * 12) / p * 1e6
        apis.append({"nombre": name, "cop_1m": p, "tco3_demanda": t_api, "break_even_tok_anio": be})
    res = {"ref": {k: ref[k] for k in ("config", "escenario", "gen_tok_s", "ttft_s", "tpot_ms", "workers")},
           "capex_cluster": cap, "opex_cluster": opex(cap, w_), "tco_cluster": t_cl,
           "capacidad_cluster": tokens_anio(tps, 1.0),
           "cop_1m_cluster": {u: cop_1m(t_cl, tokens_anio(tps, u)) for u in (0.25, 0.5, 1.0)},
           "cop_1m_cluster_demanda": t_cl / (3 * DEMANDA / 1e6),
           "util_real": DEMANDA / tokens_anio(tps, 1.0),
           "gpu": {"capex": gpu_capex, "opex": (t_gpu - gpu_capex) / 3, "tco3": t_gpu, "tps": gpu_tps,
                   "cop_1m_100": cop_1m(t_gpu, tokens_anio(gpu_tps, 1.0)), "cop_1m_demanda": t_gpu / (3 * DEMANDA / 1e6)},
           "apis": apis, "sensibilidad": [list(s) for s in sens],
           "capex_incremental_cluster": 399_900 + 800_000}
    cost_figures(res, t_cl, t_gpu)
    return res


def cost_figures(res, t_cl, t_gpu):
    vols = np.logspace(np.log10(5e6), np.log10(5e9), 300)
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    capc, capg = res["capacidad_cluster"], res["gpu"]["tps"] * 3600 * H_DIA * DIAS
    for t_, cap_, col, nm in ((t_cl, capc, "#2b6cb0", f"A. Clúster {res['ref']['config']} (medido)"),
                              (t_gpu, capg, "#38a169", "B. Servidor RTX 4090 (estimado)")):
        v1, v2 = vols[vols <= cap_], vols[vols >= cap_]
        ax.plot(v1 / 1e6, t_ / (3 * v1 / 1e6), color=col, lw=2, label=nm)
        ax.plot(v2 / 1e6, t_ / (3 * v2 / 1e6), color=col, lw=1, ls=":")
        ax.plot([cap_ / 1e6], [t_ / (3 * cap_ / 1e6)], "o", color=col, ms=5)
    for a, col in zip(res["apis"], ["#c05621", "#805ad5", "#d53f8c"]):
        ax.plot(vols / 1e6, INTERNET_MES * 12 / (vols / 1e6) + a["cop_1m"], color=col, lw=1.2, ls="--",
                label=f"C. API {a['nombre']}")
    a0 = res["apis"][0]
    be = a0["break_even_tok_anio"]
    ax.plot([be / 1e6], [t_cl / (3 * be / 1e6)], "x", color="k", ms=7, mew=1.5)
    ax.annotate(f"break-even vs. DeepSeek:\n{be/1e6:,.0f} M tok/año (inalcanzable)".replace(",", " "),
                (be / 1e6, t_cl / (3 * be / 1e6)), xytext=(-125, -40), textcoords="offset points", fontsize=7,
                arrowprops=dict(arrowstyle="->", lw=0.7))
    ax.annotate(f"capacidad máx.\nclúster: {capc/1e6:.1f} M", (capc / 1e6, t_cl / (3 * capc / 1e6)), xytext=(8, 14),
                textcoords="offset points", fontsize=7, color="#2b6cb0")
    ax.axvline(DEMANDA / 1e6, color="k", ls=":", lw=1)
    ax.text(DEMANDA / 1e6, 1.6e6, " demanda real 37,5 M", fontsize=7, va="top")
    ax.plot([], [], color="gray", ls=":", label="más allá de la capacidad (inalcanzable)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set(xlabel="tokens generados por año (millones)", ylabel="COP por 1M tokens",
           title="Break-even: el clúster solo empata con la API en volúmenes que no alcanza")
    ax.legend(fontsize=6.6, loc="lower left")
    save(fig, "f7_break_even.png")

    # Tornado: cuánto se mueve el COP/1M del clúster (base 50 % de utilización) al variar cada supuesto
    fig, ax = plt.subplots(figsize=(6.6, 2.4))
    sens = sorted(res["sensibilidad"][:3], key=lambda s: abs(s[6] - s[4]))
    base = sens[0][5]
    fmtv = {"Energía (COP/kWh)": lambda v: f"{v:.0f} COP/kWh", "Utilización": lambda v: f"{v*100:.0f} %",
            "Throughput (± 30 %)": lambda v: f"{v:.1f} tok/s"}
    for i, s in enumerate(sens):
        ends = [(s[4], s[1]), (s[6], s[3])]
        lo, hi = min(ends), max(ends)
        ax.barh(i, base - lo[0], left=lo[0], color="#38a169", height=0.55)
        ax.barh(i, hi[0] - base, left=base, color="#c53030", height=0.55)
        f = fmtv[s[0]]
        ax.text(lo[0], i, f"{f(lo[1])}  {lo[0]/1000:.0f} k ", ha="right", va="center", fontsize=7)
        ax.text(hi[0], i, f" {hi[0]/1000:.0f} k  {f(hi[1])}", ha="left", va="center", fontsize=7)
    ax.axvline(base, color="k", lw=0.9)
    ax.text(base, len(sens) - 0.45, f"base {base/1000:.0f} k COP/1M", ha="center", fontsize=7)
    ax.barh([0], [0], color="#38a169", label="abarata")
    ax.barh([0], [0], color="#c53030", label="encarece")
    ax.legend(fontsize=7, loc="lower right")
    ax.set_yticks(range(len(sens)), [s[0].replace(" (± 30 %)", " ±30 %") for s in sens])
    ax.set_xlim(20000, 380000)
    ax.set_ylim(-0.6, len(sens) - 0.2)
    ax.set(xlabel="COP por 1M tokens del clúster", title="Sensibilidad: la utilización domina el costo por token")
    save(fig, "f8_tornado.png")



if __name__ == "__main__":
    main()
