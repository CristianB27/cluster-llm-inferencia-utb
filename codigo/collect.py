#!/usr/bin/env python3
"""collect.py: una corrida de medición contra llama-server (/completion, streaming).

Registra t0, t_first, t_last, número de chunks, la marca de tiempo de cada token
(serie temporal) y los bytes de eth0 muestreados cada 50 ms durante la generación.
Parsea el bloque `timings` final (prompt_per_second, predicted_per_second).

Uso (anexo F):
    python3 collect.py --label C1-A-r1 --n-predict 300 --out logs/metricas.jsonl
Con --stdout imprime el registro en vez de escribirlo (lo usa run_bench.py, que
le añade las mediciones de docker/tc y lo encadena en metricas.jsonl).

Solo usa la biblioteca estándar: corre dentro del contenedor master.
"""
import argparse
import hashlib
import json
import os
import threading
import time
import urllib.request
from datetime import datetime, timezone

GENESIS = "0" * 64


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def append_chained(path: str, record: dict) -> dict:
    """Añade `record` a un JSONL con hash encadenado.

    prev_hash = sha256 de la línea anterior (tal cual quedó escrita);
    hash = sha256 del registro serializado sin el campo `hash`.
    """
    prev = GENESIS
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            lines = [l.rstrip("\n") for l in f if l.strip()]
        if lines:
            prev = sha256(lines[-1])
    record = dict(record)
    record.pop("hash", None)
    record["prev_hash"] = prev
    body = json.dumps(record, ensure_ascii=False, sort_keys=True)
    record["hash"] = sha256(body)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    return record


def verify_chain(path: str) -> tuple[bool, int, str]:
    prev = GENESIS
    n = 0
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            raw = raw.rstrip("\n")
            if not raw.strip():
                continue
            n += 1
            rec = json.loads(raw)
            if rec.get("prev_hash") != prev:
                return False, n, "prev_hash no coincide"
            h = rec.pop("hash")
            if sha256(json.dumps(rec, ensure_ascii=False, sort_keys=True)) != h:
                return False, n, "hash del registro no coincide"
            prev = sha256(raw)
    return True, n, "ok"


def read_net(iface: str) -> tuple[int, int]:
    base = f"/sys/class/net/{iface}/statistics/"
    try:
        with open(base + "rx_bytes") as f:
            rx = int(f.read())
        with open(base + "tx_bytes") as f:
            tx = int(f.read())
        return rx, tx
    except OSError:
        return -1, -1


class NetSampler(threading.Thread):
    def __init__(self, iface: str, period: float, t_ref: float):
        super().__init__(daemon=True)
        self.iface, self.period, self.t_ref = iface, period, t_ref
        self.samples = []
        self._halt = threading.Event()

    def run(self):
        while not self._halt.is_set():
            rx, tx = read_net(self.iface)
            self.samples.append([round(time.perf_counter() - self.t_ref, 4), rx, tx])
            self._halt.wait(self.period)

    def stop(self):
        self._halt.set()
        self.join()


def run_once(url, prompt, n_predict, iface, timeout=900):
    payload = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0,
        "seed": 42,
        "stream": True,
        "cache_prompt": False,   # cada repetición hace prefill completo
        "ignore_eos": True,      # siempre 300 tokens: corridas comparables
    }
    req = urllib.request.Request(
        url + "/completion",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    net0 = read_net(iface)
    t0 = time.perf_counter()
    ts0 = datetime.now(timezone.utc).isoformat()
    sampler = NetSampler(iface, 0.05, t0)
    sampler.start()
    t_first = None
    token_times = []
    text = []
    final = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = json.loads(line[5:].strip())
            now = time.perf_counter()
            content = data.get("content", "")
            if content:
                if t_first is None:
                    t_first = now
                token_times.append(round(now - t0, 4))
                text.append(content)
            if data.get("stop"):
                final = data
                break
    t_last = time.perf_counter()
    sampler.stop()
    net1 = read_net(iface)
    timings = (final or {}).get("timings", {})
    gen_tps = timings.get("predicted_per_second")
    return {
        "timestamp_inicio": ts0,
        "timestamp_fin": datetime.now(timezone.utc).isoformat(),
        "t0": 0.0,
        "t_first_s": round(t_first - t0, 4) if t_first else None,
        "t_last_s": round(t_last - t0, 4),
        "n_chunks": len(token_times),
        "metricas": {
            "ttft_s": round(t_first - t0, 4) if t_first else None,
            "prompt_eval_tok_s": timings.get("prompt_per_second"),
            "gen_tok_s": gen_tps,
            "tpot_ms": round(1000.0 / gen_tps, 3) if gen_tps else None,
            "tiempo_total_s": round(t_last - t0, 4),
            "prompt_n": timings.get("prompt_n"),
            "predicted_n": timings.get("predicted_n"),
            "prompt_ms": timings.get("prompt_ms"),
            "predicted_ms": timings.get("predicted_ms"),
        },
        "timings_llama_server": timings,
        "red_master": {
            "iface": iface,
            "rx_bytes": net1[0] - net0[0],
            "tx_bytes": net1[1] - net0[1],
        },
        "serie_tokens_s": token_times,
        "serie_red_master": sampler.samples,
        "texto_sha256": sha256("".join(text)),
        "texto_inicio": "".join(text)[:200],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label")
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--prompt-file", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompt.txt"))
    ap.add_argument("--n-predict", type=int, default=300)
    ap.add_argument("--iface", default="eth0")
    ap.add_argument("--meta", default="{}", help="JSON con configuración/escenario/repetición")
    ap.add_argument("--out", default="logs/metricas.jsonl")
    ap.add_argument("--stdout", action="store_true")
    ap.add_argument("--verify", metavar="JSONL", help="solo verifica la cadena de hashes")
    a = ap.parse_args()

    if a.verify:
        ok, n, msg = verify_chain(a.verify)
        print(json.dumps({"ok": ok, "registros": n, "detalle": msg}))
        raise SystemExit(0 if ok else 1)
    if not a.label:
        ap.error("--label es obligatorio para medir")

    with open(a.prompt_file, encoding="utf-8") as f:
        prompt = f.read()
    rec = {"label": a.label, **json.loads(a.meta)}
    rec.update(run_once(a.url, prompt, a.n_predict, a.iface))
    if a.stdout:
        print(json.dumps(rec, ensure_ascii=False))
    else:
        append_chained(a.out, rec)
        m = rec["metricas"]
        print(f"{a.label}: TTFT={m['ttft_s']} s  gen={m['gen_tok_s']} tok/s  TPOT={m['tpot_ms']} ms")


if __name__ == "__main__":
    main()
