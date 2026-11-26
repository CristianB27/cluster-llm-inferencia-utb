#!/usr/bin/env python3
"""run_bench.py: orquestador del protocolo (corre en el host, Python 3.10+).

Por cada configuración × escenario:
  1. docker compose down, limpia la page cache de la VM (cold start real) y levanta el clúster.
  2. Aplica tc.sh (A/B) en eth0 de los 4 nodos y guarda `tc qdisc show`.
  3. Libera al master (/tmp/net_ready) y mide el tiempo hasta /health = ok (cold start con distribución RPC).
  4. (Opcional) Verificación de red: ping -c 20 e iperf3 -J master -> worker-1.
  5. 1 calentamiento + 3 repeticiones con collect.py dentro del master. Por repetición:
     memoria de cada nodo cada 0,5 s (cgroup memory.current), bytes de eth0 por nodo,
     tc -s qdisc (drops) y retransmisiones TCP (/proc/net/snmp) antes/después.
  6. Escribe cada registro en logs/metricas.jsonl con hash encadenado y guarda evidencias crudas.

Uso:
  python run_bench.py                       # todo config.json
  python run_bench.py --configs C1 --escenarios A --netcheck
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LOGS = os.path.join(ROOT, "logs")
sys.path.insert(0, HERE)
from collect import append_chained  # noqa: E402

NODES = ["master", "worker-1", "worker-2", "worker-3"]
IMAGE = "llamacpp-rpc:b12751"
ENV = dict(os.environ, MSYS_NO_PATHCONV="1")


def now_iso():
    return datetime.now(timezone.utc).isoformat()


def sh(cmd, check=False, timeout=None):
    r = subprocess.run(cmd, cwd=HERE, env=ENV, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=timeout)
    if check and r.returncode != 0:
        raise RuntimeError(f"{cmd}\n{r.stdout}\n{r.stderr}")
    return r


def dexec(node, script, timeout=60):
    return sh(["docker", "exec", node, "bash", "-c", script], timeout=timeout)


def save(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def compose_env(cfg, label):
    rpc = ",".join(f"worker-{i}:50052" for i in range(1, cfg["workers"] + 1))
    return {
        "LABEL": label,
        "RPC_LIST": rpc,
        "TENSOR_SPLIT": cfg["tensor_split"],
        "CTX": str(cfg["ctx"]),
        "KV_TYPE": cfg["kv"],
        "FLASH_ATTN": cfg["flash_attn"],
        "NGL": str(cfg.get("ngl", 99)),
        "WORKER_THREADS": str(cfg.get("worker_threads", 6)),
        "EXTRA_ARGS": cfg.get("extra_args", ""),
    }


def node_counters(node):
    """bytes de eth0 + retransmisiones TCP del namespace del contenedor."""
    r = dexec(node, "cat /sys/class/net/eth0/statistics/rx_bytes /sys/class/net/eth0/statistics/tx_bytes;"
                    " awk '/^Tcp:/{getline; print $13}' /proc/net/snmp; cat /sys/fs/cgroup/memory.peak 2>/dev/null || echo -1")
    v = r.stdout.split()
    try:
        return {"rx": int(v[0]), "tx": int(v[1]), "retrans": int(v[2]), "mem_peak_cgroup": int(v[3])}
    except (IndexError, ValueError):
        return {"rx": -1, "tx": -1, "retrans": -1, "mem_peak_cgroup": -1}


def tc_stats(node):
    out = dexec(node, "tc -s qdisc show dev eth0").stdout
    st = {"raw": out.strip()}
    import re
    m = re.search(r"Sent (\d+) bytes (\d+) pkt \(dropped (\d+), overlimits (\d+) requeues (\d+)\)", out)
    if m:
        st.update(sent_bytes=int(m[1]), sent_pkt=int(m[2]), dropped=int(m[3]))
    return st


class MemSampler:
    """memory.current de cada nodo cada 0,5 s (equivalente a docker stats muestreado)."""

    def __init__(self, nodes):
        self.procs = {}
        for n in nodes:
            self.procs[n] = subprocess.Popen(
                ["docker", "exec", n, "bash", "-c",
                 "while :; do echo $(date +%s.%N) $(cat /sys/fs/cgroup/memory.current) "
                 "$(awk '/^anon /{print $2}' /sys/fs/cgroup/memory.stat); sleep 0.5; done"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=ENV)
        self.data = {n: [] for n in nodes}
        self.threads = []
        for n, p in self.procs.items():
            t = threading.Thread(target=self._read, args=(n, p), daemon=True)
            t.start()
            self.threads.append(t)

    def _read(self, n, p):
        for line in p.stdout:
            v = line.split()
            if len(v) == 3:
                self.data[n].append([float(v[0]), int(v[1]), int(v[2])])

    def stop(self):
        for n, p in self.procs.items():
            p.kill()
        for n in self.procs:
            dexec(n, "pkill -f 'memory.current' || true")
        for t in self.threads:
            t.join(timeout=2)
        res = {}
        for n, s in self.data.items():
            if s:
                res[n] = {"muestras": len(s), "mem_pico_bytes": max(x[1] for x in s),
                          "anon_pico_bytes": max(x[2] for x in s), "serie": s}
        return res


def wait_health(timeout):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        try:
            with urllib.request.urlopen("http://localhost:8080/health", timeout=2) as r:
                if b"ok" in r.read():
                    return time.perf_counter() - t0
        except Exception:
            pass
        st = sh(["docker", "inspect", "-f", "{{.State.Status}}", "master"]).stdout.strip()
        if st != "running":
            return None
        time.sleep(0.25)
    return None


def evidence(label):
    d = os.path.join(LOGS, "raw", label)
    save(os.path.join(d, "docker_compose_ps.txt"), sh(["docker", "compose", "ps", "-a"]).stdout)
    save(os.path.join(d, "docker_stats.txt"), sh(["docker", "stats", "--no-stream"]).stdout)
    insp = sh(["docker", "inspect", *NODES]).stdout
    save(os.path.join(d, "docker_inspect.json"), insp)
    try:
        states = {c["Name"].strip("/"): {k: c["State"][k] for k in ("Status", "OOMKilled", "ExitCode")} |
                  {"Memory": c["HostConfig"]["Memory"], "IP": c["NetworkSettings"]["Networks"]["cluster"]["IPAddress"]}
                  for c in json.loads(insp)}
        save(os.path.join(d, "estado_nodos.json"), json.dumps(states, indent=2))
    except Exception as e:  # noqa: BLE001
        states = {"error": str(e)}
    for w in NODES[1:]:
        save(os.path.join(d, f"rpc-server_{w}.log"), sh(["docker", "logs", w]).stdout + sh(["docker", "logs", w]).stderr)
    return states


def netcheck(label, scen):
    d = os.path.join(LOGS, "red")
    dexec("worker-1", "pkill iperf3; iperf3 -s -D")
    time.sleep(1)
    ping = dexec("master", "ping -c 20 -i 0.2 worker-1", timeout=60).stdout
    ip = dexec("master", "iperf3 -c worker-1 -t 10 -J", timeout=60).stdout
    ipr = dexec("master", "iperf3 -c worker-1 -t 10 -J -R", timeout=60).stdout
    save(os.path.join(d, f"ping_{scen}.txt"), ping)
    save(os.path.join(d, f"iperf3_{scen}.json"), ip)
    save(os.path.join(d, f"iperf3_{scen}_reverso.json"), ipr)
    save(os.path.join(d, f"tc_s_{scen}.txt"),
         "\n".join(f"## {n}\n{dexec(n, 'tc -s qdisc show dev eth0').stdout}" for n in NODES))
    dexec("worker-1", "pkill iperf3 || true")


def run_case(cid, cfg, scen, proto, out, do_netcheck):
    label = f"{cid}-{scen}"
    print(f"\n=== {label}: {cfg['nota']}", flush=True)
    sh(["docker", "compose", "down", "-t", "3"])
    # limpia la page cache de la VM: el modelo se vuelve a leer del disco (cold start real)
    sh(["docker", "run", "--rm", "--privileged", IMAGE, "bash", "-c", "sync; echo 3 > /proc/sys/vm/drop_caches"])
    env = dict(ENV, **compose_env(cfg, label))
    r = subprocess.run(["docker", "compose", "up", "-d"], cwd=HERE, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr)
        return
    time.sleep(2)
    tcshow = []
    for n in NODES:
        o = dexec(n, f"bash /codigo/tc.sh eth0 {scen}").stdout
        tcshow.append(f"## {n}\n{o}")
    save(os.path.join(LOGS, "tc", f"tc_qdisc_show_{label}.txt"), "\n".join(tcshow))

    t_iso = now_iso()
    dexec("master", "touch /tmp/net_ready")
    t_load = wait_health(timeout=1200)
    states = None
    if t_load is None:
        time.sleep(3)
        states = evidence(label)
        append_chained(out, {"label": label, "tipo": "fallo_carga", "configuracion": cid, "config": cfg,
                             "escenario": scen, "timestamp_inicio": t_iso, "timestamp_fin": now_iso(),
                             "estado_nodos": states})
        print(f"  FALLO de carga: {states}", flush=True)
        return
    append_chained(out, {"label": label, "tipo": "carga", "configuracion": cid, "config": cfg, "escenario": scen,
                         "timestamp_inicio": t_iso, "timestamp_fin": now_iso(),
                         "metricas": {"t_cold_start_s": round(t_load, 3)}})
    print(f"  carga (cold start, distribución RPC incluida): {t_load:.1f} s", flush=True)

    if do_netcheck:
        netcheck(label, scen)

    n_total = proto["calentamiento"] + proto["repeticiones"]
    active = ["master"] + [f"worker-{i}" for i in range(1, cfg["workers"] + 1)]
    for k in range(n_total):
        tipo = "calentamiento" if k < proto["calentamiento"] else "medida"
        rep = k - proto["calentamiento"] + 1
        rl = f"{label}-{'w' if tipo == 'calentamiento' else 'r' + str(rep)}"
        before = {n: node_counters(n) for n in NODES}
        tc0 = {n: tc_stats(n) for n in NODES}
        ms = MemSampler(active)
        meta = json.dumps({"tipo": tipo, "configuracion": cid, "config": cfg, "escenario": scen,
                           "repeticion": rep if tipo == "medida" else 0})
        res = sh(["docker", "exec", "master", "python3", "/codigo/collect.py", "--label", rl,
                  "--n-predict", str(proto["n_predict"]), "--meta", meta, "--stdout"], timeout=1800)
        mem = ms.stop()
        after = {n: node_counters(n) for n in NODES}
        tc1 = {n: tc_stats(n) for n in NODES}
        try:
            rec = json.loads(res.stdout.strip().splitlines()[-1])
        except Exception:  # noqa: BLE001
            rec = {"label": rl, "tipo": "fallo_corrida", "configuracion": cid, "escenario": scen,
                   "error": res.stderr[-2000:], "timestamp_inicio": now_iso()}
        rec["red_nodos"] = {n: {"rx_bytes": after[n]["rx"] - before[n]["rx"],
                                "tx_bytes": after[n]["tx"] - before[n]["tx"],
                                "tcp_retrans": after[n]["retrans"] - before[n]["retrans"]} for n in NODES}
        rec["tc_drops"] = {n: tc1[n].get("dropped", 0) - tc0[n].get("dropped", 0) for n in NODES}
        rec["memoria_nodos"] = mem
        rec["mem_peak_cgroup_desde_inicio"] = {n: after[n]["mem_peak_cgroup"] for n in NODES}
        if "metricas" in rec:
            rec["metricas"]["bytes_red_total"] = sum(v["tx_bytes"] for v in rec["red_nodos"].values())
            rec["metricas"]["paquetes_perdidos"] = sum(rec["tc_drops"].values())
            rec["metricas"]["ram_pico_bytes"] = {n: v["mem_pico_bytes"] for n, v in mem.items()}
            m = rec["metricas"]
            print(f"  {rl}: TTFT={m['ttft_s']}s pp={m['prompt_eval_tok_s']:.1f} gen={m['gen_tok_s']:.2f} tok/s "
                  f"TPOT={m['tpot_ms']}ms red={m['bytes_red_total']/1e6:.1f}MB drops={m['paquetes_perdidos']}", flush=True)
        append_chained(out, rec)
    evidence(label)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(HERE, "config.json"))
    ap.add_argument("--configs", nargs="*")
    ap.add_argument("--escenarios", nargs="*")
    ap.add_argument("--out", default=os.path.join(LOGS, "metricas.jsonl"))
    ap.add_argument("--netcheck", action="store_true", help="ping/iperf3 en la primera configuración de cada escenario")
    a = ap.parse_args()
    conf = json.load(open(a.config, encoding="utf-8"))
    proto = conf["protocolo"]
    cids = a.configs or list(conf["configuraciones"])
    scens = a.escenarios or proto["escenarios"]
    for scen in scens:
        for i, cid in enumerate(cids):
            run_case(cid, conf["configuraciones"][cid], scen, proto, a.out, a.netcheck and i == 0)
    sh(["docker", "compose", "down", "-t", "3"])


if __name__ == "__main__":
    main()
