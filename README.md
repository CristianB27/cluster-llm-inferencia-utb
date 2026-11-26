# Clúster distribuido de inferencia LLM

**Cristian Matteo Benitez Montes, T00078658** · Arquitectura del Computador (NRC 1214), UTB · Examen parcial integrador, noviembre de 2026

Un master (`llama-server`) y tres workers (`rpc-server`) en contenedores Docker sobre la red `10.0.50.0/24`, con límites de memoria por cgroup y red emulada con `tc netem`. El modelo Qwen2.5-3B-Instruct Q8_0 (3,37 GiB) no cabe en ningún nodo y se reparte por capas (pipeline parallelism) con llama.cpp RPC.

| Entregable | Ubicación |
|---|---|
| Informe | [`informe/informe.pdf`](informe/informe.pdf), 10 págs. (fuente HTML en `informe/informe.html`, impreso con Chrome headless) |
| Pre-lab | [`prelab.md`](prelab.md) |
| Código | [`codigo/`](codigo/): `docker-compose.yml`, `Dockerfile`, `tc.sh`, `collect.py`, `config.json`, `run_bench.py`, `analisis.py`, `membench.c`, `prompt.txt` |
| Logs crudos | [`logs/`](logs/): `metricas.jsonl` (hash encadenado), `raw/` (llama-server, rpc-server, docker inspect/stats/ps), `tc/`, `red/` (ping, iperf3, tc -s), `oom/`, `baseline/`, `prelab/`, `exploracion/` |
| Hoja de costos | [`costos.xlsx`](costos.xlsx) (CAPEX, OPEX, TCO, comparación, break-even, sensibilidad, con fórmulas) |
| Resultados procesados | [`resultados/`](resultados/): tabla resumen (mediana/IQR), JSON de costos y red |
| Enunciado transcrito | [`EXAMEN.md`](EXAMEN.md) |

## Hardware y versiones

| Elemento | Valor |
|---|---|
| Host | AMD Ryzen 5 5600G (6 núcleos / 12 hilos, AVX2), ~20 GB DDR4, **sin GPU NVIDIA**, Windows 11 Pro |
| Docker | Docker Desktop, Engine 29.8.0, Compose v5.5.1, backend WSL2 (kernel 6.18.33.2), VM de 9,6 GiB y 12 CPU |
| llama.cpp | tag `b12751`, commit `532d67426bb874f06a8acc6959af81b34206f7f9`, compilado con `-DGGML_RPC=ON -DGGML_NATIVE=ON -DGGML_CUDA=OFF` |
| Modelo | `Qwen/Qwen2.5-3B-Instruct-GGUF` → `qwen2.5-3b-instruct-q8_0.gguf`, SHA-256 `6dcc2269…578ba1` |
| Herramientas | iproute2 (tc netem), iperf3, ping, Python 3.12 (stdlib en los contenedores; matplotlib + openpyxl en el host) |

**Perfil:** se usa el modelo del Perfil B, pero sobre Docker con cgroups y `tc` reales en lugar de procesos sueltos. Sin GPU NVIDIA, la partición se hace en CPU: `nvidia-smi` no aplica y la VRAM se reporta como n/a. La evidencia de los shards sale de los logs de llama.cpp (buffers por nodo), de `docker stats` y de cgroup `memory.current`.

## Cómo reproducir

```bash
# 0) modelo (3,6 GB) y verificación
mkdir -p models && curl -L -o models/qwen2.5-3b-instruct-q8_0.gguf \
  https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q8_0.gguf
sha256sum models/qwen2.5-3b-instruct-q8_0.gguf   # 6dcc22694c86…578ba1

# 1) imagen (≈ 4 min)
cd codigo && docker build -t llamacpp-rpc:b12751 .

# 2a) una configuración a mano (p. ej. C1 en el escenario A)
#     En Git Bash para Windows, antes:  export MSYS_NO_PATHCONV=1
mkdir -p ../logs/raw
LABEL=manual CTX=2048 TENSOR_SPLIT=1,1,1 docker compose up -d
for n in master worker-1 worker-2 worker-3; do docker exec $n bash /codigo/tc.sh eth0 A; done
docker exec master touch /tmp/net_ready        # el master carga el modelo después de aplicar tc
curl -s localhost:8080/health                  # repetir hasta {"status":"ok"} (≈ 45 s en A, ≈ 5 min en B)
docker exec master python3 /codigo/collect.py --label C1-A-r1 --n-predict 300 --out /logs/metricas_manual.jsonl
docker compose down

# 2b) el protocolo completo: C1–C8 × {A,B} × (1 calentamiento + 3 repeticiones) + ping/iperf3
python run_bench.py --netcheck                  # ≈ 2,5 h; escribe logs/metricas.jsonl
python run_bench.py --configs C1 --escenarios A # una sola configuración

# 3) prueba de OOM (gate G3): carga completa en un nodo sin RPC y sin mmap
docker compose run --name oom-worker-1 --no-deps -T worker-1 \
  llama-cli -m /models/qwen2.5-3b-instruct-q8_0.gguf --n-gpu-layers 99 --load-mode none -c 4096 -p Hola -n 16 -st
docker inspect oom-worker-1 --format '{{.State.OOMKilled}} {{.State.ExitCode}}'   # true 137

# 4) análisis: tablas, figuras y costos.xlsx
python analisis.py
python collect.py --verify ../logs/metricas.jsonl   # verifica la cadena de hashes
```

Las configuraciones están en `codigo/config.json`; `run_bench.py` las traduce a variables de `docker-compose.yml` (`RPC_LIST`, `TENSOR_SPLIT`, `CTX`, `KV_TYPE`, `FLASH_ATTN`).

## Qué falló y cómo se resolvió

| Problema | Causa | Solución |
|---|---|---|
| `docker build` falló: `No rule to make target 'rpc-server'` | En b12751 el target se llama `ggml-rpc-server` | Se compila `ggml-rpc-server` y se enlaza como `rpc-server` |
| `docker exec … touch /tmp/net_ready` creaba una ruta de Windows | Git Bash (MSYS) reescribe rutas que empiezan con `/` | `export MSYS_NO_PATHCONV=1` (también dentro de `run_bench.py`) |
| C3 a 0,86 tok/s en la primera prueba | `OMP_WAIT_POLICY=active`: los hilos OpenMP de 3–4 contenedores giraban a la vez sobre 12 núcleos lógicos | Se deja la política por defecto de libgomp. `passive` también se midió peor (6,7 tok/s) por la latencia de despertar en cada token (`logs/exploracion/`) |
| 12 hilos por worker: el decode cae de 10,3 a 4,6 tok/s | SMT y contención entre contenedores que comparten la CPU | 6 hilos por nodo (= núcleos físicos) |
| `-ngl 36` no deja la capa de salida en el master | llama.cpp descarga las capas desde el final; la que queda en CPU es la capa 0 | `--override-tensor ^output\.weight=CPU` (C7/C8) |
| C6: 4,9 tok/s y el doble de tráfico | La regex `output\.weight` sin anclar también capturó los 36 `blk.N.attn_output.weight` | Se ancló con `^` (C7). C6 se conserva como anti-patrón medido |
| `logs/concurrencia/concurrencia.jsonl` con 2 líneas corruptas | 4 procesos `collect.py` escribieron a la vez en el mismo archivo | Quedan 4 registros válidos (uno por cada N); para la próxima, un archivo por proceso |
| TTFT de 6,1–6,5 s con el primer prompt (334 tokens) | Prefill limitado por cómputo (≈ 52 tok/s en esta CPU) | El prompt se ajustó a 302 tokens, como define la carga del enunciado (300). Queda declarado en el informe |
| El master "usa" 3 GiB en `docker stats` | Page cache del `mmap` del GGUF (reclamable), no memoria anónima | Se reporta la memoria anónima (`memory.stat: anon`) aparte de `memory.current` |

## Declaración de uso de IA

Se usó **Claude (Anthropic) mediante Claude Code** para escribir y depurar el código (Dockerfile, compose, `collect.py`, `run_bench.py`, `analisis.py`, `membench.c`), transcribir el enunciado y redactar borradores del informe. Todas las mediciones se tomaron en el hardware descrito. Cada número del informe sale de `logs/` mediante `codigo/analisis.py`, y `metricas.jsonl` tiene hash encadenado verificable con `collect.py --verify`. Los precios se cotizaron en línea y la fuente de cada uno está en `costos.xlsx`.
