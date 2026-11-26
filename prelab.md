# Pre-lab: modelo, memoria y costos

**Cristian Matteo Benitez Montes, T00078658** · Arquitectura del Computador, NRC 1214 · 25 de noviembre de 2026

## 1 Perfil elegido y por qué

**Perfil B (modelo Qwen2.5-3B-Instruct Q8_0) ejecutado sobre Docker real**, no sobre procesos sueltos. El host es un Ryzen 5 5600G sin GPU NVIDIA, con ~20 GB de RAM, y la VM de Docker tiene 9,6 GiB y 12 CPU. Con el Perfil A, el 7B (8,1 GB) más el runtime de 4 nodos no entra en esa VM, y en CPU el decode del 7B quedaría por debajo de 6,7 tok/s (techo ≈ 40 GB/s ÷ 8,1 GB ≈ 5 tok/s), así que incumpliría el SLO por construcción. Docker sí permite cgroups (`mem_limit`, OOMKilled), `tc netem` real y la red `10.0.50.0/24`, de modo que se conserva la fidelidad del montaje del Perfil A con el modelo del Perfil B.

Adaptación de límites (regla de selección: modelo > nodo más grande y < suma de nodos):

| Nodo | IP | Límite RAM | Rol |
|---|---|---|---|
| master | 10.0.50.11 | 3 GiB | llama-server + coordinador (embeddings) |
| worker-1..3 | .12 / .13 / .14 | 2 GiB c/u | rpc-server (CPU, 6 hilos) |

*Tabla 1.1: Topología. 3,37 GiB > 3 GiB (master) y < 3 + 3×2 = 9 GiB.*

## 2 Modelo descargado y verificado

| Campo | Valor |
|---|---|
| Archivo | `qwen2.5-3b-instruct-q8_0.gguf` (repo `Qwen/Qwen2.5-3B-Instruct-GGUF`, commit `7dabda4`) |
| Tamaño exacto | 3 616 088 480 B = 3,616 GB = 3,368 GiB |
| SHA-256 | `6dcc22694c8654b045ec40bbe350212b88893fd9010e8474bae5b19a43578ba1` (coincide con el ETag de HF) |
| Licencia | **Qwen Research License** (uso no comercial; *no* Apache 2.0, a diferencia del 7B) |
| Arquitectura | 36 capas, 16 cabezas, 2 cabezas KV (GQA), head_dim 128, hidden 2 048, vocab 151 936 |
| Parámetros | 3,09 B (HF, embeddings atados); el GGUF guarda `output.weight` aparte: 3,40 B |

*Tabla 2.1: Modelo (evidencia: `logs/prelab/descarga.log`)*

Tiempo de descarga, `t = bytes × 8 / BW`:

| Enlace | Calculado | Medido |
|---|---|---|
| 100 Mbps | 289 s | — |
| 1 Gbps | 28,9 s | — |
| Internet real (≈ 479 Mbps efectivos) | 60,4 s | **60,4 s** (curl, 59,9 MB/s) |

*Tabla 2.2: Tiempos de descarga*

## 3 Memoria

- **Pesos** = N × bytes/parámetro = 3,40 × 10⁹ × 1,0625 B (Q8_0: 34 B por bloque de 32) = **3,61 GB** ✓ (archivo: 3,616 GB).
- **KV por token** (FP16) = 2 × 36 capas × 2 cabezas KV × 128 × 2 B = **36 864 B = 36 KiB**.

| Contexto | KV (FP16) | KV (q8_0, 1,0625 B) |
|---|---|---|
| 2 048 | 72 MiB | 38 MiB |
| 4 096 | 144 MiB | 76,5 MiB |
| 8 192 | 288 MiB | 153 MiB |

*Tabla 3.1: KV por sesión*

Memoria total = pesos + KV + runtime + activaciones. El runtime y las activaciones salen de los buffers de cómputo del log de llama.cpp: ≈ 300 MiB en un nodo único y 196–232 MiB por worker.

| Caso (4K) | Pesos | KV | Runtime + activ. | Total |
|---|---|---|---|---|
| Batch 1 | 3,37 GiB | 0,14 GiB | ≈ 0,30 GiB | **≈ 3,81 GiB** |
| Batch 8 | 3,37 GiB | 1,13 GiB | ≈ 0,45 GiB | **≈ 4,95 GiB** |

*Tabla 3.2: Memoria total*

**¿Cabe en el nodo más grande?** No. Solo los pesos (3,37 GiB) ya superan los 3 GiB del master y los 2 GiB de cada worker. Sin `mmap` (que esconde el exceso en la page cache), el kernel mata el proceso: evidencia en `logs/oom/` (OOMKilled, exit 137 en worker-1 y en master).

## 4 Contexto máximo por worker

`max_ctx = (RAM_límite − runtime − shard − activaciones) / KV_por_token_del_worker`, donde un worker con *L* capas guarda `36 KiB × L/36` por token.

| Worker (split 1,1,1) | Shard | Cómputo + runtime | Libre | KV/token | max_ctx |
|---|---|---|---|---|---|
| worker-1 (13 capas) | 1 015,6 MiB | 232 + 30 MiB | 770 MiB | 13 KiB | ≈ 60 600 → **32 768** (límite del modelo) |
| worker-3 (12 capas + salida) | 1 174,6 MiB | 196 + 30 MiB | 647 MiB | 12 KiB | ≈ 55 200 → **32 768** |

*Tabla 4.1: max_ctx con 3 workers. El dato verificado con 2 workers está en el informe, §5.*

## 5 Costos (resumen; detalle en `costos.xlsx`)

| Ítem | Cant. | COP unitario | Fuente |
|---|---|---|---|
| Master (Ryzen 7, 32 GB, NVMe, RTX 3060) | 1 | 4 500 000 | BOM de referencia; la RTX 3060 sola cotiza en 1 999 999 (Mercado Libre, MSI Ventus 12 GB, 25-nov-2026) |
| Worker (i5-4590, 16 GB, SSD, 1050 Ti) | 3 | 1 600 000 | BOM de referencia (no se hallaron cotizaciones locales de equipos usados equivalentes) |
| Switch Gigabit 8 p. | 1 | 150 000 | BOM de referencia |
| Cableado Cat6 + patch panel | 1 | 120 000 | BOM de referencia |
| UPS 1000 VA (Forza NT-1011) | 1 | 399 900 | Ktronix, 25-nov-2026 |
| Mano de obra | 1 | 800 000 | BOM de referencia |
| **CAPEX** | | **10 769 900** | |

*Tabla 5.1: CAPEX*

OPEX/año = energía (750 W × 8 h × 250 d × 800 COP/kWh / 1000 = 1 200 000) + internet (1 440 000) + mantenimiento (5 % CAPEX = 538 495) = **3 178 495 COP**. La depreciación (CAPEX/5 = 2 153 980/año) se reporta aparte y no se suma al TCO, porque ya está contada en el CAPEX. **TCO(3 años) = 10 769 900 + 3 × 3 178 495 = 20 305 385 COP.**
