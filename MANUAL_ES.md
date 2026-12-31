# Manual de Usuario y API de onion-gguf

Referencia completa para compilar, ejecutar, optimizar y servir **onion-gguf**.  
English: [MANUAL.md](MANUAL.md) · Resumen: [README.md](README.md) · Arquitectura: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · Licencia: [LICENSE](LICENSE)

---

## 1. Compilación desde el código fuente

**Requisitos:**
- Linux kernel >= 6.1 (para `io_uring` + `O_DIRECT` nativo; fallback automático a `pread`/`preadv` en entornos restringidos)
- Compilador C++20 (`g++` >= 11 o `clang++` >= 14)
- `cmake` >= 3.20 y `ninja`
- SDK de `Vulkan` + `glslc` (auto-detectado) y/o CUDA Toolkit
- Opcional: `liburing-dev` (si no está instalado, `onion-gguf` usa syscalls directas `<linux/io_uring.h>`)

**Compilación Vulkan (AMD / Intel / NVIDIA):**
```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DONION_GGUF_VULKAN=ON
cmake --build build -j
```

**Compilación NVIDIA CUDA (arquitectura Turing `sm_75` por defecto, ajustable con `-DCMAKE_CUDA_ARCHITECTURES`):**
```bash
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DONION_GGUF_CUDA=ON -DONION_GGUF_VULKAN=OFF -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build-cuda -j
```
> *Nota para sistemas con GCC 14/15:* Si `nvcc` rechaza la versión de GCC del sistema, agrega `-DCMAKE_CUDA_HOST_COMPILER=/ruta/a/g++-13`.

**Compilación solo CPU:**
```bash
cmake -S . -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DONION_GGUF_CUDA=OFF -DONION_GGUF_VULKAN=OFF
cmake --build build-cpu -j
```

### Opciones de CMake

| Opción | Por defecto | Descripción |
| :--- | :--- | :--- |
| `ONION_GGUF_VULKAN` | `ON` (si Vulkan + `glslc` están presentes) | Habilita el backend GPU Vulkan de `ggml` |
| `ONION_GGUF_CUDA` | `OFF` | Habilita `ggml-cuda`, DMA fijado con `cudaHostRegister` (`CUDA::cudart`) y FlashAttention nativo en `Q8_0` |
| `CMAKE_CUDA_ARCHITECTURES` | `75` (con `ONION_GGUF_CUDA=ON`) | Arquitectura SM objetivo (ej. `75` para Quadro T2000 / GTX 16xx / RTX 20xx, `86` para RTX 30xx, `89` para RTX 40xx) |
| `ONION_GGUF_SANITIZERS` | `OFF` | Habilita `-fsanitize=address,undefined` para auditoría de memoria |

---

## 2. Referencia de CLI (`onion-gguf-cli`)

`onion-gguf-server` es un enlace simbólico a `onion-gguf-cli` que inicia directamente en modo `--serve`.

| Parámetro | Por defecto | Descripción |
| :--- | :--- | :--- |
| `-m, --model <ruta>` | *(obligatorio)* | Ruta al archivo `.gguf` (o primer shard `*-00001-of-0000N.gguf`) |
| `--mmproj <ruta>` | *(ninguno)* | Ruta al proyector multimodal de visión `.gguf` (ej. Qwen-VL) |
| `--mmproj-tier <modo>` | `on-demand` | Tier del proyector de visión: `auto`, `vram`, `ram` u `on-demand` |
| `-p, --prompt <texto>` | `"Hello onion-gguf"` | Prompt de entrada para inferencia CLI |
| `-n, --n-predict <N>` | `64` | Número máximo de tokens a generar |
| `--vram-budget <MB>` | `auto` | Límite estricto de VRAM en MiB. Sin especificar = VRAM libre − `--vram-headroom-mb` (nominal `3500`) |
| `--ram-budget <MB\|auto>` | `auto` | Límite de RAM de precarga en MiB (`0` desactiva; `auto` = `MemAvailable` − `--ram-headroom-mb`, 2048 MiB por defecto) |
| `--weights-tier <modo>` | `auto` | Ubicación de capas no-expertas (`attn`/`norm`/`router`/`embd`): `auto`, `vram`, `ram` o `disk` |
| `--experts-preload <modo>` | `auto` | Precarga de expertos MoE: `auto` (VRAM → RAM fijada → Disco), `vram`, `ram`, `disk` o `none` |
| `--experts-preload-cap <MB>` | `0` *(sin tope)* | Tope explícito opcional para memoria total de expertos precargados |
| `--ctx-size <N>` | `4096` | Tamaño de ventana de contexto KV (probado hasta `32768+`) |
| `--kv-type <auto\|f16\|q8_0\|q4_0>` | `auto` | Cuantización de caché KV (`auto` elige `f16` en Vulkan sin `int_dot` si cabe en VRAM, si no `q8_0`; `q8_0`/`q4_0` nativos en CUDA) |
| `--kv-offload <modo>` | `auto` | Ubicación unificada de caché KV: `auto` (VRAM → RAM fijada → Disco), `vram`, `ram` o `disk` |
| `--kv-offload-ram` | `off` | Alias de `--kv-offload ram` (RAM fijada con `cudaHostRegister` + 1 capa staging en VRAM) |
| `--kv-offload-disk` | `off` | Alias de `--kv-offload disk` (volcado `O_DIRECT` a disco; `--kv-offload-nvme` aceptado) |
| `--kv-offload-dir <ruta>` | `/tmp` | Directorio/punto de montaje para volcado KV en disco (ej. `/mnt/nvme/tmp`) |
| `-fa, --flash-attn` | `ON` *(auto)* | Habilita FlashAttention fusionado (`ggml_flash_attn_ext`) con GQA y KV cuantizado |
| `--no-flash-attn` | `off` | Desactiva FlashAttention (usa `ggml_mul_mat` + `ggml_soft_max_ext` estándar) |
| `--pinned-dma` / `--no-pinned-dma` | `ON` | Activa o desactiva buffers fijados (`cudaHostRegister`) para DMA PCIe |
| `--temp <float>` | `0.7` | Temperatura de muestreo |
| `--top-k <int>` | `40` | Límite top-k |
| `--top-p <float>` | `0.95` | Umbral nucleus top-p |
| `--min-p <float>` | `0.05` | Piso dinámico min-p (filtra tokens con `prob < min_p * max_prob`) |
| `--repeat-penalty <float>` | `1.1` | Penalización por repetición (`1.0` desactiva) |
| `--repeat-last-n <int>` | `64` | Ventana de tokens recientes para penalización por repetición |
| `--seed <uint64>` | `0` *(aleatoria)* | Semilla PRNG explícita para muestreo reproducible |
| `--greedy` | `off` | Decodificación determinista argmax (`temp=0`) |
| `--chat` | `auto` | Formatea el prompt con la plantilla detectada automáticamente |
| `--chat-template <nombre>` | `auto` | Forzar plantilla: `auto`, `chatml`, `llama3`, `mistral`, `deepseek`, `harmony`, `granite`, `ling` |
| `--no-chat` | `off` | Desactiva el formato automático de plantilla de chat |
| `--expert-profile-tokens <N>` | `128` | Tokens a perfilar antes de promover expertos calientes a VRAM (`0` desactiva) |
| `--expert-map-save <ruta>` | *(ninguna)* | Guarda el mapa de frecuencia de expertos calientes |
| `--expert-map-load <ruta>` | *(ninguna)* | Carga un mapa de expertos pre-calibrado al iniciar |
| `--draft-model <ruta>` | *(ninguna)* | Modelo denso pequeño en VRAM para decodificación especulativa |
| `--draft-steps <K>` | `4` | Tokens borrador verificados en paralelo por ronda |
| `--draft-vram-budget <MB>` | `auto` | Reserva de VRAM para el modelo borrador especulativo |
| `--gpu-device <idx>` | `0` | Índice del dispositivo GPU |
| `-t, --threads <N>` | `0` *(auto)* | Límite de hilos CPU (`0` = detecta núcleos físicos para evitar saturar SMT) |
| `--backend <modo>` | `auto` | Selección de backend: `auto` (`CUDA0` → `Vulkan0` → `CPU`), `cuda`, `vulkan` o `cpu` |
| `--cpu` | `off` | Fuerza ejecución en CPU `ggml` (alias de `--backend cpu`) |
| `--benchmark` | `off` | Muestra telemetría por token y resumen agregado (Disco/PCIe/GPU) |
| `--synthetic-moe` | `off` | Genera y mide un modelo GGUF sintético Qwen MoE |
| `--synthetic-dense` | `off` | Genera y mide un modelo GGUF sintético denso |
| `--serve` | `off` | Inicia el servidor HTTP/1.1 + SSE compatible con OpenAI |
| `--profile <nombre>` | *(ninguno)* | Perfil preconfigurado: `ide` \| `agentic` (KV `Q4_0` RAM, `batch=512`, `spec-ngram`, `dyn-experts`, `max_concurrent=1`; flags posteriores sobrescriben) |
| `--host <addr>` | `127.0.0.1` | Dirección IP de escucha |
| `--port <port>` | `8080` | Puerto de escucha |
| `--api-key <key>` | *(ninguna)* | Exige `Authorization: Bearer <key>` en `/v1/*` |
| `--cors-origin <origin>` | `*` | Valor del encabezado `Access-Control-Allow-Origin` |
| `--no-prefix-cache` | `off` | Desactiva la reutilización de prefijo común (LCP) en modo servidor |
| `--unified-kv` / `--no-unified-kv` | `on` | Comparte un pool unificado de caché KV en RAM entre slots concurrentes |
| `--max-concurrent`, `--parallel <N>` | `1` | Slots de inferencia concurrentes (`1..16`) |
| `--max-queue-size <N>` | `32` | Máximo de peticiones FIFO en espera antes de responder HTTP `429` |
| `--queue-timeout-ms <ms>` | `60000` | Tiempo máximo de espera en cola FIFO antes de responder HTTP `503` |
| `--kv-slots <N>` | `2` | Slots multi-turno en RAM para caché de prefijos (`0`/`1` = slot único) |
| `--kv-checkpoints <N>` | `32` | Intervalo de *Context Checkpoints* en tokens (`0` desactiva) |
| `--kv-cache-dir <ruta>` | `auto` | Persistencia de snapshots KV en `<ruta>/<modelo>-<hash16>` (`auto` = `/dev/shm/onion-gguf-kv` si `>= 80 MB/s`, `none` = off) |
| `--clear-cache` | `off` | Limpia snapshots KV del modelo activo al arrancar (o todo `--kv-cache-dir` si no se pasa modelo) |
| `--clear-cache-only` | `off` | Limpia todos los snapshots KV (incluyendo subdirectorios por modelo) en `--kv-cache-dir` y sale con código `0` |
| `--speculative-ngram` / `--no-speculative-ngram` | `off` | Activa decodificación especulativa Prompt Lookup N-gram (`0 MB` VRAM extra) |
| `--draft-max <N>` | `5` | Máximo de tokens candidatos N-gram por ronda (`1..16`) |
| `--dynamic-expert-cache` / `--no-dynamic-expert-cache` | `off` | Promueve expertos MoE calientes de RAM/disco hacia VRAM entre turnos inactivos |
| `--reasoning-format <fmt>` | `deepseek` | Formato de pensamiento: `deepseek` (`reasoning_content`) o `none` (crudo en `content`) |
| `--prefill-batch-size <N>` | `512` | Tamaño de lote físico de prefill |
| `--eval-batch-size <N>` | `2048` | Tamaño de lote lógico de evaluación |
| `--vram-headroom-mb <MB>` | `250` | VRAM reservada por debajo de la VRAM libre autodetectada |
| `--ram-headroom-mb <MB>` | `2048` | RAM reservada por debajo de `MemAvailable` para el presupuesto automático |
| `--tier-policy <modo>` | `auto` | Alias de `--weights-tier` (`auto`/`vram`/`ram`/`disk`) |
| `--tier2-compute <modo>` | `auto` | Cómputo de expertos del Tier 2 (en RAM): `auto`/`cpu` (AVX2, sin PCIe) o `gpu-stream` |
| `--nvme-ring-mb <MB>` | `0` | Tamaño del ring de staging `io_uring` para expertos del Tier 3 en disco |
| `--batch-size <N>` | `512` | Fija el lote de prefill (y eleva el de evaluación acorde) |
| `--fuse-moe-decode` / `--no-fuse-moe-decode` | `on` | Ruta de decode fusionada `ggml_mul_mat_id` (desactivar para forzar bucle por experto) |
| `--hybrid-prefill-threshold <N>` | `32` | Lotes ≥ N ejecutan expertos MoE en RAM en CPU-AVX2 (`0` = off) |
| `--config <archivo.json>` | *(ninguno)* | Carga valores por defecto desde un JSON (los flags CLI tienen prioridad) |
| `--system <texto>` | *(ninguno)* | Prompt de sistema para `--chat` / `-i` / `--agent` |
| `--no-think` | `off` | Desactiva el modo de razonamiento (thinking) |
| `--chat-template-file <ruta>` | *(ninguno)* | Carga una plantilla de chat externa `.jinja` / `.txt` |
| `--mmap` / `--no-mmap` / `--pinned` | `mmap` | Cargador de pesos: `mmap` perezoso (defecto), `io_uring` O_DIRECT (`--no-mmap`) o RAM fijada (`--pinned`) |
| `--agent` | `off` | Modo agéntico: bucle de tool-calling nativo (implica `--chat`) |
| `--mcp-config <archivo>` | *(ninguno)* | Conecta servidores MCP desde JSON (`{"mcpServers": {...}}`) |
| `--auto-approve` | `off` | Omite la aprobación `[y/N/a]` para `bash` / `write_file` / `edit_file` |
| `--workspace <dir>` | `.` | Directorio raíz al que se confinan las herramientas de archivos |
| `--max-agent-steps <N>` | `12` | Máximo de pasos del agente por tarea |
| `--tool-timeout-ms <ms>` | `30000` | Timeout de cada llamada a la herramienta `bash` |
| `-v, --verbose` | `off` | Imprime logs HTTP, prefill, estado del parser y métricas en `stderr` |
| `-q, --quiet` | `off` | Silencia la barra de progreso (`--pinned`) y el spinner de prefill en `stderr` (solo activos si `stderr` es TTY; nunca ensucian `stdout`) |
| `--log-tokens` / `--no-log-tokens` | `auto` | Muestra `[AI Think]`, `[AI Out]` y `[AI Tool]` en vivo en `stderr` (activo con `-v`) |
| `--chat`, `-i` | `off` | Chat interactivo multi-turno en terminal (`/clear`, `/stats`, `/exit`) |
| `-h, --help` | — | Muestra la ayuda |

---

## 3. Ejemplos de Uso CLI

### Carga Nativa de GGUFs Divididos (*Multi-Shard*, `*-00001-of-0000N.gguf`)
Los modelos GGUF divididos cargan de forma nativa sin necesidad de ejecutar `llama-gguf-split --merge` ni duplicar ~23–24 GB en disco:
- Pasa siempre el **primer shard** (`*-00001-of-0000N.gguf`) en `-m`.
- Mantén todos los shards (`00001..0000N`) en la **misma carpeta** y conserva sus nombres originales.
- La detección automática combina el patrón del nombre con los metadatos `split.count` / `split.no` del header GGUF, despachando cada lectura por tensor (`mmap`, `io_uring` `O_DIRECT` y tabla PLE de `qwen4exp`) al shard correspondiente.

```bash
./onion-gguf-cli \
  -m /models/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00001-of-00002.gguf \
  --kv-type q8_0 --ctx-size 8192 --pinned --chat -n 512
```

> **Progreso interactivo en `stderr`:** Si `stderr` es una TTY (y no se pasa `-q`/`--quiet`), la precarga `--pinned` muestra una barra de progreso en la misma línea (`\r`, MiB y `%`) y el prefill muestra un spinner con el tiempo transcurrido que se limpia (`\r\033[K`) antes del primer token, sin ensuciar `stdout`.

### Chat Interactivo Híbrido GPU + RAM (`gpt-oss-20b-MXFP4`, `11.709 tok/s` en 4 GB VRAM)
```bash
./build-cuda/onion-gguf-cli \
  -m ../gpt-oss-20b-MXFP4.gguf \
  --vram-budget 3500 --kv-type q4_0 --threads 4 --ctx-size 8192 --chat -n 512
```

### Modo CPU Puro Zero-Copy (`0.000 ms` DMA, `7.30–7.98 tok/s`)
```bash
./build-cuda/onion-gguf-cli \
  -m ../gpt-oss-20b-MXFP4.gguf \
  --backend cpu --threads 4 --ctx-size 8192 --chat -n 512
```

### Streaming desde NVMe (`io_uring` + `O_DIRECT`)
```bash
./build-cuda/onion-gguf-cli \
  -m ../modelo-moe-grande.gguf \
  --vram-budget 3500 --ram-budget 8192 --threads 4 --chat
```

### Benchmark y Perfilado de Tiers (`--benchmark`)
```bash
./build-cuda/onion-gguf-cli \
  -m ../gpt-oss-20b-MXFP4.gguf \
  --vram-budget 3500 --kv-type q4_0 --threads 4 --greedy --benchmark -n 96 \
  -p "<|start|>user<|message|>Write a Python binary search function with explanation.<|end|><|start|>assistant<|channel|>final<|message|>"
```

### Fijado 100% en VRAM (Baja Latencia)
```bash
./build/onion-gguf-cli \
  -m /ruta/al/Qwen2.5-Coder-3B-Instruct-Q4_K_M.gguf \
  -p "Write a C++20 function to check if a number is prime:" \
  --vram-budget 6500 --chat -n 64 --greedy --benchmark
```

### Contexto Largo `Q8_0` con Offload a Disco
```bash
./build/onion-gguf-cli \
  -m /ruta/al/Qwen2.5-Coder-3B-Instruct-Q4_K_M.gguf \
  -p "Cuenta del 1 al 10:" \
  --vram-budget 6500 --ctx-size 32768 --kv-type q8_0 \
  --kv-offload-disk --kv-offload-dir /tmp --chat -n 32 --greedy --benchmark
```

### Ajuste y Perfiles para GPU NVIDIA de 4 GB (Quadro T2000 / Turing `sm_75`)
Reserva ~800 MiB para el compositor gráfico y buffers scratch de CUDA (`--vram-budget 3200`), eligiendo el perfil según tu RAM y almacenamiento:
```bash
# 1. Qwen4-35B-A3B Híbrido Gated-DeltaNet + PLE sin VRAM (4 GB VRAM -> 12.384 tok/s, 3.23x vs LM Studio):
./build-cuda/onion-gguf-cli \
  -m /ruta/al/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf \
  -p "Define io_uring en una sola oración clara:" \
  --vram-budget 3200 --ram-budget 20000 --experts-preload auto \
  --kv-offload vram --kv-type q8_0 --flash-attn --chat -n 64 --greedy --benchmark

# 2. Perfil Turbo VRAM + RAM Fijada (4 GB VRAM + 32–46 GB RAM -> 7.444 tok/s en 30B MoE):
./build-cuda/onion-gguf-cli \
  -m /ruta/al/Qwen3-30B-A3B-Q4_K_M.gguf \
  -p "Explica cómo funciona io_uring en Linux:" \
  --vram-budget 3200 --ram-budget 20000 --experts-preload auto \
  --kv-offload vram --kv-type q8_0 --flash-attn --chat -n 64 --greedy --benchmark

# 2. Perfil Contexto Largo 32k–64k en 4 GB VRAM (34 MiB VRAM para KV + DMA RAM fijada):
./build-cuda/onion-gguf-cli \
  -m /ruta/al/Qwen3-30B-A3B-Q4_K_M.gguf \
  -p "Resume este documento:" \
  --vram-budget 3200 --ctx-size 32768 --kv-offload ram --kv-type q8_0 --flash-attn --chat -n 64 --benchmark

# 3. Perfil Cero-RAM / Streaming NVMe Puro (equipos con 8–16 GB RAM -> 1.021 tok/s en 30B MoE):
./build-cuda/onion-gguf-cli \
  -m /ruta/al/Qwen3-30B-A3B-Q4_K_M.gguf \
  -p "Explica cómo funciona io_uring en Linux:" \
  --vram-budget 3200 --ram-budget 0 --experts-preload vram \
  --kv-offload vram --kv-type q8_0 --flash-attn --chat -n 64 --greedy --benchmark
```

**Resultados en NVIDIA Quadro T2000 (4 GB VRAM, `sm_75`) — Modelos MoE e Híbridos Grandes (`--vram-budget 3200`, `FlashAttn=ON`, `q8_0`):**

| Motor / Perfil | Avg Disk Read | Avg PCIe DMA | Avg GPU Compute | Throughput |
| :--- | :--- | :--- | :--- | :--- |
| **AirLLM** *(línea base PyTorch capa por capa)* | — | — | — | `~0.02–0.05 tok/s` |
| **LM Studio / `llama.cpp`** *(referencia MoE 35B offload parcial)* | — | — | — | `3.83 tok/s` |
| **`onion-gguf` Vulkan0 + HDD** (`Qwen3-30B-A3B-Q4_K_M`) | `12033.29 ms` | `833.29 ms` | `650.85 ms` | `0.073 tok/s` |
| **`onion-gguf` CUDA0 + NVMe Cero-RAM** (`Qwen3-30B-A3B`, `--ram-budget 0`) | `840.50 ms` | `3.18 ms` | `128.01 ms` | **1.021 tok/s** |
| **`onion-gguf` CUDA0 + KV RAM 32k** (`Qwen3-30B-A3B`, `--ctx-size 32768 --kv-offload ram`) | `918.43 ms` | `3.55 ms` | `137.23 ms` | **0.936 tok/s** |
| **`onion-gguf` CUDA0 + Turbo RAM Fijada** (`Qwen3-30B-A3B-Q4_K_M`, 18 GB) | **`0.000 ms`** | **`2.50 ms`** | **`125.90 ms`** | **7.444 tok/s** *(1.94× vs LM Studio)* |
| **`onion-gguf` CUDA0 + PLE Cero-VRAM** (`Qwen4-35B-A3B-AD-IQ2_XS`, 256 expertos + 11 GiB PLE en disco) | **`0.389 ms`** *(PLE `io_uring`)* | **`1.68 ms`** | **`73.49 ms`** | **12.384 tok/s** *(**3.23× vs LM Studio**)* |

**Resultados en AMD Radeon RX 580 (`RADV POLARIS10`, 8 GB VRAM) — `Qwen2.5-Coder-3B-Instruct-Q4_K_M` (`--vram-budget 6000 --kv-offload vram --greedy`, `[Static Graph: ON]`, `KV Cache: f16 (auto)`):**
- **Rendimiento:** **48.402 tok/s** (`Avg GPU Compute: 19.390 ms/tok`, `Avg Wall Time: 20.660 ms/tok`)

### Streaming Híbrido por Capas (Simulación de GPU de 4 GB)
```bash
./build/onion-gguf-cli \
  -m /ruta/al/Qwen2.5-Coder-3B-Instruct-Q4_K_M.gguf \
  -p "Hola" --vram-budget 1100 -n 16 --greedy --benchmark
```

---

## 4. Servidor HTTP/1.1 + SSE Compatible con OpenAI

Inicia el servidor una vez para fijar capas en VRAM y mantener `io_uring` listo entre peticiones (o usa `--profile ide` para Zed y agentes de código):

```bash
# Perfil rápido para Zed / IDE agéntico (max_concurrent=1 evita contención DDR4 en peticiones auxiliares)
./build-cuda/onion-gguf-cli --profile ide \
  -m /ruta/al/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf \
  --vram-budget 3500 --port 8080 -v

# Configuración manual del servidor
./build/onion-gguf-server \
  -m /ruta/al/Qwen2.5-Coder-3B-Instruct-Q4_K_M.gguf \
  --vram-budget 6500 --host 0.0.0.0 --port 8080 \
  --cors-origin "*" --ctx-size 8192 --kv-type f16
```

### Endpoints

| Método y Ruta | Autenticación | Descripción |
| :--- | :--- | :--- |
| `OPTIONS *` | Omitida | Respuesta inmediata `204 No Content` CORS preflight (`Access-Control-Max-Age: 86400`) |
| `GET /health` | Opcional | Devuelve backend, capas fijadas, `active_requests`, `max_concurrent`, `queued_requests`, `max_queue_size`, `unified_kv`, `kv_checkpoints` |
| `GET /v1/models` | Opcional | Lista de modelos en formato OpenAI |
| `GET /v1/cache/stats` | Opcional | Estadísticas de tokens cacheados, `Pinned Slot #0` (`tokens`, `has_tools`), checkpoints, `--kv-cache-dir` y `DynamicExpertCache` |
| `POST /v1/cache/clear` | Opcional | Limpia caché KV/prefijos/checkpoints/`Pinned Slot #0` y archivos en `--kv-cache-dir` (`409 Conflict` si hay peticiones activas/encoladas) |
| `POST /v1/chat/completions` | Opcional | Completaciones multi-turno con `reasoning_content`, `tool_calls` (JSON/Qwen-XML/Harmony), `max_completion_tokens` (default `4096`) y `usage` en SSE |
| `POST /v1/completions` | Opcional | Completaciones de texto (JSON o SSE con `usage`) |

### Ejemplos con `curl`

**Respuesta JSON síncrona:**
```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "onion-gguf",
    "messages": [{"role": "user", "content": "Cuenta del 1 al 5:"}],
    "max_tokens": 32,
    "temperature": 0.0
  }'
```

**Streaming SSE:**
```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "onion-gguf",
    "messages": [{"role": "user", "content": "Hola!"}],
    "stream": true,
    "max_tokens": 64
  }'
```

### Conexión desde Open WebUI, Cline, Roo Code, OpenCode o WebUIs en Red Local (LAN)
1. Ejecuta el servidor con `--host 0.0.0.0 --port 8080 --cors-origin "*"` (o especifica `--cors-origin http://localhost:5173`).
2. Configura la URL base de OpenAI en tu cliente como `http://<ip-servidor>:8080/v1` y el modelo `onion-gguf`.
3. Todas las respuestas (`204`, `200`, `401`, `404`, `429`, `500` y `text/event-stream`) incluyen encabezados CORS completos (`Access-Control-Allow-Methods: GET, POST, OPTIONS`, `Access-Control-Allow-Headers: Content-Type, Authorization, X-Requested-With, Accept, Cache-Control`).
4. **Razonamiento (`reasoning_content`) y Llamadas a Herramientas (`tools` / `tool_calls`):** Los bloques `<think>...</think>` se extraen automáticamente a `reasoning_content` (y `delta.reasoning_content` en SSE), mientras que `tools`, `tool_choice`, mensajes `role: "tool"` y respuestas `<tool_call>...</tool_call>` se mapean de forma nativa a `tool_calls` con `finish_reason: "tool_calls"`.
5. **Control por petición (`reasoning_effort`):** Enviar `"reasoning_effort": "none"` (o `"off"`) en `/v1/chat/completions` desactiva el modo thinking **únicamente para esa petición** sin mutar la configuración del servidor, evitando que un `max_tokens` corto se consuma en `reasoning_content` y deje `content` vacío:
```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"onion-gguf","messages":[{"role":"user","content":"Responde OK"}],"reasoning_effort":"none","max_tokens":16}'
```
6. **Objeto `timings`:** Tanto `/v1/chat/completions` como `/v1/completions` incluyen un objeto `timings` estilo `llama.cpp` junto a `usage` en respuestas JSON normales y en el chunk final SSE para facilitar benchmarks sin depender de `-v`:
```json
"timings": {
  "prompt_n": 24, "prompt_ms": 48.20, "prompt_per_second": 497.93,
  "predicted_n": 16, "predicted_ms": 340.50, "predicted_per_second": 46.99,
  "cache_n": 18
}
```

---

## 5. Caché KV, RoPE y Reutilización de Prefijos

- **Fijado Estático de Capas (`VramLayerCache`):** Las capas `0..K-1` permanecen fijas en un único `ggml_backend_buffer_t` en VRAM. Las capas `K..N-1` se transmiten en paralelo con un búfer circular doble (`PinnedHostPool` + `VramRingBuffer`).
- **Offload a Disco (`--kv-offload-disk`):** Abre un archivo temporal inmediatamente desenlazado (`mkostemp` + `unlink`) en `--kv-offload-dir` con `O_DIRECT`, manteniendo solo 1 capa KV activa en VRAM (`2.12 MiB` para `Qwen2.5-3B` con `ctx=4096 q8_0`).
- **Reutilización de Prefijo Común (LCP):** `KvCache` registra `cached_tokens_` entre peticiones. En conversaciones multi-turno, `match_prefix()` conserva `0..P-1` (evaluando siempre al menos 1 token para obtener logits frescos), `truncate_to(P)` rebobina limpiamente si se edita un mensaje previo, y `usage.prompt_tokens_details.cached_tokens` reporta los tokens reutilizados.

---

## 6. Arquitecturas Soportadas y Modelos Probados

> **Nota:** Las arquitecturas `gemma` / `gemma2` / `gemma3` están **explícitamente excluidas**.

| GGUF `general.architecture` | Familias / Modelos Probados | Características Clave de Kernels y Grafo | Plantilla `--chat` Auto-Detectada |
| :--- | :--- | :--- | :--- |
| **`qwen2` / `qwen2moe`** | Qwen2.5 Denso (`0.5B`–`72B`, Coder, Math), Qwen2.5-MoE (`Qwen2.5-Coder-3B-Instruct-Q4_K_M`) | GQA, sesgos QKV (`attn_{q,k,v}.bias`), RoPE NEOX (`freq_base=1e6`), escalado YaRN RoPE, volcado denso en 3 niveles (`VRAM → RAM Fijada → Disco io_uring`), expertos compartidos con compuerta (`qwen2moe`) | `chatml` (`<\|im_start\|>...<\|im_end\|>`) |
| **`qwen3` / `qwen3moe`** | Qwen3 Denso y MoE (`Qwen3-30B-A3B-Q4_K_M`, 128 expertos, `top_k=8`) | QK-Norm por cabeza (`attn_{q,k}_norm`), GQA, RoPE NEOX, FlashAttention (`ggml_flash_attn_ext`), `ExpertTierCache` en 3 niveles, perfilado de expertos calientes | `chatml` (`<\|im_start\|>...<\|im_end\|>`) |
| **`qwen4exp`** | Qwen4 Híbrido (`Qwen4-35B-A3B-Uncensored-AD-IQ2_XS`, 256 expertos + 11 GiB PLE) | Híbrido Gated-DeltaNet SSM (`ggml_ssm_conv` + `ggml_gated_delta_net_ext`, compuerta sigmoide) + Atención Completa con Compuerta + Hyper-Connections `GatedResidual` de 4 flujos + **búsqueda PLE bajo demanda por `io_uring` con 0 MiB en VRAM** en `blk.1` | `chatml` (`<\|im_start\|>...<\|im_end\|>`) |
| **`gpt-oss`** | OpenAI `gpt-oss-20b` (32 expertos), `gpt-oss-120b` (128 expertos) | Expertos nativos `GGML_TYPE_MXFP4`, SwiGLU acotado (`ggml_swiglu_oai`), sesgos de router y por experto, Attention Sinks (`ggml_flash_attn_ext_set_sinks`), SWA alternado (`window=128`), YaRN RoPE | `harmony` (`<\|start\|>role<\|message\|>...<\|end\|>`) |
| **`bailingmoe` / `bailingmoe2`** | InclusionAI Ling (`Ling-Lite`, `Ling-Plus`, `Ling-2.0`, 64/256 expertos) | QK-Norm por cabeza, RoPE NEOX parcial (`rope.dimension_count`), enrutamiento sigmoide con sesgo `exp_probs_b`, expertos compartidos residentes (`ffn_*_shexp`) | `ling` (`<role>HUMAN</role>...<\|role_end\|>`) o `chatml` |
| **`bailingmoe3`** | Ling 3.0 (`Ling-3.0-tiny`, híbrido KDA + MLA) | Capa recurrente Gated KDA + Multi-Head Latent Attention (KV comprimida), router sigmoide, expertos compartidos residentes | `ling` / `chatml` |
| **`granitemoe` / `granitemoehybrid`** | IBM Granite 3.x MoE y Granite 4.0 Híbrido | `embedding_scale`, `residual_scale`, `attention.scale`, `1 / logit_scale`, NoPE (`rope.type=none`), Mamba-2 SSM (`ggml_ssm_conv` + `ggml_ssm_scan`) híbrido MoE + expertos compartidos | `granite` (`<\|start_of_role\|>...<\|end_of_role\|>...<\|end_of_text\|>`) |
| **`llama` / `mistral`** | Llama 3.x, Mistral / Mixtral densos con GQA | RoPE estándar/NEOX, GQA, FlashAttention, volcado denso en 3 niveles (`VRAM → RAM Fijada → Disco io_uring`) | `llama3` (`<\|start_header_id\|>`) / `mistral` (`[INST]`) |
| **`granite` / `granitehybrid`** | IBM Granite denso e híbrido | `embedding_scale`, `residual_scale`, RoPE NoPE/NEOX, Mamba-2 SSM híbrido denso | `granite` |
| **`cohere` / `command-r`** | Cohere Command-R | `logit_scale` multiplicativo, GQA, RoPE NEOX | `chatml` |
| **`phi3` / `phi4`** | Phi-3 / Phi-4 densos | GQA, RoPE parcial/NEOX, QKV fusionado | `chatml` |
| **`deepseek2`** | Estilo DeepSeek-V2 | MLA (KV comprimida), RoPE NEOX | `chatml` |

---

## 7. Suite de Pruebas y Auditoría de Memoria

```bash
ctest --test-dir build-cuda --output-on-failure -V
```

Las 13 suites (`phase1_phase2`, `phase3_moe`, `phase5_generation`, `phase6_server`, `phase7_prefix_cache`, `phase8_speculative`, `phase9_qwen4exp`, `phase10_gpt_oss`, `phase11_ling_granite`, `phase12_qwen25`, `phase13_mmap_hybrid_bailing3`, `agent_tools`, `agent_mcp`) verifican exactitud funcional, balance de descriptores `/proc/self/fd` y balance de heap `mallinfo2()` (`0` fugas).
