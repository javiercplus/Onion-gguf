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
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DONION_GGUF_CUDA=ON -DONION_GGUF_VULKAN=OFF
cmake --build build-cuda -j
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
| `-m, --model <ruta>` | *(obligatorio)* | Ruta al archivo `.gguf` |
| `-p, --prompt <texto>` | `"Hello onion-gguf"` | Prompt de entrada para inferencia CLI |
| `-n, --n-predict <N>` | `64` | Número máximo de tokens a generar |
| `--vram-budget <MB>` | `3500` | Presupuesto máximo de VRAM en MiB; fija capas `0..K-1` y transmite `K..N-1` |
| `--ctx-size <N>` | `4096` | Tamaño de ventana de contexto KV (probado hasta `32768+`) |
| `--kv-type <f16\|q8_0>` | `f16` | Tipo de cuantización de la caché KV (`q8_0` reduce VRAM/disco a la mitad; ruta rápida nativa `Q8_0` en CUDA) |
| `--kv-offload-disk` | `off` | Vuelca bloques KV por capa a un archivo temporal `O_DIRECT` (`--kv-offload-nvme` alias compatible) |
| `--kv-offload-dir <ruta>` | `/tmp` | Directorio/punto de montaje para volcado KV en disco (ej. `/mnt/nvme/tmp`) |
| `--temp <float>` | `0.7` | Temperatura de muestreo |
| `--top-k <int>` | `40` | Límite top-k |
| `--top-p <float>` | `0.9` | Umbral nucleus top-p |
| `--greedy` | `off` | Decodificación determinista argmax (`temp=0`) |
| `--chat` | `auto` | Envuelve el prompt en ChatML (`<\|im_start\|>user\n...\n<\|im_start\|>assistant\n`) |
| `--no-chat` | `off` | Desactiva ChatML automático incluso si existe `tokenizer.chat_template` |
| `--gpu-device <idx>` | `0` | Índice del dispositivo GPU |
| `--backend <modo>` | `auto` | Selección de backend: `auto` (`CUDA0` → `Vulkan0` → `CPU`), `cuda`, `vulkan` o `cpu` |
| `--cpu` | `off` | Fuerza ejecución en CPU `ggml` (alias de `--backend cpu`) |
| `--benchmark` | `off` | Muestra telemetría por token y resumen agregado (Disco/PCIe/GPU) |
| `--synthetic-moe` | `off` | Genera y mide un modelo GGUF sintético Qwen MoE |
| `--synthetic-dense` | `off` | Genera y mide un modelo GGUF sintético denso |
| `--serve` | `off` | Inicia el servidor HTTP/1.1 + SSE compatible con OpenAI |
| `--host <addr>` | `127.0.0.1` | Dirección IP de escucha |
| `--port <port>` | `8080` | Puerto de escucha |
| `--api-key <key>` | *(ninguna)* | Exige `Authorization: Bearer <key>` en `/v1/*` |
| `--cors-origin <origin>` | `*` | Valor del encabezado `Access-Control-Allow-Origin` |
| `--no-prefix-cache` | `off` | Desactiva la reutilización de prefijo común (LCP) en modo servidor |
| `-h, --help` | — | Muestra la ayuda |

---

## 3. Ejemplos de Uso CLI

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

### Ajuste para GPU NVIDIA de 4 GB (Quadro T2000 / Turing `sm_75`)
Reserva ~800 MiB para el compositor gráfico y buffers scratch de CUDA (`--vram-budget 3200`), y usa `--kv-type q8_0` para activar la ruta rápida nativa `Q8_0` FlashAttention en CUDA junto con DMA PCIe sin copias (`cudaHostRegister`):
```bash
# Fijado 100% en VRAM para modelos <= 3B Q4_K_M:
./build-cuda/onion-gguf-cli \
  -m /ruta/al/Qwen2.5-Coder-3B-Instruct-Q4_K_M.gguf \
  -p "Escribe una función en C++20 para verificar números primos:" \
  --backend cuda --vram-budget 3200 --ctx-size 4096 --kv-type q8_0 --chat -n 64 --greedy --benchmark

# Streaming híbrido NVMe/SSD para modelos 7B+ / 30B MoE en 4 GB de VRAM:
./build-cuda/onion-gguf-cli \
  -m /ruta/al/Qwen3-30B-A3B-Q4_K_M.gguf \
  -p "Explica cómo funciona io_uring en Linux:" \
  --backend cuda --vram-budget 3200 --ctx-size 8192 --kv-type q8_0 --kv-offload-disk --chat -n 32 --greedy --benchmark
```

**Resultados en NVIDIA Quadro T2000 (4 GB VRAM, `sm_75`) — `Qwen3-30B-A3B-Q4_K_M` (18 GB MoE, `93.75%` ahorro I/O):**

| Configuración | Avg Disk Read | Avg PCIe DMA | Avg GPU Compute | Throughput |
| :--- | :--- | :--- | :--- | :--- |
| **Vulkan0 + HDD (`/dev/sda1`)** | `12033.289 ms` | `833.292 ms` | `650.846 ms` | **0.073 tok/s** |
| **CUDA0 (`PinnedDMA=ON`) + HDD** | `14172.437 ms` | `8.714 ms` | `193.373 ms` | **0.069 tok/s** |
| **CUDA0 (`PinnedDMA=ON`) + NVMe** | `1023.359 ms` | `3.876 ms` | `170.435 ms` | **0.810 tok/s** |

### Streaming Híbrido por Capas (Simulación de GPU de 4 GB)
```bash
./build/onion-gguf-cli \
  -m /ruta/al/Qwen2.5-Coder-3B-Instruct-Q4_K_M.gguf \
  -p "Hola" --vram-budget 1100 -n 16 --greedy --benchmark
```

---

## 4. Servidor HTTP/1.1 + SSE Compatible con OpenAI

Inicia el servidor una vez para fijar capas en VRAM y mantener `io_uring` listo entre peticiones:

```bash
./build/onion-gguf-server \
  -m /ruta/al/Qwen2.5-Coder-3B-Instruct-Q4_K_M.gguf \
  --vram-budget 6500 --host 0.0.0.0 --port 8080 \
  --cors-origin "*" --ctx-size 8192 --kv-type f16
```

### Endpoints

| Método y Ruta | Autenticación | Descripción |
| :--- | :--- | :--- |
| `OPTIONS *` | Omitida | Respuesta inmediata `204 No Content` CORS preflight (`Access-Control-Max-Age: 86400`) |
| `GET /health` | Opcional | Devuelve `{"status":"ok","backend":"Vulkan0","pinned_layers":36,"total_layers":36}` |
| `GET /v1/models` | Opcional | Lista de modelos en formato OpenAI |
| `POST /v1/chat/completions` | Opcional | Completaciones ChatML multi-turno (`stream: true` SSE o JSON síncrono) |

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

### Conexión desde Open WebUI, Chatbox o WebUIs en Red Local (LAN)
1. Ejecuta el servidor con `--host 0.0.0.0 --port 8080 --cors-origin "*"` (o especifica `--cors-origin http://localhost:5173`).
2. Configura la URL base de OpenAI en tu cliente como `http://<ip-servidor>:8080/v1` y el modelo `onion-gguf`.
3. Todas las respuestas (`204`, `200`, `401`, `404`, `429`, `500` y `text/event-stream`) incluyen encabezados CORS completos (`Access-Control-Allow-Methods: GET, POST, OPTIONS`, `Access-Control-Allow-Headers: Content-Type, Authorization, X-Requested-With, Accept, Cache-Control`).

---

## 5. Caché KV, RoPE y Reutilización de Prefijos

- **Fijado Estático de Capas (`VramLayerCache`):** Las capas `0..K-1` permanecen fijas en un único `ggml_backend_buffer_t` en VRAM. Las capas `K..N-1` se transmiten en paralelo con un búfer circular doble (`PinnedHostPool` + `VramRingBuffer`).
- **Offload a Disco (`--kv-offload-disk`):** Abre un archivo temporal inmediatamente desenlazado (`mkostemp` + `unlink`) en `--kv-offload-dir` con `O_DIRECT`, manteniendo solo 1 capa KV activa en VRAM (`2.12 MiB` para `Qwen2.5-3B` con `ctx=4096 q8_0`).
- **Reutilización de Prefijo Común (LCP):** `KvCache` registra `cached_tokens_` entre peticiones. En conversaciones multi-turno, `match_prefix()` conserva `0..P-1` (evaluando siempre al menos 1 token para obtener logits frescos), `truncate_to(P)` rebobina limpiamente si se edita un mensaje previo, y `usage.prompt_tokens_details.cached_tokens` reporta los tokens reutilizados.

---

## 6. Suite de Pruebas y Auditoría de Memoria

```bash
ctest --test-dir build --output-on-failure -V
```

Las 5 suites (`phase1_phase2`, `phase3_moe`, `phase5_generation`, `phase6_server`, `phase7_prefix_cache`) verifican exactitud funcional, balance de descriptores `/proc/self/fd` y balance de heap `mallinfo2()` (`0` fugas).
