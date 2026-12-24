# Mini monitor da Distopia (ESP32 + OLED 128x64)

```
agente / Ollama ──eventos──> app/telemetry.py (memória)
Ollama /api/ps  ──VRAM─────>        │
Windows (CPU, RAM) ────────>        │
                     GET /api/monitor/status  (FastAPI, token)
                                    │ Wi-Fi local, HTTP
                     ESP32: núcleo 0 consulta -> núcleo 1 desenha -> OLED
```

## No PC

1. Em `backend/.env`: `DISTOPIA_MONITOR_TOKEN=um-texto-longo-e-aleatorio`
   (no app instalado, o `.env` fica em `%LOCALAPPDATA%\Distopia`, e o app precisa ser gerado de novo).
2. O ESP32 não entra na Tailscale: use o IP local do PC (`ipconfig`, "Endereço IPv4" da rede em que o
   ESP32 está). Onde aparecer `IP-DO-PC`, ponha esse número. Duas opções:
   - **Caddy (expõe só o monitor na rede local)**, acrescentando ao `Caddyfile`:
     ```
     http://IP-DO-PC {
         handle /api/monitor/status {
             reverse_proxy 127.0.0.1:8000
         }
         respond 404
     }
     ```
   - **Sem Caddy:** `DISTOPIA_HOST=0.0.0.0` no `.env` (expõe o app inteiro, com login, na rede local).
3. Libere a porta no Firewall do Windows (rede privada) e **reserve o IP do PC no roteador**: sem a reserva,
   o roteador pode dar outro número ao PC, e aí o `Caddyfile` e o `config.h` apontam para o endereço errado.
4. Reinicie o backend e teste:

```powershell
curl.exe -H "X-Monitor-Token: SEU_TOKEN" http://IP-DO-PC/api/monitor/status
```

Resposta vazia (sem JSON) quer dizer que o Caddy respondeu, mas o `Caddyfile` está com outro IP.

## No ESP32 (Arduino IDE)

1. Copie `distopia_monitor/config.example.h` para `config.h` e preencha Wi-Fi, URL e token.
2. Bibliotecas: Adafruit GFX, Adafruit SSD1306 (ArduinoJson não é necessário).
3. Placa "ESP32 Dev Module", abra `distopia_monitor.ino` e envie.

## Resposta do endpoint

| Campo | Significado |
|---|---|
| `state` | `IDLE`, `THINKING`, `STREAMING`, `RAG`, `MCP`, `TOOL`, `WAIT` (aguarda aprovação), `ERROR` |
| `model`, `loaded`, `ollama` | modelo configurado, se está carregado, se o Ollama responde |
| `tps`, `tok` | velocidade e tokens do trecho atual (ou do último) |
| `lat_ms`, `total_ms` | tempo até o primeiro texto e duração do último turno |
| `queue`, `tool` | turnos em andamento e ferramenta em uso |
| `vram_mb`, `gpu` | VRAM dos modelos do Ollama e % do modelo de conversa na GPU |
| `cpu`, `ram` | uso da máquina, em % |
| `ts` | hora do servidor (Unix) |

`OFFLINE` é decidido pelo ESP32: 5 s sem resposta válida.

Uso de processamento da GPU não é enviado, só a VRAM do Ollama. Chamadas feitas direto ao
Ollama (fora do chat da Distopia) não mudam o estado.
