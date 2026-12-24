// Copie este arquivo para config.h (mesma pasta) e preencha. O config.h fica fora do git.
#pragma once

// ---------- Rede ----------
#define WIFI_SSID "nome-da-rede"      // o ESP32 só usa 2,4 GHz
#define WIFI_PASSWORD "senha-da-rede"

// IP do PC na rede LOCAL (`ipconfig`; o ESP32 não entra na Tailscale). Sem HTTPS.
// Reserve esse IP no roteador: se ele mudar, o monitor fica OFFLINE.
// Direto no backend, use a porta: "http://IP-DO-PC:8000/api/monitor/status"
#define DISTOPIA_URL "http://IP-DO-PC/api/monitor/status"
// O mesmo valor de DISTOPIA_MONITOR_TOKEN no backend/.env
#define DISTOPIA_TOKEN "troque-por-um-texto-longo-e-aleatorio"

// ---------- Ritmo ----------
#define POLL_IDLE_MS 1500       // intervalo de consulta parada
#define POLL_BUSY_MS 500        // intervalo enquanto ela trabalha
#define OFFLINE_AFTER_MS 5000   // sem resposta por este tempo = OFFLINE

// ---------- Hardware ----------
#define OLED_SDA 21
#define OLED_SCL 22
#define OLED_ADDR 0x3C
#define VRAM_TOTAL_MB 8192      // RX 7600
