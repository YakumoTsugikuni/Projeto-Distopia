// Rede: Wi-Fi e consulta à Distopia numa tarefa própria (núcleo 0).
// HTTPClient.GET() bloqueia até o tempo limite (justo quando o servidor caiu);
// por isso ele nunca roda no loop(), que só desenha.
#pragma once
#include <Arduino.h>
#include <WiFi.h>
#include <HTTPClient.h>
#include "config.h"

enum LinkStatus { LINK_NO_WIFI, LINK_NO_SERVER, LINK_REFUSED, LINK_OK };

struct Telemetry {
  char state[12] = "IDLE";
  char model[21] = "";
  char tool[21] = "";
  bool ollama = false;
  bool loaded = false;
  float tps = 0;
  long tok = 0, latMs = 0, totalMs = 0;
  int queue = 0, vramMb = 0, gpu = 0, cpu = 0, ram = 0;
};

struct Snapshot {
  Telemetry data;
  LinkStatus link = LINK_NO_WIFI;
  int httpCode = 0;
  unsigned long lastOk = 0;  // 0 = nunca respondeu
};

static Snapshot sharedSnapshot;
static SemaphoreHandle_t snapshotMutex;

// ---------- JSON plano (um objeto, sem aninhamento) ----------

// Ponteiro para o início do valor de "chave", ou nullptr.
static const char *jsonValue(const String &json, const char *key) {
  String needle = String('"') + key + "\":";
  int at = json.indexOf(needle);
  if (at < 0) return nullptr;
  const char *p = json.c_str() + at + needle.length();
  while (*p == ' ') p++;
  return p;
}

static double jsonNumber(const String &json, const char *key) {
  const char *p = jsonValue(json, key);
  return p ? atof(p) : 0;
}

static bool jsonBool(const String &json, const char *key) {
  const char *p = jsonValue(json, key);
  return p && *p == 't';
}

static void jsonText(const String &json, const char *key, char *out, size_t size) {
  const char *p = jsonValue(json, key);
  size_t n = 0;
  if (p && *p == '"')
    for (p++; *p && *p != '"' && n + 1 < size; p++) out[n++] = *p;
  out[n] = '\0';
}

static bool parseTelemetry(const String &body, Telemetry &t) {
  if (!jsonValue(body, "state") || !body.endsWith("}")) return false;
  jsonText(body, "state", t.state, sizeof(t.state));
  jsonText(body, "model", t.model, sizeof(t.model));
  jsonText(body, "tool", t.tool, sizeof(t.tool));
  t.ollama = jsonBool(body, "ollama");
  t.loaded = jsonBool(body, "loaded");
  t.tps = jsonNumber(body, "tps");
  t.tok = jsonNumber(body, "tok");
  t.latMs = jsonNumber(body, "lat_ms");
  t.totalMs = jsonNumber(body, "total_ms");
  t.queue = jsonNumber(body, "queue");
  t.vramMb = jsonNumber(body, "vram_mb");
  t.gpu = jsonNumber(body, "gpu");
  t.cpu = jsonNumber(body, "cpu");
  t.ram = jsonNumber(body, "ram");
  return true;
}

// ---------- Tarefa de rede ----------

static void publish(LinkStatus link, int code, const Telemetry *data) {
  xSemaphoreTake(snapshotMutex, portMAX_DELAY);
  sharedSnapshot.link = link;
  sharedSnapshot.httpCode = code;
  if (data) {
    sharedSnapshot.data = *data;
    sharedSnapshot.lastOk = millis();
  }
  xSemaphoreGive(snapshotMutex);
}

static void networkTask(void *) {
  WiFi.mode(WIFI_STA);
  WiFi.setAutoReconnect(true);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  WiFi.setSleep(false);  // sem economia de energia: respostas mais rápidas
  unsigned long lastBegin = millis();
  bool busy = false;

  for (;;) {
    if (WiFi.status() != WL_CONNECTED) {
      publish(LINK_NO_WIFI, 0, nullptr);
      if (millis() - lastBegin > 15000) {  // a reconexão automática desistiu: recomeça
        WiFi.disconnect();
        WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
        lastBegin = millis();
      }
      vTaskDelay(pdMS_TO_TICKS(250));
      continue;
    }
    lastBegin = millis();

    HTTPClient http;
    http.setConnectTimeout(1500);
    http.setTimeout(2500);
    int code = -1;
    if (http.begin(DISTOPIA_URL)) {
      http.addHeader("X-Monitor-Token", DISTOPIA_TOKEN);
      code = http.GET();
    }
    Telemetry data;
    if (code == 200 && parseTelemetry(http.getString(), data)) {
      publish(LINK_OK, code, &data);
      busy = strcmp(data.state, "IDLE") != 0;
    } else {
      publish(code == 401 || code == 404 ? LINK_REFUSED : LINK_NO_SERVER, code, nullptr);
      busy = false;
    }
    http.end();
    vTaskDelay(pdMS_TO_TICKS(busy ? POLL_BUSY_MS : POLL_IDLE_MS));
  }
}

void linkBegin() {
  snapshotMutex = xSemaphoreCreateMutex();
  xTaskCreatePinnedToCore(networkTask, "distopia-net", 8192, nullptr, 1, nullptr, 0);
}

// Cópia consistente para o desenho.
Snapshot linkRead() {
  xSemaphoreTake(snapshotMutex, portMAX_DELAY);
  Snapshot copy = sharedSnapshot;
  xSemaphoreGive(snapshotMutex);
  return copy;
}
