// Mini monitor da Distopia: ESP32 DevKit + OLED 128x64 I2C (faixa amarela em cima).
// Configuração (Wi-Fi, servidor, token): config.h (copie de config.example.h).
// Bibliotecas: Adafruit GFX e Adafruit SSD1306. Placa: "ESP32 Dev Module".
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>

#include "config.h"
#include "link.h"
#include "eyes.h"

Adafruit_SSD1306 display(128, 64, &Wire, -1, 400000UL, 400000UL);

const unsigned long FRAME_MS = 40;    // 25 quadros por segundo
const unsigned long SLIDE_MS = 320;   // transição entre as telas
enum View { VIEW_EYES, VIEW_INFO };

View view = VIEW_EYES;
unsigned long viewSince = 0, slideStart = 0, lastFrame = 0;
Mood mood = MOOD_OFFLINE;

// ---------- Estado -> expressão e texto ----------

bool isOnline(const Snapshot &s, unsigned long now) {
  // linkRead() pode trazer um lastOk mais novo que `now`: a subtração com sinal cobre isso.
  return s.lastOk != 0 && s.link != LINK_REFUSED && (long)(now - s.lastOk) < (long)OFFLINE_AFTER_MS;
}

Mood moodFor(const Snapshot &s, bool online) {
  if (!online) return MOOD_OFFLINE;
  const char *st = s.data.state;
  if (!strcmp(st, "THINKING")) return MOOD_THINKING;
  if (!strcmp(st, "STREAMING")) return MOOD_STREAMING;
  if (!strcmp(st, "RAG") || !strcmp(st, "MCP") || !strcmp(st, "TOOL")) return MOOD_TOOL;
  if (!strcmp(st, "WAIT")) return MOOD_WAIT;
  if (!strcmp(st, "ERROR") || !s.data.ollama) return MOOD_ERROR;
  return MOOD_IDLE;
}

const char *stateLabel(const Snapshot &s, bool online) {
  if (!online) return "OFFLINE";
  if (!strcmp(s.data.state, "WAIT")) return "APROVAR?";
  if (!strcmp(s.data.state, "ERROR")) return "ERRO";
  if (!s.data.ollama) return "SEM IA";  // backend no ar, Ollama não
  return s.data.state;
}

bool overLimit(const Telemetry &t) {
  const bool spilled = t.loaded && t.gpu < 100;  // parte do modelo foi para a CPU
  return spilled || t.vramMb > VRAM_TOTAL_MB * 95 / 100 || t.cpu >= 95 || t.ram >= 95;
}

// ---------- Desenho ----------

void text(int x, int y, const char *s, uint8_t size = 1) {
  display.setTextSize(size);
  display.setCursor(x, y);
  display.print(s);
}

// Faixa amarela (0..15): estado, modelo, modelo na VRAM e sinal do Wi-Fi.
void drawHeader(const Snapshot &s, bool online) {
  char line[24];
  snprintf(line, sizeof(line), "DISTOPIA: %s", stateLabel(s, online));
  text(0, 0, line);
  snprintf(line, sizeof(line), "%.16s", s.data.model[0] ? s.data.model : "sem modelo");
  text(0, 8, line);

  // Bolinha: cheia = modelo carregado na VRAM.
  if (online && s.data.loaded) display.fillCircle(105, 11, 3, SSD1306_WHITE);
  else display.drawCircle(105, 11, 3, SSD1306_WHITE);

  if (s.link == LINK_NO_WIFI) {
    text(116, 8, "x");
    return;
  }
  const int rssi = WiFi.RSSI();
  const int bars = rssi > -55 ? 4 : rssi > -67 ? 3 : rssi > -78 ? 2 : 1;
  for (int i = 0; i < 4; i++) {
    const int h = i < bars ? 2 * (i + 1) - 1 : 1;
    display.fillRect(114 + i * 3, 15 - h, 2, h, SSD1306_WHITE);
  }
}

void drawMetrics(const Snapshot &s, int ox) {
  const Telemetry &t = s.data;
  char line[24];

  snprintf(line, sizeof(line), "%.1f", t.tps);
  text(ox, 17, line, 2);
  text(ox + 50, 24, "tok/s");
  snprintf(line, sizeof(line), "%ldtk", t.tok);
  text(ox + 90, 24, line);

  snprintf(line, sizeof(line), "lat %.1fs  tot %.1fs", t.latMs / 1000.0, t.totalMs / 1000.0);
  text(ox, 35, line);
  snprintf(line, sizeof(line), "GPU%3d%% VRAM %.1f/%.0fG", t.gpu, t.vramMb / 1024.0, VRAM_TOTAL_MB / 1024.0);
  text(ox, 45, line);

  if (t.tool[0]) snprintf(line, sizeof(line), "> %.19s", t.tool);
  else snprintf(line, sizeof(line), "CPU%d%% RAM%d%% fila%d", t.cpu, t.ram, t.queue);
  text(ox, 55, line);
}

void drawDiagnostics(const Snapshot &s, int ox, unsigned long now) {
  char line[24];
  if (s.link == LINK_NO_WIFI) {
    text(ox, 20, "Sem Wi-Fi. Tentando:");
    snprintf(line, sizeof(line), "%.21s", WIFI_SSID);
    text(ox, 32, line);
    return;
  }
  if (s.link == LINK_REFUSED) {
    text(ox, 20, s.httpCode == 401 ? "Token recusado (401)" : "Monitor desligado");
    text(ox, 32, s.httpCode == 401 ? "Confira o config.h" : "Defina o token no .env");
  } else {
    text(ox, 20, "Distopia nao responde");
    snprintf(line, sizeof(line), "codigo HTTP %d", s.httpCode);
    text(ox, 32, line);
  }
  if (s.lastOk) {
    snprintf(line, sizeof(line), "ultimo ok ha %lus", (now - s.lastOk) / 1000);
    text(ox, 44, line);
  }
  text(ox, 55, WiFi.localIP().toString().c_str());
}

void drawView(View which, const Snapshot &s, bool online, int ox, unsigned long now) {
  if (which == VIEW_EYES) eyes::draw(display, mood, online && overLimit(s.data), ox, now);
  else if (online) drawMetrics(s, ox);
  else drawDiagnostics(s, ox, now);
}

// ---------- Alternância das telas ----------

unsigned long viewDuration() {
  if (view == VIEW_INFO) return mood == MOOD_IDLE ? 5000 : 4000;
  return mood == MOOD_IDLE ? 10000 : 5000;
}

void switchView(View next, unsigned long now) {
  view = next;
  viewSince = slideStart = now;
}

void renderFrame(unsigned long now) {
  const Snapshot s = linkRead();
  const bool online = isOnline(s, now);
  const Mood next = moodFor(s, online);

  if (next != mood) {  // mudou de estado: volta aos olhos para mostrar a reação
    mood = next;
    viewSince = now;
    if (view != VIEW_EYES) switchView(VIEW_EYES, now);
  } else if (now - viewSince >= viewDuration()) {
    switchView(view == VIEW_EYES ? VIEW_INFO : VIEW_EYES, now);
  }

  eyes::update(mood, now);
  display.clearDisplay();
  const unsigned long elapsed = now - slideStart;
  if (elapsed < SLIDE_MS) {  // desliza: a antiga sai pela esquerda, a nova entra pela direita
    const int shift = 128 * elapsed / SLIDE_MS;
    drawView(view == VIEW_EYES ? VIEW_INFO : VIEW_EYES, s, online, -shift, now);
    drawView(view, s, online, 128 - shift, now);
  } else {
    drawView(view, s, online, 0, now);
  }
  drawHeader(s, online);
  display.display();
}

void setup() {
  Serial.begin(115200);
  Wire.begin(OLED_SDA, OLED_SCL);
  if (!display.begin(SSD1306_SWITCHCAPVCC, OLED_ADDR)) {
    Serial.println("OLED nao encontrado: confira SDA/SCL e o endereco.");
    for (;;) vTaskDelay(portMAX_DELAY);
  }
  display.setTextColor(SSD1306_WHITE);
  display.setTextWrap(false);
  randomSeed(esp_random());
  linkBegin();
}

void loop() {
  const unsigned long now = millis();
  if (now - lastFrame >= FRAME_MS) {
    lastFrame = now;
    renderFrame(now);
  }
  vTaskDelay(1);  // cede o processador sem segurar a animação
}
