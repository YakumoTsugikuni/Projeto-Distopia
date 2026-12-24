// O "zoião do mal": olhos com pálpebra inclinada, animados só com millis().
#pragma once
#include <Adafruit_SSD1306.h>

enum Mood { MOOD_IDLE, MOOD_THINKING, MOOD_TOOL, MOOD_STREAMING, MOOD_WAIT, MOOD_ERROR, MOOD_OFFLINE };

namespace eyes {

const int CY = 40;                       // centro vertical (área azul: 16..63)
const int LEFT_X = 34, RIGHT_X = 94;     // centros horizontais
const int W = 44;

float gazeX = 0, gazeY = 0, height = 30, slant = 8;
float targetX = 0, targetY = 0;
unsigned long nextGaze = 0, nextBlink = 2000, blinkStart = 0;

// Avança a animação um quadro.
void update(Mood mood, unsigned long now) {
  float wantHeight = 34, wantSlant = 9;
  switch (mood) {
    case MOOD_IDLE:  // olha para os lados de vez em quando
      if (now >= nextGaze) {
        targetX = random(-10, 11);
        targetY = random(-3, 4);
        nextGaze = now + random(900, 2800);
      }
      break;
    case MOOD_THINKING:  // para cima, de um lado ao outro
      wantHeight = 30;
      wantSlant = 11;
      targetX = (now / 900) % 2 ? 9 : -9;
      targetY = -6;
      break;
    case MOOD_TOOL:  // semicerrados, vasculhando depressa (RAG/MCP)
      wantHeight = 22;
      wantSlant = 12;
      targetX = 11 * sinf(now / 160.0f);
      targetY = 0;
      break;
    case MOOD_STREAMING:  // "lendo": varre da esquerda para a direita
      wantHeight = 27;
      wantSlant = 9;
      targetX = -10 + (now % 900) * 20.0f / 900;
      targetY = 3;
      break;
    case MOOD_WAIT:  // encarando: espera sua aprovação
      wantHeight = 36;
      wantSlant = 3;
      targetX = 0;
      targetY = 0;
      break;
    case MOOD_ERROR:
      wantHeight = 30;
      wantSlant = 14;
      targetX = random(-2, 3);  // tremendo
      targetY = 0;
      break;
    case MOOD_OFFLINE:  // caindo de sono
      wantHeight = 12;
      wantSlant = 0;
      targetX = 7 * sinf(now / 1400.0f);
      targetY = 1;
      break;
  }
  gazeX += (targetX - gazeX) * 0.3f;
  gazeY += (targetY - gazeY) * 0.3f;
  height += (wantHeight - height) * 0.3f;
  slant += (wantSlant - slant) * 0.3f;

  if (now >= nextBlink) {
    blinkStart = now;
    nextBlink = now + random(2200, 5500);
  }
}

void drawOne(Adafruit_SSD1306 &d, int cx, int h, bool isLeft, bool cross) {
  const int top = CY - h / 2, x0 = cx - W / 2, x1 = cx + W / 2 - 1;
  d.fillRoundRect(x0, top, W, h, min(10, h / 2), SSD1306_WHITE);

  if (cross && h > 16) {  // erro: X no lugar da pupila
    for (int i = -1; i <= 1; i++) {
      d.drawLine(cx - 7 + i, CY - 7, cx + 7 + i, CY + 7, SSD1306_BLACK);
      d.drawLine(cx + 7 + i, CY - 7, cx - 7 + i, CY + 7, SSD1306_BLACK);
    }
  } else {
    const int px = cx + (int)gazeX, py = CY + (int)gazeY;
    d.fillCircle(px, py, 8, SSD1306_BLACK);
    d.fillCircle(px + 3, py - 3, 2, SSD1306_WHITE);  // brilho
  }

  // Pálpebra "brava": mais baixa do lado de dentro.
  const int drop = min((int)slant, h / 2);
  if (drop > 0) {
    if (isLeft) d.fillTriangle(x0, top - 1, x1, top - 1, x1, top + drop, SSD1306_BLACK);
    else d.fillTriangle(x0, top - 1, x1, top - 1, x0, top + drop, SSD1306_BLACK);
  }
}

// Triângulo de alerta piscando entre os olhos.
void drawAlert(Adafruit_SSD1306 &d, int ox, unsigned long now) {
  if ((now / 400) % 2) return;
  const int cx = ox + 64;
  d.fillTriangle(cx, 46, cx - 7, 60, cx + 7, 60, SSD1306_WHITE);
  d.drawFastVLine(cx, 51, 5, SSD1306_BLACK);
  d.drawPixel(cx, 58, SSD1306_BLACK);
}

// Desenha deslocado em `ox` pixels (usado na transição entre telas).
void draw(Adafruit_SSD1306 &d, Mood mood, bool alert, int ox, unsigned long now) {
  int h = (int)height;
  const unsigned long blink = now - blinkStart;
  if (blink < 180) h = h * abs((int)blink - 90) / 90;  // fecha e abre
  h = max(h, 2);
  const bool cross = mood == MOOD_ERROR;
  drawOne(d, ox + LEFT_X, h, true, cross);
  drawOne(d, ox + RIGHT_X, h, false, cross);
  if (alert || mood == MOOD_ERROR || mood == MOOD_OFFLINE) drawAlert(d, ox, now);
}

}  // namespace eyes
