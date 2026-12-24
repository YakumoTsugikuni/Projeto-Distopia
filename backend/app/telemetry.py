"""Estado ao vivo da Distopia para o mini monitor (ESP32 + OLED).

Só números e nomes de estado, em memória: nada de mensagens, contas ou conversas,
porque quem consulta é um aparelho na rede, não um usuário logado.
Ver GET /api/monitor/status (main.py) e esp32/distopia_monitor/.
"""
from __future__ import annotations

import ctypes
import os
import threading
import time

import httpx

from .config import settings

ERROR_HOLD_SECONDS = 8  # quanto tempo o estado ERROR fica na tela depois de uma falha
_PS_CACHE_SECONDS = 3

_lock = threading.Lock()
_turns: list[Turn] = []  # turnos em andamento
_last = {"tps": 0.0, "tok": 0, "lat_ms": 0, "total_ms": 0}
_error_at = float("-inf")
_ps_cache: tuple[float, dict] = (float("-inf"), {})


class Turn:
    """Um turno de conversa em andamento. Use begin() e sempre chame end()."""

    def __init__(self) -> None:
        self.started = time.monotonic()
        self.updated = self.started
        self.state = "THINKING"
        self.tool = ""
        self.first_token: float | None = None
        self.answered = False  # latência: só o primeiro texto do turno conta
        self.chunks = 0  # no Ollama cada fragmento de texto é ~1 token

    def event(self, event: dict) -> None:
        """Acompanha os eventos do agente (ver agent.run)."""
        kind = event.get("type")
        now = time.monotonic()
        with _lock:
            self.updated = now
            if kind == "token":
                if self.first_token is None:
                    self.first_token = now
                    if not self.answered:
                        _last["lat_ms"] = int((now - self.started) * 1000)
                        self.answered = True
                self.state = "STREAMING"
                self.tool = ""
                self.chunks += 1
            elif kind == "tool_call":
                self.tool = str(event.get("name", ""))
                self.state = _tool_state(self.tool)
                self.first_token = None  # a velocidade é medida por trecho gerado
                self.chunks = 0
            elif kind == "confirm_request":
                self.state = "WAIT"
            elif kind == "tool_result":
                self.state = "THINKING"
                self.tool = ""
        if kind == "error":
            failed()

    def end(self) -> None:
        with _lock:
            if self in _turns:
                _turns.remove(self)
                _last["total_ms"] = int((time.monotonic() - self.started) * 1000)


def _tool_state(name: str) -> str:
    if name == "buscar_documentos":
        return "RAG"
    if "__" in name:  # ferramentas MCP externas: <servidor>__<ferramenta>
        return "MCP"
    return "TOOL"


def begin() -> Turn:
    turn = Turn()
    with _lock:
        _turns.append(turn)
    return turn


def failed() -> None:
    global _error_at
    with _lock:
        _error_at = time.monotonic()


def generation_done(chunk: dict) -> None:
    """Último fragmento do /api/chat do Ollama: traz a contagem exata de tokens."""
    count = chunk.get("eval_count") or 0
    nanos = chunk.get("eval_duration") or 0
    if count and nanos:
        with _lock:
            _last["tok"] = int(count)
            _last["tps"] = round(count / (nanos / 1e9), 1)


def snapshot() -> dict:
    now = time.monotonic()
    with _lock:
        data = dict(_last)
        state, tool = "IDLE", ""
        if _turns:
            current = max(_turns, key=lambda t: t.updated)
            state, tool = current.state, current.tool
            if state == "STREAMING" and current.first_token is not None:
                elapsed = now - current.first_token
                data["tok"] = current.chunks
                if elapsed >= 0.5:
                    data["tps"] = round(current.chunks / elapsed, 1)
        elif now - _error_at < ERROR_HOLD_SECONDS:
            state = "ERROR"
        data.update(state=state, tool=tool[:20], queue=len(_turns))
    return data


# ---------- Máquina ----------


async def model_usage(client: httpx.AsyncClient) -> dict:
    """VRAM do modelo de conversa segundo o Ollama (/api/ps), com cache curto.

    `gpu` é a fração do modelo na GPU (100 = tudo na VRAM). Ollama fora do ar ou
    modelo descarregado: tudo zero.
    """
    global _ps_cache
    stamp, cached = _ps_cache
    if time.monotonic() - stamp < _PS_CACHE_SECONDS:
        return cached
    usage = {"ollama": False, "loaded": False, "vram_mb": 0, "gpu": 0}
    try:
        # timeout explícito: o cliente compartilhado não limita a leitura.
        response = await client.get(f"{settings.ollama_url}/api/ps", timeout=2.0)
        response.raise_for_status()
        models = response.json().get("models") or []
        usage["ollama"] = True
        usage["vram_mb"] = sum(m.get("size_vram") or 0 for m in models) // (1024 * 1024)
        wanted = settings.model if ":" in settings.model else f"{settings.model}:latest"
        for model in models:
            if model.get("name") == wanted and model.get("size"):
                usage["loaded"] = True
                usage["gpu"] = round(100 * (model.get("size_vram") or 0) / model["size"])
    except (httpx.HTTPError, ValueError):
        pass
    _ps_cache = (time.monotonic(), usage)
    return usage


class _FileTime(ctypes.Structure):
    _fields_ = [("low", ctypes.c_uint32), ("high", ctypes.c_uint32)]

    @property
    def value(self) -> int:
        return (self.high << 32) | self.low


class _MemoryStatus(ctypes.Structure):
    _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
        (name, ctypes.c_uint64)
        for name in ("total", "avail", "total_page", "avail_page", "total_virtual", "avail_virtual", "extended")
    ]


_cpu_previous = (0, 0)  # (ocioso, total)
_cpu_percent = 0
_cpu_stamp = float("-inf")


def host_usage() -> tuple[int, int]:
    """(CPU %, RAM %) da máquina, sem dependências. Fora do Windows: (0, 0)."""
    global _cpu_previous, _cpu_percent, _cpu_stamp
    if os.name != "nt":
        return 0, 0
    kernel32 = ctypes.windll.kernel32
    memory = _MemoryStatus(length=ctypes.sizeof(_MemoryStatus))
    ram = memory.load if kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)) else 0
    with _lock:
        now = time.monotonic()
        if now - _cpu_stamp >= 1:  # média desde a última medição
            idle, kernel, user = _FileTime(), _FileTime(), _FileTime()
            if kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
                total = kernel.value + user.value  # "kernel" já inclui o tempo ocioso
                idle_delta, total_delta = idle.value - _cpu_previous[0], total - _cpu_previous[1]
                if _cpu_previous[1] and total_delta > 0:
                    _cpu_percent = max(0, min(100, round(100 * (1 - idle_delta / total_delta))))
                _cpu_previous, _cpu_stamp = (idle.value, total), now
        return _cpu_percent, ram
