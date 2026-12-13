"""Data e hora do computador do usuário, em português.

O modelo não tem relógio: sem isto, "que dia é hoje?" virava uma data do treino
(caso real: "15 de outubro de 2023"). A data entra em toda conversa (tools/memoria.note)
e a hora, quando perguntada, vem da ferramenta oculta `relogio` (intent.clock_call).
"""
from __future__ import annotations

from datetime import datetime

_WEEKDAYS = ("segunda-feira", "terça-feira", "quarta-feira", "quinta-feira", "sexta-feira", "sábado", "domingo")
_MONTHS = ("janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho", "agosto", "setembro",
           "outubro", "novembro", "dezembro")


def date_text(moment: datetime | None = None) -> str:
    """"sábado, 13 de dezembro de 2026"."""
    moment = moment or datetime.now()
    return f"{_WEEKDAYS[moment.weekday()]}, {moment.day} de {_MONTHS[moment.month - 1]} de {moment.year}"


def short_date(timestamp: float) -> str:
    """"13/12/2026" de um time.time()."""
    return datetime.fromtimestamp(timestamp).strftime("%d/%m/%Y")


def time_text(moment: datetime | None = None) -> str:
    """"01:42"."""
    return (moment or datetime.now()).strftime("%H:%M")
