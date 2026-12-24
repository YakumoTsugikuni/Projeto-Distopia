"""Telemetria do mini monitor: acesso por token, formato e estados."""
import dataclasses
import unittest
from unittest import mock

from fastapi.testclient import TestClient

from . import ADMIN  # noqa: F401  (prepara o ambiente antes de importar o app)
from app import main, telemetry

URL = "/api/monitor/status"


class MonitorEndpoint(unittest.TestCase):
    def get(self, token_config, header=None):
        patched = dataclasses.replace(main.settings, monitor_token=token_config)
        with mock.patch.object(main, "settings", patched), TestClient(main.app) as client:
            return client.get(URL, headers={"X-Monitor-Token": header} if header else {})

    def test_desligado_sem_token_configurado(self):
        self.assertEqual(self.get("", "qualquer").status_code, 404)

    def test_token_errado_ou_ausente(self):
        self.assertEqual(self.get("segredo").status_code, 401)
        self.assertEqual(self.get("segredo", "outro").status_code, 401)

    def test_resposta_com_ollama_fora_do_ar(self):
        response = self.get("segredo", "segredo")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertFalse(data["ollama"])
        self.assertIn(data["state"], ("IDLE", "ERROR"))
        self.assertLess(len(response.content), 400)  # cabe folgado no ESP32


class MonitorState(unittest.TestCase):
    def setUp(self):
        telemetry._error_at = float("-inf")

    def test_estados_de_um_turno(self):
        turn = telemetry.begin()
        try:
            self.assertEqual(telemetry.snapshot()["state"], "THINKING")
            for name, state in (("buscar_documentos", "RAG"), ("srv__x", "MCP"), ("ler_arquivo", "TOOL")):
                turn.event({"type": "tool_call", "name": name})
                self.assertEqual(telemetry.snapshot()["state"], state)
            turn.event({"type": "confirm_request"})
            self.assertEqual(telemetry.snapshot()["state"], "WAIT")
            turn.event({"type": "tool_result"})
            turn.event({"type": "token", "text": "oi"})
            live = telemetry.snapshot()
            self.assertEqual((live["state"], live["tok"], live["queue"]), ("STREAMING", 1, 1))
        finally:
            turn.end()
        self.assertEqual(telemetry.snapshot()["state"], "IDLE")

    def test_erro_fica_visivel_depois_do_turno(self):
        turn = telemetry.begin()
        turn.event({"type": "error", "message": "x"})
        turn.end()
        self.assertEqual(telemetry.snapshot()["state"], "ERROR")

    def test_velocidade_exata_do_ollama(self):
        telemetry.generation_done({"eval_count": 100, "eval_duration": 2_000_000_000})
        self.assertEqual(telemetry.snapshot()["tps"], 50.0)


if __name__ == "__main__":
    unittest.main()
