"""Distopia no terminal: cliente do servidor (mesmas contas, conversas, ferramentas e confirmações).

    python distopia_cli.py                      # conversa interativa
    python distopia_cli.py "qual o meu IP?"     # uma pergunta e sai
    python distopia_cli.py --servidor http://cagatronco2000
    python distopia_cli.py --salvar-servidor https://pc.tailnet.ts.net   # grava o padrão e sai

Servidor: --servidor, ou a variável DISTOPIA_SERVER_URL, ou o salvo com --salvar-servidor,
ou http://127.0.0.1:8000.
A sessão fica salva em %LOCALAPPDATA%\\Distopia\\cli-sessao.json (só o cookie de sessão,
nunca a senha). Comandos dentro da conversa: /ajuda.

Visual: as mesmas cores da interface web (grafite e o vermelho da marca), em ANSI truecolor.
Sem terminal (saída redirecionada) ou com NO_COLOR, sai texto puro.
"""
from __future__ import annotations

import argparse
import getpass
import json
import os
import re
import shutil
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx

DEFAULT_SERVER = "http://127.0.0.1:8000"
COOKIE = "distopia_session"
SESSION_FILE = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Distopia" / "cli-sessao.json"
CONFIG_FILE = SESSION_FILE.with_name("cli-config.json")  # {"servidor": "..."} de --salvar-servidor

COMMANDS = [
    ("/novo", "começa outra conversa"),
    ("/lista", "últimas conversas"),
    ("/abrir N", "continua a conversa N da /lista"),
    ("/limpar", "limpa a tela"),
    ("/logout", "encerra a sessão neste computador"),
    ("/sair", "fecha (a sessão continua salva)"),
]

# ---------------------------------------------------------------- cores

COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
# Paleta da interface web (frontend/style.css).
PALETTE = {
    "red": (224, 68, 80),
    "red_dim": (169, 35, 50),
    "red_text": (240, 114, 123),
    "white": (246, 244, 242),
    "text": (229, 226, 223),
    "muted": (146, 148, 154),
    "faint": (107, 110, 117),
    "line": (57, 60, 66),
    "ok": (120, 190, 140),
}
RESET = "\033[0m" if COLOR else ""
BOLD = "\033[1m" if COLOR else ""


def fg(name: str) -> str:
    if not COLOR:
        return ""
    r, g, b = PALETTE[name]
    return f"\033[38;2;{r};{g};{b}m"


def paint(text: str, name: str, bold: bool = False) -> str:
    if not COLOR:
        return text
    return f"{BOLD if bold else ''}{fg(name)}{text}{RESET}"


def out(text: str = "") -> None:
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def width() -> int:
    return max(40, min(shutil.get_terminal_size((90, 24)).columns, 100))


def clip(text: str, size: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= size else text[: size - 1] + "…"


_ANSI = re.compile(r"\x1b\[[0-9;]*m")
PAD = "  "  # recuo de tudo que a Distopia escreve


# ---------------------------------------------------------------- peças visuais

class Spinner:
    """Indicador animado enquanto o servidor trabalha (some quando chega o primeiro texto)."""

    FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

    def __init__(self) -> None:
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.label = ""

    def start(self, label: str) -> None:
        if not COLOR:
            return
        self.stop()
        self.label = label
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        start, i = time.monotonic(), 0
        while True:
            elapsed = time.monotonic() - start
            clock = f"  {elapsed:.0f}s" if elapsed >= 3 else ""
            sys.stdout.write(f"\r\033[2K{PAD}{paint(self.FRAMES[i % len(self.FRAMES)], 'red')} "
                             f"{paint(self.label, 'muted')}{paint(clock, 'faint')}")
            sys.stdout.flush()
            i += 1
            if self._stop.wait(0.08):
                return

    def stop(self) -> None:
        if self._thread is None:
            return
        self._stop.set()
        self._thread.join()
        self._thread = None
        sys.stdout.write("\r\033[2K")
        sys.stdout.flush()


class Markdown:
    """Escreve a resposta conforme chega, recuada, com o markdown que o modelo usa:
    **negrito**, `código`, blocos ```, listas e títulos. Sem cor, repassa o texto como veio."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.buf = ""
        self.line_start = True
        self.block = False
        self.bold = self.code = self.header = False
        self.forget()

    # Contagem do que já está na tela, para apagar uma resposta retirada pelas travas.
    def forget(self) -> None:
        self.rows: list[int] = []
        self.col = 0

    def _w(self, text: str) -> None:
        sys.stdout.write(text)
        parts = _ANSI.sub("", text).split("\n")
        self.col += len(parts[0])
        for part in parts[1:]:
            self.rows.append(self.col)
            self.col = len(part)

    def erase(self) -> bool:
        """Apaga da tela as linhas escritas desde o último forget(). True se apagou."""
        columns = shutil.get_terminal_size((90, 24)).columns
        count = sum(max(1, -(-cols // columns)) for cols in self.rows)
        self.forget()
        if not COLOR or not 0 < count <= 200:
            return False
        sys.stdout.write(f"\033[{count}A\r\033[J")
        sys.stdout.flush()
        return True

    def _style(self) -> str:
        if not COLOR:
            return ""
        if self.block:
            return RESET + fg("muted")
        if self.code:
            return RESET + fg("red_text")
        if self.bold or self.header:
            return RESET + BOLD + fg("white")
        return RESET + fg("text")

    def feed(self, text: str) -> None:
        self.buf += text
        self._drain(final=False)
        sys.stdout.flush()

    def end_line(self) -> None:
        """Fecha a linha em andamento (antes de uma ferramenta, de um aviso ou no fim)."""
        self._drain(final=True)
        if not self.line_start:
            self._w(RESET + "\n")
        self.line_start = True
        self.bold = self.code = self.header = False
        sys.stdout.flush()

    def finish(self) -> None:
        self.end_line()
        if self.block and COLOR:  # bloco de código que o modelo não fechou
            out(PAD + paint("└", "line"))
        self.block = False

    def _drain(self, final: bool) -> None:
        while self.buf:
            if self.line_start:
                step = self._line_prefix(final)
                if step is None:
                    return
                if step == "again":
                    continue
            c = self.buf[0]
            if c == "\n":
                self.buf = self.buf[1:]
                self.bold = self.code = self.header = False
                self._w(RESET + "\n")
                self.line_start = True
                continue
            if COLOR and not self.block:
                if c == "*":
                    if len(self.buf) < 2 and not final:
                        return  # pode ser o começo de **
                    if self.buf[1:2] == "*":
                        self.bold = not self.bold
                        self.buf = self.buf[2:]
                        self._w(self._style())
                        continue
                elif c == "`":
                    self.code = not self.code
                    self.buf = self.buf[1:]
                    self._w(self._style())
                    continue
            m = re.search(r"[\n*`]", self.buf[1:])
            end = 1 + m.start() if m else len(self.buf)
            self._w(self.buf[:end])
            self.buf = self.buf[end:]

    def _line_prefix(self, final: bool) -> str | None:
        """Trata o começo de uma linha: None = espera mais texto; "again" = linha consumida (```);
        "ok" = prefixo escrito, segue o texto da linha."""
        nl = self.buf.find("\n")
        line = self.buf if nl < 0 else self.buf[:nl]
        stripped = line.lstrip(" ")
        lead = len(line) - len(stripped)
        complete = nl >= 0 or final
        if not complete and len(stripped) < 3 and (not stripped or stripped[0] in "`#-*0123456789"):
            return None
        if stripped.startswith("```"):
            if not complete:
                return None
            self.block = not self.block
            if COLOR:
                lang = stripped[3:].strip()
                mark = ("┌ " + lang if lang else "┌") if self.block else "└"
                self._w(PAD + paint(mark, "line") + "\n")
            else:
                self._w(line + "\n")
            self.buf = self.buf[len(line) + 1:] if nl >= 0 else ""
            return "again"
        self.line_start = False
        if not COLOR:
            return "ok"
        if self.block:
            self._w(PAD + paint("│", "line") + " " + self._style())
            return "ok"
        if stripped.startswith("#"):
            hashes = len(stripped) - len(stripped.lstrip("#"))
            self.buf = self.buf[lead + hashes:].lstrip(" ")
            self.header = True
            self._w(PAD + self._style())
            return "ok"
        if stripped[:2] in ("- ", "* "):
            self.buf = self.buf[lead + 2:]
            self._w(PAD + " " * lead + paint("•", "red") + " " + self._style())
            return "ok"
        if m := re.match(r"(\d{1,3})[.)] ", stripped):
            self.buf = self.buf[lead + len(m.group(0)):]
            self._w(PAD + " " * lead + paint(m.group(1) + ".", "red") + " " + self._style())
            return "ok"
        self._w(PAD + self._style())
        return "ok"


def banner(user: dict, server: str, model: str | None) -> None:
    host = urlparse(server).netloc or server
    who = user["username"] + (" · admin" if user.get("is_admin") and user["username"] != "admin" else "")
    out()
    out(PAD + paint("▌", "red") + " " + paint("D I S T O P I A", "white", bold=True))
    out(PAD + paint("▌", "red") + " " + paint(f"{who}  ·  {host}", "muted")
        + (paint(f"  ·  {model}", "faint") if model else ""))
    out()
    out(PAD + paint("  ".join(cmd.split()[0] for cmd, _ in COMMANDS[:3]) + "  /ajuda", "faint"))
    rule()


def rule() -> None:
    out(PAD + paint("─" * (width() - 2 * len(PAD)), "line"))


def show_help() -> None:
    out()
    for cmd, text in COMMANDS:
        out(PAD + paint(f"{cmd:<10}", "red") + paint(text, "muted"))
    out(PAD + paint("Qualquer outro texto vai para a Distopia. Ctrl+C interrompe uma resposta.", "faint"))
    out()


def notice(text: str, kind: str = "info") -> None:
    icon, color = {"info": ("·", "faint"), "ok": ("✓", "ok"), "warn": ("!", "red_text"),
                   "error": ("✗", "red_text")}[kind]
    out(PAD + paint(icon, color) + " " + paint(text, "muted" if kind == "info" else color))


def ask(label: str) -> str:
    """input() com o rótulo estilizado. Fim da entrada (Ctrl+Z / pipe vazio) vira EOFError."""
    return input(PAD + paint(label, "muted") + " " + paint("›", "red") + " " + fg("white")).strip()


# ---------------------------------------------------------------- cliente

class Fatal(Exception):
    pass


class Client:
    def __init__(self, server: str) -> None:
        self.server = server.rstrip("/")
        self.http = httpx.Client(base_url=self.server, timeout=httpx.Timeout(10, read=600))
        self.conversation_id: str | None = None
        self.model: str | None = None
        self.spinner = Spinner()
        self.md = Markdown()
        self._load_session()

    # ---------- sessão ----------

    def _saved(self) -> dict:
        try:
            return json.loads(SESSION_FILE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def _load_session(self) -> None:
        token = self._saved().get(self.server)
        if token:
            self.http.cookies.set(COOKIE, token)

    def _token(self) -> str | None:
        # Pela lista e não por cookies.get(): este levanta erro se houver dois com o mesmo nome
        # (o salvo, sem domínio, e um novo que o servidor mandou). Vale o último recebido.
        values = [cookie.value for cookie in self.http.cookies.jar if cookie.name == COOKIE]
        return values[-1] if values else None

    def _save_session(self) -> None:
        saved = self._saved()
        token = self._token()
        if token:
            saved[self.server] = token
        else:
            saved.pop(self.server, None)
        SESSION_FILE.parent.mkdir(parents=True, exist_ok=True)
        SESSION_FILE.write_text(json.dumps(saved), encoding="utf-8")

    def me(self) -> dict | None:
        response = self._request("GET", "/api/me")
        if response.status_code != 200:
            return None
        data = response.json()
        self.model = data.get("model")
        return data["user"]

    def login(self) -> dict:
        host = urlparse(self.server).netloc or self.server
        out()
        out(PAD + paint("▌", "red") + " " + paint("D I S T O P I A", "white", bold=True))
        out(PAD + paint("▌", "red") + " " + paint(f"entrar em {host}", "muted"))
        out()
        for _ in range(3):
            username = ask("usuário")
            if sys.stdin.isatty():
                sys.stdout.write(PAD + paint("senha", "muted") + " " + paint("›", "red") + " ")
                sys.stdout.flush()
                password = getpass.getpass("")
            else:  # no Windows o getpass lê direto do console: com a entrada redirecionada, lê dela
                password = sys.stdin.readline().rstrip("\r\n")
            sys.stdout.write(RESET)
            self.http.cookies.clear()  # sessão salva vencida (servidor reiniciou): não mistura com a nova
            response = self._request("POST", "/api/login", json={"username": username, "password": password})
            if response.status_code == 200:
                self._save_session()
                user = self.me()
                if user:
                    return user
            notice(_detail(response), "error")
            out()
            if response.status_code == 429:
                break
        raise Fatal("Não foi possível entrar.")

    def logout(self) -> None:
        self._request("POST", "/api/logout")
        self.http.cookies.clear()
        self._save_session()

    def _request(self, method: str, path: str, **kwargs) -> httpx.Response:
        try:
            return self.http.request(method, path, **kwargs)
        except httpx.ConnectError:
            hint = ""
            if self.server == DEFAULT_SERVER:
                hint = " (servidor em outro PC? distopia --salvar-servidor ENDEREÇO)"
            raise Fatal(f"Servidor fora do ar em {self.server}. Ele está rodando?{hint}") from None
        except httpx.TimeoutException:
            raise Fatal("O servidor demorou demais para responder.") from None

    # ---------- conversas ----------

    def conversations(self, limit: int = 15) -> list[dict]:
        response = self._request("GET", "/api/conversations", params={"limit": limit})
        response.raise_for_status()
        return response.json()["conversations"]

    def history(self, conversation_id: str, limit: int = 6) -> list[dict]:
        response = self._request("GET", f"/api/conversations/{conversation_id}", params={"limit": limit})
        response.raise_for_status()
        return response.json()["messages"]

    def chat(self, message: str, is_admin: bool, interactive: bool) -> None:
        """Envia a mensagem e mostra a resposta conforme chega."""
        body = {"conversation_id": self.conversation_id, "message": message}
        self.md.reset()
        started = time.monotonic()
        self.spinner.start("pensando")
        try:
            with self.http.stream("POST", "/api/chat", json=body) as response:
                if response.status_code != 200:
                    response.read()
                    raise Fatal(_detail(response))
                for line in response.iter_lines():
                    if line.strip():
                        self._event(json.loads(line), is_admin, interactive)
        except httpx.ConnectError:
            raise Fatal(f"Servidor fora do ar em {self.server}.") from None
        finally:
            self.spinner.stop()
            self.md.finish()
        if COLOR and interactive:
            out(PAD + paint(f"{time.monotonic() - started:.1f}s".replace(".", ","), "faint"))

    def _event(self, event: dict, is_admin: bool, interactive: bool) -> None:
        kind = event.get("type")
        if kind == "conversation":
            self.conversation_id = event["id"]
            return
        if kind == "token":
            self.spinner.stop()
            self.md.feed(event["text"])
            return
        self.spinner.stop()
        self.md.end_line()
        if kind == "retract":
            # As travas de honestidade descartaram o texto: some da tela, como na interface web.
            self.md.erase()
            notice("resposta descartada pela verificação; refazendo", "warn")
            self.spinner.start("refazendo")
            self.md.forget()
            return
        elif kind == "tool_call":
            out(PAD + paint("◆", "red") + " " + paint(event["name"], "text", bold=True)
                + "  " + paint(_args_summary(event.get("args") or {}), "faint"))
            self.spinner.start(f"executando {event['name']}")
        elif kind == "tool_result":
            text = (event.get("output") or "").strip()
            first = clip(text.splitlines()[0], width() - 12) if text else ""
            if event.get("ok"):
                out(PAD + "  " + paint("✓", "ok") + " " + paint(first, "faint"))
            else:
                out(PAD + "  " + paint("✗", "red_text") + " " + paint(first or "falhou", "red_text"))
            out()
            self.spinner.start("pensando")
        elif kind == "confirm_request":
            approved = self._confirm(event, is_admin, interactive)
            self.spinner.start(f"executando {event.get('name', '')}" if approved else "pensando")
        elif kind == "truncated":
            notice("resposta cortada no limite de tamanho", "warn")
        elif kind == "note":
            notice(str(event.get("text") or ""), "warn")
        elif kind == "error":
            notice(str(event.get("message")), "error")
        self.md.forget()  # o que veio antes de uma ferramenta não é retirado

    def _confirm(self, event: dict, is_admin: bool, interactive: bool) -> bool:
        inner = width() - 2 * len(PAD) - 4
        out(PAD + paint("┌ ", "red") + paint("AUTORIZAÇÃO", "red", bold=True) + " " + paint("─" * (inner - 12), "red_dim"))
        out(PAD + paint("│ ", "red") + paint(clip(str(event.get("summary") or ""), inner), "white", bold=True))
        detail = str(event.get("detail") or "").strip()
        lines = detail.splitlines()
        for line in lines[:8]:
            out(PAD + paint("│ ", "red") + paint(clip(line, inner) if line.strip() else "", "muted"))
        if len(lines) > 8:
            out(PAD + paint("│ ", "red") + paint(f"… mais {len(lines) - 8} linhas", "faint"))
        approved = False
        if is_admin and interactive:
            sys.stdout.write(PAD + paint("└ ", "red") + paint("autorizar?", "text") + " "
                             + paint("[s/N]", "faint") + " " + paint("›", "red") + " " + fg("white"))
            sys.stdout.flush()
            try:
                approved = input().strip().lower() in ("s", "sim", "y", "yes")
            finally:
                sys.stdout.write(RESET)
        else:
            reason = "confirmações só no modo interativo" if not interactive else "só administradores autorizam"
            out(PAD + paint("└ ", "red") + paint(f"recusado: {reason}", "faint"))
        response = self._request("POST", "/api/confirm", json={"id": event["id"], "approved": approved})
        if response.status_code != 200:
            notice(_detail(response), "error")
        notice("autorizado" if approved else "recusado", "ok" if approved else "info")
        return approved


def _args_summary(args: dict) -> str:
    """O argumento que importa primeiro (caminho, nome, consulta); o resto compacto."""
    for key in ("caminho", "nome", "consulta", "name", "path", "query"):
        if isinstance(args.get(key), str):
            return clip(args[key], width() - 30)
    return clip(json.dumps(args, ensure_ascii=False), width() - 30) if args else ""


def _detail(response: httpx.Response) -> str:
    try:
        detail = response.json().get("detail") or response.text
    except ValueError:
        return f"Servidor respondeu {response.status_code}."
    if isinstance(detail, list):  # erro de validação do FastAPI
        return "; ".join(str(item.get("msg", item)) for item in detail if isinstance(item, dict)) or str(detail)
    return str(detail)


def _saved_server() -> str | None:
    try:
        return json.loads(CONFIG_FILE.read_text(encoding="utf-8")).get("servidor") or None
    except (OSError, ValueError, AttributeError):
        return None


def _short_date(value: float | None) -> str:
    return time.strftime("%d/%m %H:%M", time.localtime(value)) if value else ""


# ---------------------------------------------------------------- modo interativo

def repl(client: Client, user: dict) -> None:
    banner(user, client.server, client.model)
    listed: list[dict] = []
    last_interrupt = 0.0
    while True:
        out()
        try:
            text = input(paint("›", "red", bold=True) + " " + fg("white")).strip()
        except KeyboardInterrupt:
            # Ctrl+C no prompt não fecha de primeira (é fácil apertar querendo copiar):
            # só um segundo Ctrl+C em até 2 s, ou /sair.
            sys.stdout.write(RESET + "\n")
            if time.monotonic() - last_interrupt < 2:
                return
            last_interrupt = time.monotonic()
            notice("Ctrl+C de novo para sair (ou /sair)")
            continue
        finally:
            sys.stdout.write(RESET)
        if not text:
            continue
        if text.startswith("/"):
            command, _, arg = text.partition(" ")
            if command in ("/sair", "/exit", "/quit"):
                return
            if command == "/ajuda":
                show_help()
            elif command == "/limpar":
                sys.stdout.write("\033[2J\033[H" if COLOR else "")
                banner(user, client.server, client.model)
            elif command == "/novo":
                client.conversation_id = None
                notice("nova conversa")
            elif command == "/lista":
                listed = client.conversations()
                show_list(listed, client.conversation_id)
            elif command == "/abrir":
                if not listed:
                    listed = client.conversations()
                if not arg.isdigit() or not 1 <= int(arg) <= len(listed):
                    notice("use /abrir N, com N da /lista", "warn")
                    continue
                conv = listed[int(arg) - 1]
                client.conversation_id = conv["id"]
                show_history(conv, client.history(conv["id"]))
            elif command == "/logout":
                client.logout()
                notice("sessão encerrada", "ok")
                return
            else:
                notice("comando desconhecido; /ajuda mostra os comandos", "warn")
            continue
        out()
        try:
            client.chat(text, user["is_admin"], interactive=True)
        except KeyboardInterrupt:
            client.spinner.stop()
            client.md.finish()
            notice("interrompido", "warn")


def show_list(conversations: list[dict], current: str | None) -> None:
    out()
    if not conversations:
        notice("nenhuma conversa ainda")
        return
    title_width = width() - 2 * len(PAD) - 18
    for i, conv in enumerate(conversations, 1):
        title = clip(conv.get("title") or "(sem título)", title_width)
        mark = paint("●", "red") if conv["id"] == current else " "
        out(f"{PAD}{paint(f'{i:>2}', 'red')} {mark} {paint(f'{title:<{title_width}}', 'text')}"
            f" {paint(_short_date(conv.get('updated_at')), 'faint')}")


def show_history(conv: dict, messages: list[dict]) -> None:
    out()
    out(PAD + paint("continuando", "faint") + " " + paint(conv.get("title") or "(sem título)", "white", bold=True))
    for msg in messages:
        if msg["role"] == "user":
            out(PAD + paint("› " + clip(msg["content"], width() - 8), "muted"))
        elif msg["role"] == "assistant":
            out(PAD + "  " + paint(clip(msg["content"], width() - 8), "faint"))
    rule()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="distopia", description="Converse com a Distopia pelo terminal.")
    parser.add_argument("mensagem", nargs="*", help="pergunta única (sem ela, abre a conversa interativa)")
    parser.add_argument("--servidor", default=None,
                        help="endereço do servidor (padrão: DISTOPIA_SERVER_URL, o salvo com "
                             f"--salvar-servidor ou {DEFAULT_SERVER})")
    parser.add_argument("--salvar-servidor", metavar="ENDEREÇO",
                        help="grava o endereço do servidor como padrão neste computador e sai")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    if COLOR and os.name == "nt":
        os.system("")  # liga as sequências ANSI no console do Windows

    if args.salvar_servidor:
        server = args.salvar_servidor.strip().rstrip("/")
        if "://" not in server:  # nome do Tailscale Serve (*.ts.net) é sempre HTTPS
            server = ("https://" if server.split(":")[0].endswith(".ts.net") else "http://") + server
        CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
        CONFIG_FILE.write_text(json.dumps({"servidor": server}), encoding="utf-8")
        notice(f"servidor padrão: {server}", "ok")
        return 0

    client = Client(args.servidor or os.environ.get("DISTOPIA_SERVER_URL") or _saved_server() or DEFAULT_SERVER)
    try:
        user = client.me() or client.login()
        if args.mensagem:
            client.chat(" ".join(args.mensagem), user["is_admin"], interactive=sys.stdin.isatty())
        else:
            repl(client, user)
    except Fatal as exc:
        client.spinner.stop()
        if COLOR:
            notice(str(exc), "error")
        else:  # saída redirecionada: o erro vai para stderr, separado da resposta
            print(str(exc), file=sys.stderr)
        return 1
    except (KeyboardInterrupt, EOFError):
        client.spinner.stop()
        sys.stdout.write(RESET + "\n")
        return 130
    finally:
        sys.stdout.write(RESET)
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
