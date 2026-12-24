"""Servidor da Distopia: API autenticada + frontend estático."""
from __future__ import annotations

import asyncio
import json
import logging
import secrets
import time
from contextlib import asynccontextmanager
from urllib.parse import urlparse

import anyio
import httpx
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import auth, confirmations, documents, mcp_client, modes, ollama_client, storage, telemetry
from .chat import run_turn
from .config import FRONTEND_DIR, settings
from .ollama_client import OllamaError

log = logging.getLogger("distopia")

# Nomes mantidos por compatibilidade; a regra vive em documents.py.
DOCS_DIR = documents.LIBRARY_DIR
MAX_UPLOAD_BYTES = documents.MAX_UPLOAD_BYTES
ALLOWED_DOC_EXTENSIONS = documents.ALLOWED_EXTENSIONS


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Sem nenhuma conta o servidor sobe, mas nada é acessível: a única ação
    # possível é criar a conta do administrador, e só a partir deste próprio PC
    # (ver /api/setup).
    for root in settings.allowed_roots:
        root.mkdir(parents=True, exist_ok=True)
    storage.init()
    auth.bootstrap()  # senha compartilhada antiga -> conta administradora
    # Sem timeout de leitura: a primeira resposta espera o modelo carregar na VRAM.
    timeout = httpx.Timeout(connect=5.0, read=None, write=30.0, pool=5.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        app.state.http = client
        # Em segundo plano: o servidor já atende enquanto o modelo carrega.
        warm = asyncio.create_task(_prewarm(client)) if settings.prewarm else None
        # Servidores MCP também em segundo plano: um servidor lento não atrasa a janela.
        mcp_start = asyncio.create_task(mcp_client.hub.start())
        yield
        if warm:
            warm.cancel()
        mcp_start.cancel()
        await mcp_client.hub.stop()


async def _prewarm(client: httpx.AsyncClient) -> None:
    try:
        await ollama_client.warm_up(client)
        log.info("Modelo %s carregado na VRAM.", settings.model)
    except Exception as exc:  # Ollama fechado ou modelo ausente: o chat avisa depois
        log.warning("Pré-aquecimento do modelo falhou: %s", exc)


# Documentação automática desligada: o servidor fica exposto à internet.
app = FastAPI(title="Distopia", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


@app.middleware("http")
async def security_middleware(request: Request, call_next):
    # Anti-CSRF (complementa o cookie SameSite=Strict): requisições que alteram
    # estado só são aceitas se vierem da própria origem.
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        origin = request.headers.get("origin")
        if origin and urlparse(origin).netloc != request.headers.get("host"):
            return JSONResponse({"detail": "Origem não permitida"}, status_code=403)
    response = await call_next(request)
    response.headers["Content-Security-Policy"] = "default-src 'self'; frame-ancestors 'none'"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    if not request.url.path.startswith("/api/"):
        # Página, JS e CSS: o navegador sempre confere com o servidor (ETag -> 304, barato).
        # Sem isso ele guarda o app.js antigo por um tempo e uma atualização só aparece
        # pela metade (HTML novo com JS velho) até um Ctrl+F5.
        response.headers.setdefault("Cache-Control", "no-cache")
    return response


# ---------- Entrada e contas ----------


class LoginBody(BaseModel):
    username: str = Field(max_length=64)
    password: str = Field(max_length=256)


class AccountBody(BaseModel):
    username: str = Field(max_length=64)
    password: str = Field(max_length=256)


class PasswordBody(BaseModel):
    password: str = Field(max_length=256)


class AdminBody(BaseModel):
    is_admin: bool


class OwnPasswordBody(BaseModel):
    current_password: str = Field(max_length=256)
    new_password: str = Field(max_length=256)


@app.post("/api/login")
async def login(body: LoginBody, request: Request, response: Response):
    if auth.throttle.blocked():
        raise HTTPException(429, "Muitas tentativas. Aguarde alguns minutos.")
    user = await anyio.to_thread.run_sync(auth.authenticate, body.username.strip(), body.password)
    if user is None:
        auth.throttle.record_failure()
        raise HTTPException(401, "Usuário ou senha incorretos")
    auth.throttle.reset()
    auth.create_session(request, response, user["id"])
    return {"ok": True}


def _can_setup(request: Request) -> bool:
    # Criar a primeira conta só é possível neste próprio PC: nunca pela rede
    # local nem pelo túnel, senão o primeiro a chegar viraria administrador.
    return auth.is_direct_local(request) and auth.setup_needed()


@app.get("/api/status")
def status(request: Request):
    """Público: diz à tela de entrada se ela deve pedir a criação da conta do administrador."""
    return {"setup": _can_setup(request), "min_password_length": auth.MIN_PASSWORD_LENGTH}


@app.post("/api/setup")
def setup(body: AccountBody, request: Request, response: Response):
    """Primeira execução: cria a conta do administrador e já inicia a sessão."""
    if not _can_setup(request):
        raise HTTPException(403, "Já existe uma conta ou este acesso não pode criar a primeira.")
    try:
        user = auth.create_user(body.username.strip(), body.password, is_admin=True)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    auth.adopt_existing_data(user)  # conversas e documentos anteriores às contas
    auth.create_session(request, response, user["id"])
    return {"ok": True}


@app.post("/api/logout")
async def logout(request: Request, response: Response):
    auth.destroy_session(request, response)
    return {"ok": True}


@app.get("/api/me")
def me(user: dict = Depends(auth.current_user)):
    return {
        "model": settings.model,
        "user": {"id": user["id"], "username": user["username"], "is_admin": user["is_admin"]},
        "preferences": _preferences(user["id"]),
    }


# ---------- Tipo de Esforço e Tipo de Retorno (ver modes.py) ----------


class PreferencesBody(BaseModel):
    # Todos opcionais: só o que vier é gravado. Valem para esta conta, em qualquer cliente.
    effort_level: modes.EffortLevel | None = None
    response_mode: modes.ResponseMode | None = None
    custom_max_tokens: int | None = Field(
        default=None, ge=modes.MIN_CUSTOM_MAX_TOKENS, le=modes.MAX_CUSTOM_MAX_TOKENS
    )


def _preferences(user_id: str) -> dict:
    """Preferências salvas, com os padrões no lugar do que nunca foi escolhido."""
    saved = storage.get_preferences(user_id)
    return {
        "effort_level": saved["effort_level"] if saved["effort_level"] in modes.EFFORTS else modes.DEFAULT_EFFORT,
        "response_mode": (
            saved["response_mode"] if saved["response_mode"] in modes.RESPONSES else modes.DEFAULT_RESPONSE
        ),
        "custom_max_tokens": modes.clamp_custom_tokens(saved["custom_max_tokens"]),
    }


@app.get("/api/me/preferences")
def get_preferences(user: dict = Depends(auth.current_user)):
    return _preferences(user["id"])


@app.put("/api/me/preferences")
def set_preferences(body: PreferencesBody, user: dict = Depends(auth.current_user)):
    storage.set_preferences(user["id"], **body.model_dump(exclude_none=True))
    return _preferences(user["id"])


class MemoryBody(BaseModel):
    content: str = Field(min_length=2, max_length=storage.MEMORY_ITEM_MAX_CHARS)


def _memory(user_id: str) -> dict:
    return {
        "items": storage.list_memories(user_id),
        "max_items": storage.MEMORY_MAX_ITEMS,
        "max_chars": storage.MEMORY_MAX_CHARS,
    }


@app.get("/api/me/memory")
def get_memory(user: dict = Depends(auth.current_user)):
    """Memória permanente da conta: só a própria, nunca a de outra (nem para o admin)."""
    return _memory(user["id"])


@app.post("/api/me/memory")
def add_memory(body: MemoryBody, user: dict = Depends(auth.current_user)):
    try:
        storage.add_memory(user["id"], body.content)
    except storage.MemoryFull:
        raise HTTPException(409, "A memória está cheia. Apague um fato antes de guardar outro.") from None
    return _memory(user["id"])


@app.delete("/api/me/memory/{memory_id}")
def delete_memory(memory_id: int, user: dict = Depends(auth.current_user)):
    if not storage.delete_memory(memory_id, user["id"]):
        raise HTTPException(404, "Fato não encontrado.")
    return _memory(user["id"])


@app.post("/api/me/password")
def change_own_password(body: OwnPasswordBody, request: Request, user: dict = Depends(auth.current_user)):
    if not auth.check_own_password(user["id"], body.current_password):
        raise HTTPException(403, "A senha atual não confere.")
    try:
        auth.set_password(user["id"], body.new_password)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    # As outras sessões desta conta caem; a atual continua.
    auth.drop_sessions(user["id"], keep=request.cookies.get(auth.COOKIE_NAME, ""))
    return {"ok": True}


# Não existe cadastro aberto: só um administrador cria, lista e remove contas.


@app.get("/api/users")
def list_users(admin: dict = Depends(auth.require_admin)):
    return {"users": storage.list_users()}


@app.post("/api/users")
def create_user(body: AccountBody, admin: dict = Depends(auth.require_admin)):
    try:
        return auth.create_user(body.username.strip(), body.password)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/api/users/{user_id}/password")
def reset_user_password(user_id: str, body: PasswordBody, admin: dict = Depends(auth.require_admin)):
    if storage.get_user(user_id) is None:
        raise HTTPException(404, "Conta não encontrada")
    try:
        auth.set_password(user_id, body.password)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    auth.drop_sessions(user_id)
    return {"ok": True}


@app.post("/api/users/{user_id}/admin")
def set_user_admin(user_id: str, body: AdminBody, admin: dict = Depends(auth.require_admin)):
    """Torna administradora ou volta a conta comum. Nunca a própria conta: assim sempre
    sobra pelo menos um administrador (quem fez a mudança)."""
    if user_id == admin["id"]:
        raise HTTPException(400, "Você não pode mudar o papel da própria conta.")
    if not storage.set_admin(user_id, body.is_admin):
        raise HTTPException(404, "Conta não encontrada")
    # Sem derrubar sessões: current_user relê a conta a cada requisição, então vale na hora.
    return storage.get_user(user_id)


@app.delete("/api/users/{user_id}")
def delete_user(user_id: str, admin: dict = Depends(auth.require_admin)):
    if user_id == admin["id"]:
        raise HTTPException(400, "Você não pode remover a própria conta.")
    if storage.get_user(user_id) is None:
        raise HTTPException(404, "Conta não encontrada")
    auth.drop_sessions(user_id)
    documents.remove_user_files(user_id)  # arquivos e vetores; o banco sai em cascata
    storage.delete_user(user_id)
    return {"ok": True}


# ---------- Conversas ----------
# Toda rota recebe a conta da sessão e a repassa ao storage, que a aplica no
# WHERE: a conversa de outra pessoa responde 404, como se não existisse.
# Rotas `def`: o FastAPI as executa em thread, sem travar o streaming.


class ChatBody(BaseModel):
    # O cliente envia só a mensagem nova; o histórico vem do banco, então ele
    # não consegue forjar turnos anteriores, instruções ou resultados de ferramentas.
    conversation_id: str | None = Field(default=None, max_length=64)  # None cria uma conversa
    message: str = Field(min_length=1, max_length=32_000)
    # Opcionais (clientes antigos não os enviam): o que faltar vem das preferências
    # salvas da conta e, sem elas, dos padrões (esforço alto, retorno conversa).
    effort_level: modes.EffortLevel | None = None
    response_mode: modes.ResponseMode | None = None
    custom_max_tokens: int | None = Field(
        default=None, ge=modes.MIN_CUSTOM_MAX_TOKENS, le=modes.MAX_CUSTOM_MAX_TOKENS
    )


class RenameBody(BaseModel):
    title: str = Field(min_length=1, max_length=200)


@app.get("/api/conversations")
def list_conversations(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    user: dict = Depends(auth.current_user),
):
    return {"conversations": storage.list_conversations(user["id"], limit, offset)}


@app.post("/api/conversations")
def create_conversation(user: dict = Depends(auth.current_user)):
    return storage.create_conversation(user["id"])


@app.get("/api/conversations/{conversation_id}")
def get_conversation(
    conversation_id: str,
    before: int | None = Query(None, ge=1),
    limit: int = Query(50, ge=1, le=200),
    user: dict = Depends(auth.current_user),
):
    conversation = storage.get_conversation(conversation_id, user["id"])
    if conversation is None:
        raise HTTPException(404, "Conversa não encontrada")
    messages, has_more = storage.get_messages(conversation_id, before, limit)
    return {"conversation": conversation, "messages": messages, "has_more": has_more}


@app.patch("/api/conversations/{conversation_id}")
def rename_conversation(conversation_id: str, body: RenameBody, user: dict = Depends(auth.current_user)):
    if not storage.rename_conversation(conversation_id, user["id"], body.title):
        raise HTTPException(404, "Conversa não encontrada")
    return {"ok": True}


@app.delete("/api/conversations/{conversation_id}")
def delete_conversation(conversation_id: str, user: dict = Depends(auth.current_user)):
    if storage.get_conversation(conversation_id, user["id"]) is None:
        raise HTTPException(404, "Conversa não encontrada")
    # Os arquivos "só desta conversa" e seus vetores morrem com ela.
    documents.remove_conversation_files(user["id"], conversation_id)
    storage.delete_conversation(conversation_id, user["id"])
    return {"ok": True}


def _begin_turn(conversation_id: str | None, message: str, user_id: str) -> dict | None:
    """Garante a conversa (do próprio usuário) e grava a mensagem antes de chamar o modelo."""
    if conversation_id is None:
        conversation_id = storage.create_conversation(user_id)["id"]
    elif storage.get_conversation(conversation_id, user_id) is None:
        return None
    storage.add_message(conversation_id, "user", message)
    return storage.get_conversation(conversation_id, user_id)


@app.post("/api/chat")
async def chat(body: ChatBody, request: Request, user: dict = Depends(auth.current_user)):
    conversation = await anyio.to_thread.run_sync(_begin_turn, body.conversation_id, body.message, user["id"])
    if conversation is None:
        raise HTTPException(404, "Conversa não encontrada")
    client: httpx.AsyncClient = request.app.state.http
    saved = await anyio.to_thread.run_sync(_preferences, user["id"])
    options = modes.resolve(
        body.effort_level or saved["effort_level"],
        body.response_mode or saved["response_mode"],
        body.custom_max_tokens or saved["custom_max_tokens"],
    )
    # O que valeu de fato neste turno (o teto pode ter sido reduzido para caber no contexto).
    turn = {
        "effort_level": options.effort_level,
        "response_mode": options.response_mode,
        "num_ctx": options.num_ctx,
        "num_predict": options.num_predict,
    }

    async def events():
        yield json.dumps({"type": "conversation", **conversation, "turn": turn}, ensure_ascii=False) + "\n"
        try:
            async for event in run_turn(client, conversation["id"], user, options):
                yield json.dumps(event, ensure_ascii=False) + "\n"
        except httpx.ConnectError:
            yield _error(f"Não foi possível conectar ao Ollama em {settings.ollama_url}.")
        except OllamaError as exc:
            yield _error(str(exc))
        except Exception:
            log.exception("Falha no chat")
            yield _error("Erro interno no servidor.")

    return StreamingResponse(
        events(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


class ConfirmBody(BaseModel):
    id: str = Field(max_length=64)
    approved: bool


@app.post("/api/confirm", dependencies=[Depends(auth.require_admin)])
async def confirm(body: ConfirmBody):
    if not confirmations.resolve(body.id, body.approved):
        raise HTTPException(404, "Pedido de confirmação expirado ou inexistente")
    return {"ok": True}


def _error(message: str) -> str:
    return json.dumps({"type": "error", "message": message}, ensure_ascii=False) + "\n"


# ---------- Servidores MCP externos (só administradores) ----------


@app.get("/api/mcp", dependencies=[Depends(auth.require_admin)])
def mcp_status():
    return {"config": str(mcp_client.CONFIG_PATH), "servers": mcp_client.hub.status()}


@app.post("/api/mcp/reload", dependencies=[Depends(auth.require_admin)])
async def mcp_reload():
    """Relê o mcp.json e reconecta, sem reiniciar a Distopia."""
    await mcp_client.hub.start()
    return {"config": str(mcp_client.CONFIG_PATH), "servers": mcp_client.hub.status()}


# ---------- Documentos (RAG privado de cada conta) ----------

MODE_LIBRARY = "library"
MODE_CONVERSATION = "conversation"


def _public_document(document: dict) -> dict:
    # O caminho em disco e o dono não saem na API.
    return {key: document[key] for key in ("id", "filename", "chunks", "created_at", "conversation_id")}


@app.get("/api/docs")
def list_documents(
    conversation_id: str | None = Query(None, max_length=64),
    user: dict = Depends(auth.current_user),
):
    """Biblioteca do usuário e, se informada, os arquivos temporários de uma conversa dele."""
    temporary: list[dict] = []
    if conversation_id is not None:
        if storage.get_conversation(conversation_id, user["id"]) is None:
            raise HTTPException(404, "Conversa não encontrada")
        temporary = storage.list_documents(user["id"], conversation_id)
    return {
        "library": [_public_document(d) for d in storage.list_documents(user["id"])],
        "conversation": [_public_document(d) for d in temporary],
    }


@app.post("/api/docs/upload")
async def upload_document(
    file: UploadFile = File(...),
    mode: str = Form(MODE_LIBRARY),
    conversation_id: str | None = Form(None, max_length=64),
    user: dict = Depends(auth.current_user),
):
    """Indexa um documento para a conta da sessão.

    mode=library       -> Biblioteca permanente e privada do usuário.
    mode=conversation  -> vale só para a conversa indicada (criada agora, se não houver).
    """
    if mode not in (MODE_LIBRARY, MODE_CONVERSATION):
        raise HTTPException(400, "Destino inválido para o documento.")

    target: str | None = None
    if mode == MODE_CONVERSATION:
        if conversation_id:
            owned = await anyio.to_thread.run_sync(storage.get_conversation, conversation_id, user["id"])
            if owned is None:
                raise HTTPException(404, "Conversa não encontrada")
            target = conversation_id

    content = await file.read(MAX_UPLOAD_BYTES + 1)
    created_conversation = False
    if mode == MODE_CONVERSATION and target is None:
        target = (await anyio.to_thread.run_sync(storage.create_conversation, user["id"]))["id"]
        created_conversation = True
    try:
        document = await documents.save_upload(user["id"], file.filename or "", content, target)
    except documents.UploadError as exc:
        if created_conversation:  # não deixa uma conversa vazia para trás
            await anyio.to_thread.run_sync(storage.delete_conversation, target, user["id"])
        raise HTTPException(exc.status, exc.message) from exc
    return {
        "status": "ok",
        "filename": document["filename"],
        "chunks_indexed": document["chunks"],
        "document_id": document["id"],
        "mode": mode,
        "conversation_id": target,
    }


@app.delete("/api/docs/{document_id}")
def delete_document(document_id: str, user: dict = Depends(auth.current_user)):
    document = storage.get_document(document_id, user["id"])
    if document is None:
        raise HTTPException(404, "Documento não encontrado")
    documents.remove(document)
    return {"ok": True}


# ---------- Mini monitor (ESP32 + OLED; ver telemetry.py) ----------


@app.get("/api/monitor/status")
async def monitor_status(request: Request):
    """Estado ao vivo, sem cookie de sessão: exige o DISTOPIA_MONITOR_TOKEN no cabeçalho.

    Sem token configurado a rota se comporta como inexistente.
    """
    expected = settings.monitor_token
    if not expected:
        raise HTTPException(404, "Not Found")
    received = request.headers.get("x-monitor-token", "")
    if not secrets.compare_digest(received.encode(), expected.encode()):
        raise HTTPException(401, "Token inválido")
    live = telemetry.snapshot()
    usage = await telemetry.model_usage(request.app.state.http)
    cpu, ram = telemetry.host_usage()
    payload = {
        "v": 1,
        "state": live["state"],
        "model": settings.model[:20],
        "loaded": usage["loaded"],
        "ollama": usage["ollama"],
        "tps": live["tps"],
        "tok": live["tok"],
        "lat_ms": live["lat_ms"],
        "total_ms": live["total_ms"],
        "queue": live["queue"],
        "tool": live["tool"],
        "vram_mb": usage["vram_mb"],
        "gpu": usage["gpu"],
        "cpu": cpu,
        "ram": ram,
        "ts": int(time.time()),
    }
    return JSONResponse(payload, headers={"Cache-Control": "no-store"})


# Por último: tudo que não é /api/* serve o frontend (a tela de login é pública).
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
