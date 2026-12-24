# Distopia

Assistente de IA 100% local (Ollama + FastAPI + frontend web próprio).

## Estrutura

```
backend/
  Modelfile              modelo customizado `distopia` (qwen2.5-coder:7b)
  requirements.txt
  .env.example           configuração (copie para .env)
  app/
    __main__.py          python -m app  -> inicia o servidor
    main.py              rotas da API + frontend estático + cabeçalhos de segurança
    config.py            configuração via .env / variáveis de ambiente
    auth.py              contas (scrypt), sessão em cookie, administrador, bloqueio de força bruta
    set_password.py      python -m app.set_password [usuario]
    ollama_client.py     streaming de /api/chat do Ollama
    agent.py             laço modelo <-> ferramentas
    tools/
      __init__.py        registro de ferramentas, níveis de risco, validação
      sandbox.py         confinamento de caminhos às pastas permitidas
      listar_diretorio.py  (leitura)
      procurar.py          (leitura — acha pastas e arquivos pelo nome em todas as pastas liberadas)
      ler_arquivo.py       (leitura, paginada)
      criar_arquivo.py     (escrita — pede confirmação; cria as pastas do caminho)
      buscar_documentos.py (leitura — RAG sob demanda nos documentos da conta)
      context.py           conta e conversa do turno (ToolContext)
    confirmations.py     pedidos de confirmação pendentes (POST /api/confirm)
    storage.py           contas, conversas e registro de documentos em SQLite (%LOCALAPPDATA%\Distopia\distopia.db)
    chat.py              um turno: histórico do banco -> agente -> gravação (e agenda o resumo)
    memory.py            resumo automático do início de conversas longas
    telemetry.py         estado ao vivo para o mini monitor (GET /api/monitor/status, com token próprio)
    modes.py             Tipos de Esforço e Tipos de Retorno (num_ctx, num_predict, ferramentas, RAG)
    mcp_client.py        servidores MCP externos (mcp.json) viram ferramentas da Distopia
    mcp_server.py        a Distopia como servidor MCP (stdio) para Claude Code, VS Code etc.
    documents.py         upload: arquivo em disco + registro + vetores; remoção; migração dos antigos
    rag/                 embeddings (Ollama), indexação e busca no ChromaDB, sempre filtradas por dono
  tests/
frontend/
  index.html  style.css  app.js     login + chat com streaming
esp32/                   mini monitor (ESP32 + OLED): firmware e instruções em esp32/README.md
src-tauri/               aplicativo desktop (Tauri v2)
  src/main.rs            inicia o backend, espera responder e abre a interface
  shell/                 tela de carregamento local
  icons/                 ícones gerados a partir de frontend/assets/logo-1024.png
  tauri.conf.json
workspace/               pasta de trabalho padrão da Distopia (criada ao iniciar)
```

## Primeira execução (PowerShell, dentro de `backend/`)

```powershell
ollama pull qwen2.5-coder:7b
ollama create distopia -f Modelfile
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m app
```

Também é preciso o modelo de embeddings do RAG: `ollama pull nomic-embed-text`.

### Ollama: mais contexto na mesma VRAM

O contexto padrão é de 16384 tokens e pressupõe duas variáveis de usuário no Windows (depois,
feche o Ollama pela bandeja e abra de novo):

```powershell
[Environment]::SetEnvironmentVariable('OLLAMA_FLASH_ATTENTION', '1', 'User')
[Environment]::SetEnvironmentVariable('OLLAMA_KV_CACHE_TYPE', 'q8_0', 'User')
```

Medido na RX 7600, 100% na GPU: 8k = 4,6 GB, 16k = 4,8 GB, 32k = 5,2 GB (antes, sem elas, 8k
ocupava 5,1 GB). Sem as variáveis, use `DISTOPIA_NUM_CTX=8192`.

A pasta dos modelos é definida nas **configurações do app do Ollama** ("Model location"); a variável
`OLLAMA_MODELS` é ignorada quando o app está configurado.

## Conversas longas e contexto

- O histórico enviado ao modelo inclui as ferramentas usadas nos turnos anteriores (resultados
  longos encurtados), para ele não "lembrar" errado o que aconteceu.
- Quando uma conversa passa de ~60% do orçamento de contexto, o início dela é resumido pelo próprio
  modelo, em segundo plano, depois da resposta (`memory.py`). Os turnos recentes continuam inteiros
  e o histórico completo continua visível na interface.
- A busca nos documentos descarta trechos muito menos relevantes que o melhor, emenda trechos
  vizinhos do mesmo arquivo e limita o resultado a ~3.000 caracteres.

## Esforço e Retorno

Dois seletores abaixo do campo de mensagem, independentes entre si (`app/modes.py`):

| Esforço | `num_ctx` | Ferramentas e documentos | Passos do agente |
|---|---|---|---|
| Baixo | 4096 | nenhuma (responde com o que sabe) | 1 |
| Médio | 8192 | todas as da conta; RAG com 3 trechos (~2.000 caracteres) | 3 |
| Alto (padrão) | `DISTOPIA_NUM_CTX` | todas; RAG com 6 trechos (~4.500 caracteres) | 5 |

| Retorno | `num_predict` | Estilo |
|---|---|---|
| Resumo | 250 | curto, em tópicos |
| Conversa (padrão) | `DISTOPIA_NUM_PREDICT` (700) | o da persona, sem nota extra |
| Projetos | 4096 | completo: código inteiro, seções |
| Historiador | escolhido (100 a 8192) | aprofundado |

- A nota de formato vai no fim da sua mensagem, só no pedido ao modelo (não no banco nem na tela).
  Não é uma mensagem `system`: no Ollama ela substituiria o SYSTEM do Modelfile.
- Se a resposta pedida não couber no contexto do esforço, o teto é reduzido e a interface mostra o
  "teto efetivo" (ex.: Médio + Historiador 8192 = ~4.500).
- Trocar de esforço muda o `num_ctx`: a primeira mensagem depois da troca espera o Ollama recarregar
  o modelo (alguns segundos). O Alto usa o mesmo `num_ctx` do pré-aquecimento.
- A escolha fica salva na conta (`GET`/`PUT /api/me/preferences`) e vale em qualquer dispositivo; o
  `/api/chat` aceita `effort_level`, `response_mode` e `custom_max_tokens` por mensagem. Clientes que
  não os enviam (a CLI, por exemplo) usam o que está salvo na conta.

## Contas

- Cada pessoa tem uma conta (usuário + senha). Conversas, documentos e buscas são isolados por conta —
  nem o administrador vê os dados dos outros.
- **Não há cadastro aberto.** A primeira conta é criada na tela de entrada, só a partir deste PC, e é a
  administradora. As demais o administrador cria em **Conta** (barra lateral), onde também redefine senhas
  e remove contas (o que apaga conversas, arquivos e vetores daquela conta).
- **Quem já usava a senha única:** na primeira execução ela vira a senha da conta `admin`, que recebe as
  conversas e os documentos que já existiam.
- Senha esquecida: `.\.venv\Scripts\python.exe -m app.set_password [usuario]` (sem argumento: o administrador).
- As ferramentas de arquivos do PC (`listar_diretorio`, `ler_arquivo`, `criar_arquivo`) são exclusivas de
  administradores: não são oferecidas ao modelo em contas comuns e, se ele as chamar mesmo assim, a
  execução recusa com um erro claro. `criar_arquivo` cria as pastas do caminho que faltarem.
- Pastas liberadas: `DISTOPIA_ALLOWED_ROOTS` aceita várias, separadas por `;` (ver `backend/.env.example`).

## Documentos (RAG privado)

O botão **＋** ao lado da mensagem envia PDF, MD ou TXT (até 20 MB), com duas opções:

- **Adicionar à minha Biblioteca** — guardado em `Biblioteca\<id da conta>\` e consultado em todas as
  conversas daquela conta.
- **Usar só nesta conversa** — guardado em `Temporarios\<id da conta>\<id da conversa>\`, consultado só ali
  e apagado junto com a conversa.

A busca é **sob demanda**: é a ferramenta `buscar_documentos`, que o modelo aciona quando a pergunta cita
um documento ("segundo a especificação…", "no PDF que enviei…", "na minha biblioteca…"). Conversa comum
não consulta o índice. A ferramenta só é oferecida a contas que têm documentos, lista os nomes deles na
própria descrição, busca na Biblioteca da conta + anexos da conversa e devolve os trechos com o nome do
arquivo, para a resposta citar a fonte. O dono vem da sessão, nunca dos argumentos. "Alimentar a IA" é isso: indexar e
recuperar — o modelo não é treinado nem modificado. Todo vetor no ChromaDB leva `owner_id` (e
`conversation_id` nos temporários), e toda busca filtra por eles; vetores antigos sem dono não aparecem
para ninguém até a migração entregá-los ao administrador.

Abra http://localhost:8000. Depois de uma resposta, `ollama ps` deve mostrar `100% GPU`.

Testes: `.\.venv\Scripts\python.exe -m unittest discover -s tests -t .`

### Avaliação com o modelo de verdade

Os testes acima não usam o Ollama. Para medir o comportamento real da Distopia (chama a ferramenta
certa? pede autorização? inventa nome, caminho ou número? diz que fez sem ter feito?), rode a bateria
de casos em `evals/`. Ela usa pastas e dados falsos e temporários, nunca os seus:

```powershell
.\.venv\Scripts\python.exe -m evals.run              # uma volta, ~1 min
.\.venv\Scripts\python.exe -m evals.run -n 3 -v      # 3 voltas, mostra chamadas e respostas
.\.venv\Scripts\python.exe -m evals.run --blender    # inclui o Blender (aberto, add-on MCP ligado)
.\.venv\Scripts\python.exe -m evals.run --base qwen3:8b   # mesmo Modelfile sobre outro modelo base
```

Rode depois de mudar o Modelfile, o prompt ou trocar de modelo, e compare a nota. As travas do
backend contra resposta desonesta ficam em `app/honesty.py` e `app/tools/intent.py`.

## MCP (Model Context Protocol)

### Distopia usando servidores MCP (cliente)

Crie `%LOCALAPPDATA%\Distopia\mcp.json` (mesmo formato do Claude Desktop):

```json
{
  "mcpServers": {
    "github": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-github"],
      "env": {"GITHUB_PERSONAL_ACCESS_TOKEN": "..."},
      "tools": ["search_repositories", "get_file_contents"],
      "auto_approve": ["search_repositories"]
    },
    "remoto": {"url": "http://127.0.0.1:9000/mcp"}
  }
}
```

- As ferramentas aparecem para o modelo como `<servidor>__<ferramenta>`, **só para administradores**
  (na lista e na execução).
- Toda ferramenta MCP pede confirmação na interface, exceto as listadas em `auto_approve`. As
  anotações do próprio servidor não dispensam a confirmação.
- `tools` limita o que é oferecido; no total entram no máximo 16 ferramentas MCP (cada uma custa
  tokens em toda mensagem).
- Status e recarga: **Conta → Servidores MCP** (ou `GET /api/mcp` e `POST /api/mcp/reload`). Um
  servidor que não sobe aparece com o erro e não impede a Distopia de iniciar.

### Outros clientes usando a Distopia (servidor)

A Distopia vira um servidor MCP via **stdio**, preso a uma conta, com três ferramentas de leitura:
`buscar_documentos`, `listar_documentos` e `perguntar_distopia` (modelo local, sem ferramentas).
Nada é aberto na rede.

```powershell
# Claude Code, com o projeto (troque guilherme pela sua conta):
claude mcp add distopia -- "C:\caminho\Projeto Distopic\backend\.venv\Scripts\python.exe" "C:\caminho\Projeto Distopic\backend\distopia_mcp.py" --usuario guilherme
```

Sem `--usuario`, usa o primeiro administrador. Em outros clientes (VS Code, Cursor, Claude Desktop),
use o mesmo comando e argumentos na configuração de servidores MCP deles.

## Terminal (CLI)

`distopia` conversa com a Distopia pelo terminal. Ele é um cliente do servidor, como o aplicativo
desktop: usa as mesmas contas, conversas, ferramentas e pedidos de autorização. O servidor precisa
estar rodando.

Uma vez só (em `backend/`), gere o `distopia.exe` na raiz do projeto; rode de novo se mover o projeto
ou recriar o `.venv`:

```powershell
.\.venv\Scripts\python.exe instalar_cli.py
```

Com a raiz do projeto no PATH do usuário, funciona de qualquer pasta:

```powershell
distopia                          # conversa interativa (/ajuda mostra os comandos)
distopia "o que tem no desktop?"  # uma pergunta só
distopia --servidor http://cagatronco2000   # outro servidor (ou a variável DISTOPIA_SERVER_URL)
distopia --salvar-servidor http://cagatronco2000   # grava o servidor padrão deste computador
```

Em outro computador, sem clonar o projeto, veja "Um amigo usando a Distopia pelo terminal" em Acesso remoto.

Na primeira vez pede usuário e senha. Depois a sessão fica salva em
`%LOCALAPPDATA%\Distopia\cli-sessao.json` (só o cookie, nunca a senha) até o servidor reiniciar ou você
usar `/logout`. Ações que alteram algo pedem `autorizar? [s/N]` no próprio terminal. Ctrl+C interrompe
uma resposta; no prompt, só fecha com um segundo Ctrl+C (ou `/sair`). É um `.exe`, e não um `.cmd`,
porque arquivo em lotes pergunta "Deseja finalizar o arquivo em lotes?" a cada Ctrl+C.

## Aplicativo desktop (Tauri)

O aplicativo é só uma **janela para o servidor da Distopia**: ele não inclui nem inicia o backend.
Abre, espera o servidor responder (mostrando "Aguardando o servidor…" enquanto isso) e carrega a
interface. Há um servidor só, o deste projeto, com o `backend\.env`.

### Servidor sempre de pé

Para o servidor subir sozinho, sem janela, sempre que você entrar no Windows (na raiz do projeto):

```powershell
powershell -ExecutionPolicy Bypass -File servidor-no-login.ps1
```

Cria a tarefa agendada "Distopia - servidor" (com a sua conta, sem administrador) e já a inicia.
Log: `%LOCALAPPDATA%\Distopia\servidor.log`. Para remover: o mesmo comando com `-Remover`. Sem a
tarefa, basta `.\.venv\Scripts\python.exe -m app` em `backend`.

### Endereço do servidor

Padrão: `http://127.0.0.1:8000` (ou a porta de `DISTOPIA_PORT`). Para usar outro servidor (pelo Caddy,
ou outro PC), defina a variável de usuário `DISTOPIA_SERVER_URL`, por exemplo
`[Environment]::SetEnvironmentVariable('DISTOPIA_SERVER_URL', 'https://distopia.exemplo', 'User')`.

### Compilar e instalar

Requer Rust e Microsoft C++ Build Tools. Para testar, dentro de `src-tauri/`: `cargo run`. Para o
instalador, na raiz do projeto:

```powershell
powershell -ExecutionPolicy Bypass -File build-desktop.ps1
```

Gera o instalador em `%LOCALAPPDATA%\Distopia\build\release\bundle\nsis\`. Como o aplicativo não traz o
backend, mudanças no código do servidor **não** exigem gerar o instalador de novo: basta reiniciar o
servidor. Os arquivos de compilação ficam em `%LOCALAPPDATA%\Distopia\build` (ver
`src-tauri/.cargo/config.toml`).

## Acesso remoto

- **Cloudflare Tunnel:** `cloudflared tunnel --url http://localhost:8000` (o servidor pode continuar em `127.0.0.1`).
- **Rede local:** defina `DISTOPIA_HOST=0.0.0.0` no `.env`. Pela LAN o tráfego é HTTP sem criptografia.
- **Tailscale:** veja abaixo.

### Um amigo usando a Distopia pelo terminal (Tailscale)

O amigo instala só o cliente de terminal; o modelo, o banco e as ferramentas continuam neste PC.

**No servidor (você), uma vez:**

1. **Publicar na tailnet.** Com o servidor rodando em `127.0.0.1:8000` (o padrão, sem mexer no `.env`):

   ```powershell
   tailscale serve --bg 8000
   ```

   A Distopia passa a responder em `https://<nome-do-pc>.<sua-tailnet>.ts.net` (o comando mostra o
   endereço), com HTTPS, só para quem está na tailnet: nada abre na rede local nem no firewall do
   Windows. Se o Tailscale pedir, ative HTTPS no painel (DNS → HTTPS Certificates). Para desfazer:
   `tailscale serve --https=443 off`.
2. **Compartilhar só este PC.** No painel do Tailscale (Machines), menu `…` deste PC → **Share** →
   copie o link de convite e mande para o amigo. Ele enxerga só esta máquina, não o resto da sua rede.
3. **Criar a conta dele.** Na Distopia, como administrador: painel da conta → criar conta. Conta comum
   conversa e usa os próprios documentos, mas não mexe em arquivos deste PC nem autoriza ações.

**No computador do amigo:**

1. Instalar o Tailscale, entrar com a conta dele e aceitar o convite.
2. Instalar o Git (o pipx baixa o cliente direto do GitHub), o Python 3.10+ e o pipx (`python -m pip install --user pipx` e `python -m pipx ensurepath`;
   feche e abra o terminal).
3. Instalar o cliente e gravar o endereço do servidor:

   ```bash
   pipx install "git+https://github.com/YakumoTsugikuni/Projeto-Distopia#subdirectory=backend"
   distopia --salvar-servidor https://<nome-do-pc>.<sua-tailnet>.ts.net
   distopia
   ```

   Na primeira vez pede usuário e senha. Para atualizar quando o cliente mudar: `pipx upgrade distopia-cli`.

Problemas comuns: "Servidor fora do ar" é o Tailscale desligado em um dos lados, o PC do servidor
dormindo ou o `tailscale serve` desfeito. As tentativas de login erradas contam para todos: 5 erros
seguidos bloqueiam o login por 5 minutos, inclusive o seu.

## Adicionando uma ferramenta

1. Crie `app/tools/<nome>.py` com um modelo `Args` (Pydantic, `extra="forbid"`) e uma função `run(args) -> str`.
2. Passe todo caminho por `sandbox.resolve_path()`.
3. Registre em `TOOLS` (`app/tools/__init__.py`) com o `Risk` correto. Ferramentas `WRITE`/`EXECUTE`
   só rodam depois que o usuário clica em Autorizar na interface; forneça um `describe(args)`
   que diga exatamente o que será feito.

Depois de alterar o `Modelfile`, rode `ollama create distopia -f Modelfile` de novo.
