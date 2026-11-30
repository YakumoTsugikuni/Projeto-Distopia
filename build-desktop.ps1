# Gera o instalador do aplicativo desktop da Distopia.
# O aplicativo é só uma janela que acessa o servidor da Distopia (ele não inclui
# nem inicia o backend). Para o servidor subir sozinho no login: servidor-no-login.ps1.
# Requisitos: Rust, Microsoft C++ Build Tools e Node.js.
$ErrorActionPreference = "Stop"

$root = $PSScriptRoot
$env:Path = "$env:USERPROFILE\.cargo\bin;$env:Path"

Write-Host "== Instalador (Tauri) ==" -ForegroundColor Cyan
Push-Location $root
try {
    npx --yes "@tauri-apps/cli@2" build
    if ($LASTEXITCODE) { throw "tauri build falhou" }
} finally { Pop-Location }

$installer = Get-ChildItem (Join-Path $env:LOCALAPPDATA "Distopia\build\release\bundle\nsis") -Filter *.exe |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1
Write-Host "Instalador pronto: $($installer.FullName)" -ForegroundColor Green
