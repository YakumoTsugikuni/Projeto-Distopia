# Faz o servidor da Distopia subir sozinho (sem janela) quando você entra no Windows.
#   powershell -ExecutionPolicy Bypass -File servidor-no-login.ps1            instala e já inicia
#   powershell -ExecutionPolicy Bypass -File servidor-no-login.ps1 -Remover   desinstala
# A tarefa roda com a sua conta, sem privilégios de administrador. Log em
# %LOCALAPPDATA%\Distopia\servidor.log.
param([switch]$Remover)
$ErrorActionPreference = "Stop"

$name    = "Distopia - servidor"
$backend = Join-Path $PSScriptRoot "backend"
$pythonw = Join-Path $backend ".venv\Scripts\pythonw.exe"

if ($Remover) {
    Stop-ScheduledTask -TaskName $name -ErrorAction SilentlyContinue
    Unregister-ScheduledTask -TaskName $name -Confirm:$false -ErrorAction SilentlyContinue
    Write-Host "Tarefa '$name' removida." -ForegroundColor Green
    return
}

if (-not (Test-Path $pythonw)) { throw "Não achei $pythonw. Crie a .venv do backend primeiro (ver README)." }

$action   = New-ScheduledTaskAction -Execute $pythonw -Argument "servidor_fundo.pyw" -WorkingDirectory $backend
$trigger  = New-ScheduledTaskTrigger -AtLogOn -User "$env:USERDOMAIN\$env:USERNAME"
# Sem limite de duração; se cair, tenta de novo a cada minuto (até 3 vezes).
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 3 `
    -RestartInterval (New-TimeSpan -Minutes 1) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
$principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive -RunLevel Limited

Register-ScheduledTask -TaskName $name -Action $action -Trigger $trigger -Settings $settings `
    -Principal $principal -Description "Servidor da Distopia (backend em $backend)." -Force | Out-Null
Start-ScheduledTask -TaskName $name
Write-Host "Tarefa '$name' instalada e iniciada. Ela sobe a cada login." -ForegroundColor Green
