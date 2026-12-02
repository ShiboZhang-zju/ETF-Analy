<#
.SYNOPSIS
    一键在 Windows 任务计划程序注册/卸载 ETF-Analy 模拟盘每日收盘自动推进任务。

.EXAMPLE
    .\scripts\register_windows_task.ps1
    .\scripts\register_windows_task.ps1 -Unregister
#>

param(
    [switch]$Unregister,
    [string]$TaskName = "ETF-Analy-Paper-Daily",
    [string]$TriggerTime = "16:05"
)

$ErrorActionPreference = "Stop"

if ($Unregister) {
    $existing = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    if ($null -eq $existing) {
        Write-Host "[提示] 未找到定时任务 $TaskName，无需卸载。" -ForegroundColor Yellow
        exit 0
    }
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Host "[已卸载] Windows 定时任务 $TaskName 已移除。" -ForegroundColor Green
    exit 0
}

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$PythonExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$ScriptPath = Join-Path $RepoRoot "paper_trader.py"

if (-not (Test-Path $PythonExe)) {
    throw "未找到虚拟环境 Python: $PythonExe，请先创建并安装 .venv 依赖。"
}
if (-not (Test-Path $ScriptPath)) {
    throw "未找到模拟盘入口脚本: $ScriptPath"
}

$Action = New-ScheduledTaskAction `
    -Execute $PythonExe `
    -Argument "paper_trader.py daily" `
    -WorkingDirectory $RepoRoot

$Trigger = New-ScheduledTaskTrigger -Daily -At $TriggerTime

# StartWhenAvailable: 若关机错过 16:05，下次开机后自动补跑并将历史缺失交易日逐日补登追齐
$Settings = New-ScheduledTaskSettingsSet `
    -StartWhenAvailable `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries

Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $Action `
    -Trigger $Trigger `
    -Settings $Settings `
    -Description "ETF-Analy v1.0 模拟盘每日 16:05 自动收盘盯市、断电补登与周频信号生成" `
    -Force | Out-Null

Write-Host "[注册成功] Windows 定时任务 '$TaskName' 已配置为每日 $TriggerTime 自动运行：" -ForegroundColor Green
Write-Host "  工作目录: $RepoRoot"
Write-Host "  执行命令: $PythonExe paper_trader.py daily"
Write-Host "  特性: 已开启 StartWhenAvailable（断电关机错过后，开机自动补登缺失交易日）"
Write-Host "  卸载命令: .\scripts\register_windows_task.ps1 -Unregister"
