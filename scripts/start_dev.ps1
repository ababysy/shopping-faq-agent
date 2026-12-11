# 本机原生模式一键启动：PostgreSQL 服务 + Redis 便携版 + FastAPI
# 用法（在项目根目录）： powershell -ExecutionPolicy Bypass -File scripts\start_dev.ps1

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

Write-Host "[1/3] PostgreSQL 服务 postgresql-16 ..."
$svc = Get-Service -Name "postgresql-16" -ErrorAction SilentlyContinue
if (-not $svc) {
    throw "找不到 postgresql-16 服务，请先安装 PostgreSQL 16（见 docs/06）"
}
if ($svc.Status -ne "Running") {
    Start-Service -Name "postgresql-16"
    Start-Sleep -Seconds 2
}
Write-Host "      postgresql-16: $((Get-Service postgresql-16).Status)"

Write-Host "[2/3] Redis :6379 ..."
$redisListening = Get-NetTCPConnection -LocalPort 6379 -State Listen -ErrorAction SilentlyContinue
if (-not $redisListening) {
    $redisHome = if ($env:REDIS_HOME) { $env:REDIS_HOME } else { "E:\Redis" }
    $exe = Join-Path $redisHome "redis-server.exe"
    $conf = Join-Path $redisHome "redis.windows.conf"
    if (-not (Test-Path $exe)) {
        throw "找不到 Redis：$exe（可设置环境变量 REDIS_HOME）"
    }
    Start-Process -FilePath $exe -ArgumentList "`"$conf`"" -WindowStyle Hidden
    Start-Sleep -Seconds 2
}
$redisListening = Get-NetTCPConnection -LocalPort 6379 -State Listen -ErrorAction SilentlyContinue
if (-not $redisListening) {
    throw "Redis 未监听 6379，请检查 E:\Redis\redis.windows.conf"
}
Write-Host "      redis: listening :6379"

Write-Host "[3/3] FastAPI http://localhost:8000 ..."
$python = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    throw "找不到 .venv。请先执行： py -3.13 -m venv .venv; .\.venv\Scripts\pip install -r requirements.txt"
}
# Qdrant 使用客户端本地模式（QDRANT_MODE=local），无需单独启动服务
& $python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
