# 本机原生模式一键启动：优先使用 PostgreSQL + Redis，未安装时自动降级为 SQLite + 内存记忆
# 用法（在项目根目录）： powershell -ExecutionPolicy Bypass -File scripts\start_dev.ps1

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

Write-Host "[1/3] 数据库服务 ..."
$svc = Get-Service -Name "postgresql-16" -ErrorAction SilentlyContinue
if ($svc) {
    if ($svc.Status -ne "Running") {
        Start-Service -Name "postgresql-16"
        Start-Sleep -Seconds 2
    }
    Write-Host "      postgresql-16: $((Get-Service postgresql-16).Status)"
} elseif (-not $env:DATABASE_URL) {
    $env:DATABASE_URL = "sqlite:///./data/shop.db"
    Write-Host "      未检测到 postgresql-16，已自动降级为 SQLite (data/shop.db)"
}

Write-Host "[2/3] 会话记忆 (Redis :6379) ..."
$redisListening = Get-NetTCPConnection -LocalPort 6379 -State Listen -ErrorAction SilentlyContinue
if (-not $redisListening) {
    $redisHome = if ($env:REDIS_HOME) { $env:REDIS_HOME } else { "E:\Redis" }
    $exe = Join-Path $redisHome "redis-server.exe"
    $conf = Join-Path $redisHome "redis.windows.conf"
    if (Test-Path $exe) {
        Start-Process -FilePath $exe -ArgumentList "`"$conf`"" -WindowStyle Hidden
        Start-Sleep -Seconds 2
        $redisListening = Get-NetTCPConnection -LocalPort 6379 -State Listen -ErrorAction SilentlyContinue
    }
}
if ($redisListening) {
    Write-Host "      redis: listening :6379"
} else {
    $env:REDIS_URL = "memory"
    Write-Host "      Redis 未启动，已自动降级为进程内内存记忆 (REDIS_URL=memory)"
}

$bindHost = if ($env:APP_HOST) { $env:APP_HOST } else { "0.0.0.0" }
$bindPort = if ($env:PORT) { $env:PORT } elseif ($env:APP_PORT) { $env:APP_PORT } else { "8000" }
$lanIp = (Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
    Where-Object { $_.IPAddress -notlike "127.*" -and $_.IPAddress -notlike "169.254.*" -and $_.PrefixOrigin -ne "WellKnown" } |
    Select-Object -First 1 -ExpandProperty IPAddress)

Write-Host "[3/3] FastAPI http://localhost:$bindPort ..."
if ($lanIp -and $bindHost -eq "0.0.0.0") {
    Write-Host "      局域网访问：http://${lanIp}:${bindPort}（需放行 Windows 防火墙端口 $bindPort）"
}
$python = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    throw "找不到 .venv。请先执行： py -3.13 -m venv .venv; .\.venv\Scripts\pip install -r requirements.txt"
}
# Qdrant 使用客户端本地模式（QDRANT_MODE=local），无需单独启动服务
& $python -m uvicorn app.main:app --host $bindHost --port $bindPort --proxy-headers --forwarded-allow-ips="*"
