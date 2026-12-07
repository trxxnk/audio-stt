$ErrorActionPreference = "Continue"
$root = "D:\mycode\audio-stt"
Get-Content "$root\.env" | ForEach-Object {
    $line = $_.Trim()
    if (-not $line -or $line.StartsWith("#") -or $line -notmatch "=") { return }
    $i = $line.IndexOf("=")
    Set-Item -Path ("Env:" + $line.Substring(0, $i).Trim()) -Value $line.Substring($i + 1).Trim()
}
$env:PYTHONPATH = "$root\packages\stt_common"
$env:HF_HUB_DISABLE_XET = "1"
foreach ($lib in @(
    "D:\mycode\qwen3-tts-studio\.venv\Lib\site-packages\torch\lib",
    "D:\mycode\f5-tts-misha2410\.venv\Lib\site-packages\torch\lib"
)) {
    if (Test-Path (Join-Path $lib "cudnn64_9.dll")) {
        $env:PATH = "$lib;$env:PATH"
        break
    }
}
$env:HF_HUB_ENABLE_HF_TRANSFER = "0"
$py = "$root\.venv\Scripts\python.exe"
$log = "$root\.logs"
New-Item -ItemType Directory -Force -Path $log | Out-Null

foreach ($port in 9410, 9411) {
    $conns = Get-NetTCPConnection -LocalPort $port -ErrorAction SilentlyContinue
    foreach ($c in $conns) {
        Stop-Process -Id $c.OwningProcess -Force -ErrorAction SilentlyContinue
    }
}
Start-Sleep -Seconds 2

$jobs = @(
    @{ name = "whisper"; dir = "$root\servers\whisper-server"; port = 9410 },
    @{ name = "gigaam"; dir = "$root\servers\gigaam-server"; port = 9411 }
)
foreach ($j in $jobs) {
    $out = Join-Path $log "$($j.name).out.log"
    $err = Join-Path $log "$($j.name).err.log"
    Remove-Item $out, $err -ErrorAction SilentlyContinue
    $p = Start-Process -FilePath $py -WorkingDirectory $j.dir `
        -ArgumentList @("-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "$($j.port)") `
        -RedirectStandardOutput $out -RedirectStandardError $err `
        -PassThru -WindowStyle Hidden
    Write-Output "started $($j.name) pid=$($p.Id) port=$($j.port)"
}
Write-Output "HF_HUB_DISABLE_XET=$env:HF_HUB_DISABLE_XET"
