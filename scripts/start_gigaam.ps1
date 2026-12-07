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
$env:GIGAAM_GPU = "auto"
# onnxruntime CUDA EP needs cuDNN 9. The STT venv torch is CPU-only; borrow the DLL from a CUDA torch install.
foreach ($lib in @(
    "D:\mycode\qwen3-tts-studio\.venv\Lib\site-packages\torch\lib",
    "D:\mycode\f5-tts-misha2410\.venv\Lib\site-packages\torch\lib"
)) {
    if (Test-Path (Join-Path $lib "cudnn64_9.dll")) {
        $env:PATH = "$lib;$env:PATH"
        break
    }
}
$py = "$root\.venv\Scripts\python.exe"
$log = "$root\.logs"
New-Item -ItemType Directory -Force -Path $log | Out-Null
foreach ($c in Get-NetTCPConnection -LocalPort 9411 -ErrorAction SilentlyContinue) {
    Stop-Process -Id $c.OwningProcess -Force -ErrorAction SilentlyContinue
}
Start-Sleep -Seconds 1
Remove-Item "$log\gigaam.out.log", "$log\gigaam.err.log" -ErrorAction SilentlyContinue
$p = Start-Process -FilePath $py -WorkingDirectory "$root\servers\gigaam-server" `
    -ArgumentList @("-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "9411") `
    -RedirectStandardOutput "$log\gigaam.out.log" -RedirectStandardError "$log\gigaam.err.log" `
    -PassThru -WindowStyle Hidden
Write-Output "gigaam pid=$($p.Id)"
