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
$py = "$root\.venv\Scripts\python.exe"
$log = "$root\.logs"
New-Item -ItemType Directory -Force -Path $log | Out-Null
foreach ($c in Get-NetTCPConnection -LocalPort 9410 -ErrorAction SilentlyContinue) {
    Stop-Process -Id $c.OwningProcess -Force -ErrorAction SilentlyContinue
}
Start-Sleep -Seconds 2
Remove-Item "$log\whisper.out.log", "$log\whisper.err.log" -ErrorAction SilentlyContinue
$p = Start-Process -FilePath $py -WorkingDirectory "$root\servers\whisper-server" `
    -ArgumentList @("-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "9410") `
    -RedirectStandardOutput "$log\whisper.out.log" -RedirectStandardError "$log\whisper.err.log" `
    -PassThru -WindowStyle Hidden
Write-Output "whisper pid=$($p.Id)"
