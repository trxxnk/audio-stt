$ErrorActionPreference = "Continue"
$root = "D:\mycode\audio-stt"
$env:STT_GATEWAY_URL = "http://127.0.0.1:9400"
$env:STT_DEMO_PORT = "9420"
$py = "$root\.venv\Scripts\python.exe"
$log = "$root\.logs"
New-Item -ItemType Directory -Force -Path $log | Out-Null
foreach ($c in Get-NetTCPConnection -LocalPort 9420 -ErrorAction SilentlyContinue) {
    Stop-Process -Id $c.OwningProcess -Force -ErrorAction SilentlyContinue
}
Start-Sleep -Seconds 1
Remove-Item "$log\demo.out.log", "$log\demo.err.log" -ErrorAction SilentlyContinue
$p = Start-Process -FilePath $py -WorkingDirectory "$root\gateway\stt-gateway" `
    -ArgumentList @("demo\app.py") `
    -RedirectStandardOutput "$log\demo.out.log" -RedirectStandardError "$log\demo.err.log" `
    -PassThru -WindowStyle Hidden
Write-Output "demo pid=$($p.Id) http://127.0.0.1:9420"
