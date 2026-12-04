Add-Type -AssemblyName System.Speech
$out = "D:\mycode\audio-stt\.logs\sapi_test.wav"
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.Rate = -2
$s.SetOutputToWaveFile($out)
$s.Speak("Privet, eto proverka raspoznavaniya rechi GigaAM.")
$s.Dispose()
Write-Output "wrote $out size=$((Get-Item $out).Length)"
