# Прошить target/keyboard-lm-pico.uf2 и прочитать замеры с платы.
# Если на плате уже наша прошивка, она сама уходит в режим прошивки по команде с ПК;
# иначе подключи плату с зажатой кнопкой BOOTSEL.
$uf2 = Join-Path $PSScriptRoot "target\keyboard-lm-pico.uf2"
function Find-Port { $e = Get-CimInstance Win32_PnPEntity | ? { $_.PNPDeviceID -match 'VID_2E8A&PID_000A' -and $_.Name -match 'COM\d+' }; if ($e) { $e.Name -replace '.*\((COM\d+)\).*', '$1' } }
function Find-Drive { (Get-Volume | ? FileSystemLabel -eq 'RPI-RP2' | Select -First 1).DriveLetter }
$port = Find-Port
# 0x02 — команда новой прошивки, «b» — старой
if ($port) { try { $p = New-Object System.IO.Ports.SerialPort $port, 115200; $p.Open(); $p.Write([byte[]](2, 98), 0, 2); Start-Sleep -Milliseconds 200; $p.Close() } catch {} }
"жду диск RPI-RP2..."
while (-not ($d = Find-Drive)) { Start-Sleep -Milliseconds 500 }
Start-Sleep 2; Copy-Item $uf2 "${d}:\"
$t0 = Get-Date; $port = $null
while (-not $port -and ((Get-Date) - $t0).TotalSeconds -lt 120) { Start-Sleep 1; $port = Find-Port }
if (-not $port) { "плата не появилась как COM-порт"; exit 1 }
"прошито ($port), замеры (около 20 с)..."
Start-Sleep 1
$p = New-Object System.IO.Ports.SerialPort $port, 115200; $p.DtrEnable = $true; $p.Encoding = [Text.Encoding]::UTF8
$p.Open(); Start-Sleep -Milliseconds 300; $p.Write([byte[]](5), 0, 1)
$text = ""; $t0 = Get-Date
while ($text -notmatch "конец отчёта" -and ((Get-Date) - $t0).TotalSeconds -lt 90) { Start-Sleep -Milliseconds 200; $text += $p.ReadExisting() }
$p.Close()
$text
