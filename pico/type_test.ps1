# «Машинистка»: печатает в плату по USB-порту с заданным темпом и меряет,
# как быстро клавиша проходит (k), когда готов шаг модели (s) и когда приходит подсказка (h).
param([int]$IntervalMs = 120)
function Find-Port { $e = Get-CimInstance Win32_PnPEntity | ? { $_.PNPDeviceID -match 'VID_2E8A&PID_000A' -and $_.Name -match 'COM\d+' }; if ($e) { $e.Name -replace '.*\((COM\d+)\).*', '$1' } }
$p = New-Object System.IO.Ports.SerialPort (Find-Port), 115200
$p.DtrEnable = $true; $p.Encoding = [Text.Encoding]::UTF8; $p.Open()
$sw = [Diagnostics.Stopwatch]::StartNew()
$script:buf = ""; $script:lines = [Collections.Generic.List[object]]::new()
function Pump {
    $script:buf += $p.ReadExisting()
    while (($i = $script:buf.IndexOf("`n")) -ge 0) {
        $script:lines.Add([pscustomobject]@{ t = $sw.Elapsed.TotalMilliseconds; s = $script:buf.Substring(0, $i).TrimEnd("`r") })
        $script:buf = $script:buf.Substring($i + 1)
    }
}
function Wait-Until($ms) { while ($sw.Elapsed.TotalMilliseconds -lt $ms) { Pump } }

$p.Write([byte[]](0x18), 0, 1); Wait-Until 500; $script:lines.Clear()
# '|' — пауза 600 мс (тут ждём подсказку), '<' — Backspace
$script = "привет, как де|<<дела? давно не виде|лись, я завтра смо|гу подойти к тр|ём часам, если ничего не случи|тся"
$sent = [Collections.Generic.List[double]]::new(); $t = $sw.Elapsed.TotalMilliseconds
foreach ($ch in $script.ToCharArray()) {
    if ($ch -eq '|') { $t += 600; continue }
    $t += $IntervalMs; Wait-Until $t
    $sent.Add($sw.Elapsed.TotalMilliseconds)
    if ($ch -eq '<') { $p.Write([byte[]](8), 0, 1) } else { $p.Write([string]$ch) }
}
Wait-Until ($t + 1500); $p.Close()

$k = @($script:lines | ? { $_.s -like "k *" }); $s = @($script:lines | ? { $_.s -like "s *" }); $h = @($script:lines | ? { $_.s -like "h *" })
$echo = for ($i = 0; $i -lt [Math]::Min($k.Count, $sent.Count); $i++) { $k[$i].t - $sent[$i] }
$lag = for ($i = 0; $i -lt [Math]::Min($s.Count, $sent.Count); $i++) { $s[$i].t - $sent[$i] }
$step = $s | % { [double]($_.s.Split(' ')[1]) / 1000 }
function Stat($xs) { $a = @($xs | Sort-Object); "медиана {0:N1} мс, максимум {1:N1} мс" -f $a[[int]($a.Count / 2)], $a[-1] }
"темп: клавиша каждые $IntervalMs мс, нажатий $($sent.Count)"
"клавиша прошла через плату (k): $(Stat $echo)   [$($k.Count) из $($sent.Count)]"
"шаг модели на ядре 1 (s):        $(Stat $step)"
"от нажатия до готового шага:     $(Stat $lag)"
"пересборок контекста: $(($s[-1].s -split ' ')[2])"
$r = @($script:lines | ? { $_.s -like "r *" })
"из них заранее, на паузах: $($r.Count) ($(($r | % { $_.s.Split(' ')[1] + ' мс' }) -join ', '))"
foreach ($x in $h) {
    $last = ($sent | ? { $_ -lt $x.t } | Select -Last 1)
    $f = $x.s.Split(' ')
    "подсказка «{0}» (p={1}), через {2:N0} мс после последней клавиши, считалась {3} мс" -f $f[1], $f[2], ($x.t - $last), $f[3]
}
