param(
    [Parameter(Mandatory=$true)]
    [ValidateSet('Quick','Scheduler','ShortCalls','Capacity','SoakSmoke','Soak')]
    [string]$Mode,
    [Parameter(Mandatory=$true)]
    [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_-]{0,50}$')]
    [string]$Tag,
    [switch]$Detach
)

$ErrorActionPreference = 'Stop'
if (-not $env:TB_HOME) { throw 'Set TB_HOME to the device workspace (repo, hef, envs, tools, _scripts and lab).' }
$root = Join-Path $env:TB_HOME 'remedy-1208'
$py = Join-Path $env:TB_HOME 'envs\tb\python.exe'
$cli = 'C:\Program Files\HailoRT\bin\hailortcli.exe'
$runs = Join-Path $root 'runs'
$out = Join-Path $runs $Tag
$dispatchLog = Join-Path $runs "$Tag.launch.log"
New-Item -ItemType Directory -Path $runs -Force | Out-Null
foreach ($p in @($py, $cli, "$root\workflow.py", "$root\device_calls.py")) {
    if (-not (Test-Path -LiteralPath $p -PathType Leaf)) { throw "Missing file $p" }
}
if (Test-Path -LiteralPath $out) { throw "Run output already exists: $out" }
if ($Detach) {
    if ($Mode -ne 'Soak') { throw 'Detach is for the long soak' }
    if (Test-Path -LiteralPath $dispatchLog) { throw "Launcher log already exists: $dispatchLog" }
    $line = "cmd.exe /d /c powershell.exe -NoProfile -ExecutionPolicy Bypass -File $root\run_remedy.ps1 -Mode $Mode -Tag $Tag > $dispatchLog 2>&1"
    $child = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$line; CurrentDirectory=$root}
    if ($child.ReturnValue -ne 0) { throw "Win32_Process.Create returned $($child.ReturnValue). See RUNBOOK.md for foreground invocation." }
    "Launcher PID $($child.ProcessId), log $dispatchLog"
    exit 0
}

$lock = [System.IO.File]::Open("$root\device.lock", 'OpenOrCreate', 'ReadWrite', 'None')
try {
    if (Get-Process -Name python,pythonw,hailortcli -ErrorAction SilentlyContinue) {
        throw 'A Python or HailoRT CLI process is active. Release the device before the run.'
    }
    Set-Location $root
    $env:PYTHONUTF8 = '1'
    $env:PYTHONUNBUFFERED = '1'
    $env:PYTHONDONTWRITEBYTECODE = '1'
    $env:TRACEBRIEF_DEVICE_GUARD = 'on'
    $env:TRACEBRIEF_FFMPEG = Join-Path $env:TB_HOME 'tools\ffmpeg\bin\ffmpeg.exe'
    $env:TRACEBRIEF_FFPROBE = Join-Path $env:TB_HOME 'tools\ffmpeg\bin\ffprobe.exe'
    Remove-Item Env:TRACEBRIEF_HAILO_DETECTOR -ErrorAction SilentlyContinue

    function Invoke-DeviceCalls($name, $target, $logs) {
        $scan = & $cli scan
        $rc = $LASTEXITCODE
        $scan | Out-File -Encoding utf8 "$logs\$name.scan.log"
        if ($rc -ne 0 -or (@($scan | Select-String -Pattern 'Device:\s*usb/').Count -ne 1)) {
            throw "Expected exactly one enumerated USB device before $name"
        }
        $proc = Start-Process -FilePath $py -ArgumentList @('-B', "$root\device_calls.py", $name, $target) -RedirectStandardOutput "$logs\$name.stdout.log" -RedirectStandardError "$logs\$name.stderr.log" -PassThru
        $null = $proc.Handle
        if (-not $proc.WaitForExit(900000)) {
            & taskkill.exe /PID $proc.Id /T /F | Out-File -Encoding utf8 "$logs\$name.watchdog.log"
            throw "Device call experiment $name exceeded 15 minutes. Inspect logs and device enumeration."
        }
        $code = $proc.ExitCode
        "$name exit=$code" | Out-Host
        if (-not (Test-Path -LiteralPath "$target\result.json")) { throw "$name ended without a result. Read its stderr log." }
        Start-Sleep -Seconds 8
        return $code
    }

    if ($Mode -in @('Quick','Scheduler','ShortCalls')) {
        New-Item -ItemType Directory -Path $out | Out-Null
        $codes = [ordered]@{}
        if ($Mode -in @('Quick','Scheduler')) {
            $codes['scheduler'] = Invoke-DeviceCalls 'scheduler' "$out\scheduler" $out
        }
        if ($Mode -in @('Quick','ShortCalls')) {
            $codes['short-calls'] = Invoke-DeviceCalls 'short-calls' "$out\short-calls" $out
        }
        if ($Mode -eq 'Quick') {
            & $py -B "$root\workflow.py" capacity "$out\capacity"
            $codes['capacity'] = $LASTEXITCODE
        }
        $codes | ConvertTo-Json | Set-Content -Encoding utf8 "$out\exit-codes.json"
        if ($codes.Values | Where-Object { $_ -ne 0 }) { exit 1 }
        exit 0
    }

    $command = @{ Capacity='capacity'; SoakSmoke='soak-smoke'; Soak='soak' }[$Mode]
    & $py -B "$root\workflow.py" $command $out
    exit $LASTEXITCODE
} finally {
    $lock.Dispose()
}
