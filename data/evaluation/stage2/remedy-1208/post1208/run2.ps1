param(
    # One experiment, a comma-separated list run in that order (E5,E10,E8), or All (E5,E10,E12,E8).
    [Parameter(Mandatory=$true)]
    [ValidatePattern('^(All|(E5|E8|E10|E12)(,(E5|E8|E10|E12))*)$')]
    [string]$Mode,
    [Parameter(Mandatory=$true)]
    [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_-]{0,50}$')]
    [string]$Tag,
    [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_-]{0,50}$')]
    [string]$SoakTag,
    [string]$Setup,
    # How long each experiment waits for the device lock, for example while the remedy soak still holds it.
    [ValidateRange(0, 1440)]
    [int]$WaitMinutes = 0,
    [switch]$Detach
)

$ErrorActionPreference = 'Stop'
if (-not $env:TB_HOME) { throw 'Set TB_HOME to the device workspace.' }
$root = Join-Path $env:TB_HOME 'remedy-1208'
$py = Join-Path $env:TB_HOME 'envs\tb\python.exe'
$runs = Join-Path $root 'runs'
# E8 kills a device-holding worker and may leave the UGen300 off the bus, so All runs it last.
if ($Mode -eq 'All') { $experiments = @('E5','E10','E12','E8') } else { $experiments = @($Mode.ToUpperInvariant() -split ',') }
if (@($experiments | Select-Object -Unique).Count -ne $experiments.Count) { throw 'List each experiment once.' }
if ($experiments.Count -gt 1 -and $Tag.Length -gt 47) { throw 'Use a tag of up to 47 characters for a list of experiments.' }
if ($SoakTag) { $env:TB_SOAK_TAG = $SoakTag }
if ($Setup) { $env:TB_RUN_SETUP = $Setup }

function Format-Literal([string]$value) { "'" + $value.Replace("'", "''") + "'" }

if ($Detach) {
    New-Item -ItemType Directory -Path $runs -Force | Out-Null
    $launchLog = Join-Path $runs "$Tag.launch.log"
    if (Test-Path -LiteralPath $launchLog) { throw "Launcher log already exists: $launchLog" }
    # Encode the PowerShell invocation so paths and setup notes survive the WMI command line.
    $call = "`$ProgressPreference = 'SilentlyContinue'; & $(Format-Literal $PSCommandPath) -Mode $(Format-Literal ($experiments -join ',')) -Tag $(Format-Literal $Tag) -WaitMinutes $WaitMinutes"
    if ($env:TB_SOAK_TAG) { $call += " -SoakTag $(Format-Literal $env:TB_SOAK_TAG)" }
    if ($env:TB_RUN_SETUP) { $call += " -Setup $(Format-Literal $env:TB_RUN_SETUP)" }
    # Merge every stream into plain text output; an encoded command would otherwise write CLIXML to stderr.
    $call += ' *>&1; exit $LASTEXITCODE'
    $encoded = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($call))
    # Win32_Process.Create starts the launcher outside the SSH session, so it survives the session ending.
    # cmd.exe keeps its console output in the launch log. Run paths contain no spaces.
    $line = "cmd.exe /d /c powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -EncodedCommand $encoded > $launchLog 2>&1"
    $child = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
        CommandLine=$line
        CurrentDirectory=$PSScriptRoot
    }
    if ($child.ReturnValue -ne 0) { throw "Detached launcher failed with WMI code $($child.ReturnValue). Run in the foreground instead." }
    "Launcher PID $($child.ProcessId), log $launchLog. Results under $runs."
    exit 0
}

$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8:backslashreplace'
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONNOUSERSITE = '1'
Remove-Item Env:PYTHONPATH,Env:PYTHONHOME -ErrorAction SilentlyContinue

# Returns only the exit code. Messages use Write-Host, which stays plain text in the detached launch log.
function Invoke-Experiment($experiment, $runTag) {
    $out = Join-Path $runs $runTag
    $result = Join-Path $out 'result.json'
    try {
        New-Item -ItemType Directory -Path $runs -Force | Out-Null
        New-Item -ItemType Directory -Path $out | Out-Null
    } catch {
        Write-Host "WARNING: $runTag - $($_.Exception.Message)"
        return 2
    }

    $lock = $null
    $proc = $null
    $status = 'blocked'
    try {
        # The completed soak can publish its result just before releasing this handle.
        $limit = [Math]::Max(30, 60 * $WaitMinutes)
        $wait = [Diagnostics.Stopwatch]::StartNew()
        $announced = $false
        while ($null -eq $lock) {
            try {
                $lock = [IO.File]::Open("$root\device.lock", 'OpenOrCreate', 'ReadWrite', 'None')
            } catch {
                $reason = $_.Exception.GetBaseException().HResult -band 0xffff
                if ($reason -notin @(32,33) -or $wait.Elapsed.TotalSeconds -ge $limit) { throw }
                if (-not $announced) {
                    Write-Host "$(Get-Date -Format o) $experiment waits up to $limit s for the device lock"
                    $announced = $true
                }
                Start-Sleep -Seconds 5
            }
        }
        $pythonw = Join-Path (Split-Path -Parent $py) 'pythonw.exe'
        $active = Get-Process -Name python,pythonw,hailortcli -ErrorAction SilentlyContinue |
            Where-Object { $_.Path -in @($py,$pythonw) -or $_.ProcessName -eq 'hailortcli' }
        if ($active) { throw 'The TraceBrief Python or HailoRT CLI is still running.' }
        $start = @{
            FilePath=$py
            ArgumentList=('-B -u "{0}" {1} "{2}"' -f "$PSScriptRoot\run2.py", $experiment, $out)
            WorkingDirectory=$out
            PassThru=$true
            RedirectStandardOutput="$out\controller.log"
            RedirectStandardError="$out\controller.err"
        }
        $proc = Start-Process @start
        # Windows PowerShell 5.1 leaves ExitCode empty unless a handle is taken while the process runs.
        $null = $proc.Handle
        $status = 'incomplete'
        $proc.WaitForExit()
        $code = $proc.ExitCode
        $row = Get-Content -LiteralPath $result -Raw -Encoding UTF8 | ConvertFrom-Json
        $expected = @{passed=0; target_missed=1; incomplete=2; blocked=2}
        if ($row.mode -ne $experiment -or $row.status -notin $expected.Keys -or $code -ne $expected[$row.status]) {
            throw "Controller exited [$code] with result status [$($row.status)]. See controller.err."
        }
        return [int]$code
    } catch {
        $message = $_.Exception.Message
        try {
            # Keep whatever the controller wrote; the launcher's summary takes the result.json name.
            $kept = $null
            if (Test-Path -LiteralPath $result) {
                $kept = 'result.controller.json'
                Copy-Item -LiteralPath $result -Destination (Join-Path $out $kept) -Force
            }
            @{
                mode=$experiment
                status=$status
                error=$message
                controller_result=$kept
                setup=$env:TB_RUN_SETUP
                finished_utc=[DateTime]::UtcNow.ToString('o')
            } | ConvertTo-Json | Set-Content -LiteralPath $result -Encoding UTF8
        } catch {
            Write-Host "WARNING: $runTag result - $($_.Exception.Message)"
        }
        Write-Host "WARNING: $experiment $runTag - $message"
        return 2
    } finally {
        if ($null -ne $proc) { $proc.Dispose() }
        if ($null -ne $lock) { $lock.Dispose() }
    }
}

$code = 0
foreach ($experiment in $experiments) {
    if ($experiments.Count -gt 1) { $runTag = "$Tag-$experiment" } else { $runTag = $Tag }
    Write-Host "$(Get-Date -Format o) starting $experiment as $runTag"
    $exitCode = @(Invoke-Experiment $experiment $runTag)[-1]
    Write-Host "$(Get-Date -Format o) finished $experiment as $runTag with exit $exitCode"
    $code = [Math]::Max($code, [int]$exitCode)
}
exit $code
