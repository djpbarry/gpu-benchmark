<#
Run a crop ladder on this Windows machine, one task at a time (the Windows counterpart of
`run_ladder.sh LADDER_DIR OUTDIR --loop`).

    powershell -ExecutionPolicy Bypass -File run_ladder.ps1 LADDER_DIR OUTDIR [-Tasks "1,2,5"] [-Extra "--save-masks"]

- Builds OUTDIR\tasks.tsv with `ladder_tasks.py list` if it doesn't exist yet.
- Skips tasks that already have a result, so an interrupted run can be restarted with the same command.
- Keeps the PC awake while it runs (no permanent power-setting change).
- Logs GPU temperature, power, clocks and throttle reasons every 30 s to OUTDIR\gpu_monitor.csv,
  to check afterwards that the GPU wasn't thermally throttled.
- Each task's output goes to OUTDIR\logs\NNN.log; the console shows one line per task.
- Ends with `ladder_tasks.py status`. Then collect and fit as usual.
#>
param(
    [Parameter(Mandatory)][string]$LadderDir,
    [Parameter(Mandatory)][string]$OutDir,
    [string]$Tasks,  # e.g. "1,2,5" (a string: with -File, PowerShell would read 1,2 as the number 12)
    [string]$Extra = ""
)
Set-Location $PSScriptRoot
$py = @("run", "--no-install", "-e", "gpu-benchmark", "python")

$tsv = Join-Path $OutDir "tasks.tsv"
if (-not (Test-Path $tsv)) {
    $listArgs = @("ladder_tasks.py", "list", $LadderDir, $OutDir)
    # --extra=VALUE (with '='): VALUE starts with '--', which argparse would otherwise read as an option.
    if ($Extra) { $listArgs += "--extra=$Extra" }
    pixi @py @listArgs
    if ($LASTEXITCODE -ne 0) { throw "ladder_tasks.py list failed" }
}
$all = Import-Csv $tsv -Delimiter "`t"
$logDir = Join-Path (Resolve-Path $OutDir) "logs"
New-Item -ItemType Directory -Force $logDir | Out-Null
if ($Tasks) {
    $ids = $Tasks -split "[,\s]+" | Where-Object { $_ } | ForEach-Object { [int]$_ }
    $all = $all | Where-Object { [int]$_.task_id -in $ids }
}

# Keep the system awake while this process runs (ES_CONTINUOUS | ES_SYSTEM_REQUIRED).
Add-Type -Namespace Win32 -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[void][Win32.Power]::SetThreadExecutionState([uint32]"0x80000001")

# nvidia-smi's own -l/-f logging buffers and loses its samples when stopped, so append one line at a time.
$query = "--query-gpu=timestamp,temperature.gpu,fan.speed,power.draw,power.limit,clocks.sm,clocks_throttle_reasons.active,utilization.gpu,memory.used"
$monFile = Join-Path (Resolve-Path $OutDir) "gpu_monitor.csv"
if (-not (Test-Path $monFile)) { nvidia-smi $query --format=csv | Select-Object -First 1 | Out-File $monFile -Encoding utf8 }
$monitor = Start-Job -ArgumentList $query, $monFile -ScriptBlock {
    param($q, $f)
    while ($true) {
        nvidia-smi $q --format=csv,noheader | Out-File $f -Append -Encoding utf8
        Start-Sleep 30
    }
}
try {
    foreach ($t in $all) {
        # A result is a benchmark CSV with at least one row; a killed run can leave a header-only file.
        $done = Get-ChildItem -Path $t.case_dir -Filter "benchmark_*.csv" -ErrorAction SilentlyContinue |
            Where-Object { (Get-Content $_.FullName | Measure-Object -Line).Lines -gt 1 }
        if ($done) {
            "task $($t.task_id): already has a result, skipping"
            continue
        }
        $t0 = Get-Date
        $log = Join-Path $logDir ("{0:d3}.log" -f [int]$t.task_id)
        "task $($t.task_id): $($t.crop) $($t.config) $($t.model) $($t.mode) (log: $log)"
        # cmd does the redirection: PowerShell 5.1 would wrap the child's stderr lines as errors.
        cmd /c "pixi run --no-install -e gpu-benchmark python ladder_tasks.py run `"$tsv`" $($t.task_id) > `"$log`" 2>&1"
        "task $($t.task_id) exit $LASTEXITCODE in $([math]::Round(((Get-Date) - $t0).TotalSeconds)) s at $(Get-Date -Format 'ddd HH:mm')"
    }
}
finally {
    Stop-Job $monitor; Remove-Job $monitor
    [void][Win32.Power]::SetThreadExecutionState([uint32]"0x80000000")
}
pixi @py ladder_tasks.py status $OutDir
