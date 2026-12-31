# Starts PerfectPao training outside the Cursor process tree, with no console window.
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$TrainArgs
)

$ErrorActionPreference = "Stop"
$taskName = "PerfectPaoCPP-train"
$vbs = "D:\project\PerfectPaoCPP\scripts\launch_hidden.vbs"

$running = Get-CimInstance Win32_Process -Filter "Name = 'perfectpao_train.exe'" -ErrorAction SilentlyContinue
if ($running) {
    Write-Output "Training is already running (pid $($running.ProcessId))."
    Write-Output "Leave it. scripts\stop_all.bat stops it; the next launch resumes from ckpt_long\meta.txt."
    exit 0
}

Get-CimInstance Win32_Process | Where-Object {
    $_.CommandLine -and (
        $_.CommandLine -like '*perfectpao_train.exe*' -or
        ($_.CommandLine -like '*plot_eval.py*' -and $_.CommandLine -like '*eval_vs_rule.csv*') -or
        $_.CommandLine -like '*PerfectPao Training*' -or
        $_.CommandLine -like '*PerfectPao Plotter*' -or
        $_.CommandLine -like '*launch_hidden.vbs*'
    )
} | ForEach-Object {
    Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
}

$existing = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
if ($existing) {
    Stop-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
    Unregister-ScheduledTask -TaskName $taskName -Confirm:$false
}

$wscriptArgs = "//nologo `"$vbs`""
if ($TrainArgs -and $TrainArgs.Count -gt 0) {
    $wscriptArgs += " " + ($TrainArgs -join " ")
}

$action = New-ScheduledTaskAction -Execute "wscript.exe" -Argument $wscriptArgs -WorkingDirectory "D:\project\PerfectPaoCPP"
$settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -StartWhenAvailable `
    -Hidden `
    -Priority 1 `
    -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit (New-TimeSpan -Seconds 0)
$principal = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName $taskName -Action $action -Settings $settings -Principal $principal -Force | Out-Null
Start-ScheduledTask -TaskName $taskName
Write-Output "started task $taskName"
if ($TrainArgs) { Write-Output ("args: " + ($TrainArgs -join " ")) }
