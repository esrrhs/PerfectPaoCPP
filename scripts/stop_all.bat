@echo off
echo Stopping PerfectPao training and curve plotter...

schtasks /End /TN "PerfectPaoCPP-train" >nul 2>&1
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -and ($_.CommandLine -like '*perfectpao_train.exe*' -or ($_.CommandLine -like '*plot_eval.py*' -and $_.CommandLine -like '*eval_vs_rule.csv*') -or $_.CommandLine -like '*PerfectPao Training*' -or $_.CommandLine -like '*PerfectPao Plotter*' -or $_.CommandLine -like '*launch_hidden.vbs*') } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }" >nul 2>&1

echo stopped.
