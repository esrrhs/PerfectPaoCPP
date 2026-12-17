Option Explicit
Dim sh, env, extra, i, trainCmd, plotCmd
Set sh = CreateObject("Wscript.Shell")
sh.CurrentDirectory = "D:\project\PerfectPaoCPP"
Set env = sh.Environment("PROCESS")
env("OMP_NUM_THREADS") = "1"
env("MKL_NUM_THREADS") = "1"
env("PATH") = "D:\deps\libtorch\lib;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin;" & env("PATH")

extra = ""
For i = 0 To WScript.Arguments.Count - 1
  extra = extra & " " & WScript.Arguments.Item(i)
Next

' Same rule as PerfectDouCPP scripts/run_all_linux.sh: an existing meta.txt
' means continue that run instead of overwriting ckpt_long.
Dim fso
Set fso = CreateObject("Scripting.FileSystemObject")
If InStr(1, extra, "--resume", vbTextCompare) = 0 Then
  If fso.FileExists("ckpt_long\meta.txt") Then
    extra = extra & " --resume ckpt_long"
  End If
End If

' Style 0: no console window. Train is waited on so the scheduled task stays alive
' for the whole run and is not a child of Cursor.
trainCmd = "cmd.exe /c ""build-msvc\Release\perfectpao_train.exe --backend cuda --threads 14 --games 1024 --mb 4096 --epochs 2 --out ckpt_long --eval-every 200 --pimc-every 500" & extra & " >> ckpt_long\train.log 2>&1"""
plotCmd = "cmd.exe /c ""C:\Python314\python.exe tools\plot_eval.py --csv ckpt_long\eval_vs_rule.csv ckpt_long\eval_vs_pimc.csv --labels PlanAgent PIMC --out ckpt_long\eval_curves.png --watch 20 >> ckpt_long\plotter.log 2>&1"""

sh.Run plotCmd, 0, False
sh.Run trainCmd, 0, True
