@echo off
rem ==============================================================================
rem PerfectPao CPP - GPU launch script (NVIDIA / CUDA), mirrors PerfectDouCPP
rem scripts/run_i7_*.bat layout: eval plotter + training in separate windows.
rem EDIT the three paths below for your machine before first use.
rem ==============================================================================

setlocal
set "SCRIPT_DIR=%~dp0"
cd /d "%SCRIPT_DIR%.."

rem --- EDIT ME: LibTorch CUDA lib dir, CUDA bin dir, python executable ---------
set "TORCH_LIB=C:\path\to\libtorch-win-shared-with-deps-cuda\lib"
set "CUDA_BIN=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.x\bin"
set "PYTHON=python"
set "PATH=%TORCH_LIB%;%CUDA_BIN%;%PATH%"

echo [PerfectPao] GPU training pipeline (CUDA learn + CPU rollout threads)

start "PerfectPao - Curve Plotter" cmd /k "title Pao Plotter && %PYTHON% tools\plot_eval.py --csv ckpt_long\eval_vs_rule.csv ckpt_long\eval_vs_pimc.csv --labels "vs PlanAgent" "vs PIMC" --out ckpt_long\eval_curves.png --watch 30"

rem threads: leave 2 cores for OS/plotter; games 768 + mb 2048 match the
rem sibling project's benchmarked GPU recipe; lr/ent/oracle are fixed constants
start "PerfectPao - Training" cmd /k "title Pao Training && .\build\perfectpao_train.exe --backend cuda --threads 16 --games 768 --mb 2048 --out ckpt_long --eval-every 200 --eval-decks 300 --eval-max-snapshots 10 --pimc-every 500 --pimc-decks 30 --pimc-worlds 8 --pimc-iters 100 --pimc-threads 4 --pimc-max-snapshots 10 --snapshot-every 100 %*"

endlocal