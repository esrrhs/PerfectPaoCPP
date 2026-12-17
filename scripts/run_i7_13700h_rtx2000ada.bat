@echo off
rem ==============================================================================
rem PerfectPao CPP - Dedicated Launch Script
rem Hardware: Intel Core i7-13700H (14C/20T) + NVIDIA RTX 2000 Ada Laptop (8GB)
rem Benchmarked on this machine (cold policy, epochs 2, CUDA):
rem   --backend cuda --threads 14 --games 1024 --mb 4096 --epochs 2
rem   OMP/MKL threads 1
rem Measured on a cold policy: ~370 games/s, ~13500 samples/s.
rem Eval cadence matches PerfectDouCPP (fixed update interval):
rem   PlanAgent every 200 updates, PIMC every 500 updates.
rem   Curve: ckpt_long\eval_curves.png (redrawn every 20s)
rem Logs: ckpt_long\train.log , ckpt_long\plotter.log
rem Resume: if ckpt_long\meta.txt exists, the launch continues from that update
rem (weights, Adam moments, league pool). Explicit path: resume_i7_13700h_rtx2000ada.bat
rem The run is a hidden scheduled task, so closing Cursor does not stop it.
rem Stop with scripts\stop_all.bat
rem ==============================================================================
powershell -NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File "%~dp0launch_task.ps1" %*
