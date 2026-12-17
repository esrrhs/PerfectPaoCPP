@echo off
rem ==============================================================================
rem PerfectPao CPP - One-Click Resumption Script
rem Continues from the latest checkpoint in ckpt_long/ (meta.txt update,
rem actor/critic/Adam, league pool). Same weights are not trained twice:
rem the trainer starts at update+1.
rem If ckpt_long\meta.txt is missing, this is a fresh run.
rem If training is already running, the launch script leaves that process.
rem ==============================================================================
echo [PerfectPao] Resuming training from ckpt_long...
call "%~dp0run_i7_13700h_rtx2000ada.bat" --resume ckpt_long %*
