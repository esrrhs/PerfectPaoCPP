@echo off
rem One-click resumption: keeps every argument, appends --resume ckpt_long
call "%~dp0run_cuda.bat" --resume ckpt_long %*