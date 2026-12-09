@echo off
rem Stop training + plotter windows on Windows
taskkill /FI "WINDOWTITLE eq Pao Training*" /T /F >nul 2>&1
taskkill /FI "WINDOWTITLE eq Pao Plotter*" /T /F >nul 2>&1
echo stopped