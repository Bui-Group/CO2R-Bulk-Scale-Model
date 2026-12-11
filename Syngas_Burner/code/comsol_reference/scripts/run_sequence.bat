@echo off
rem The COMSOL side of the solve-time comparison (2026-11-20): the variants one after another, each alone, on 16 cores. Started
rem by the scheduled task syngas_comsol (survives a dropped connection). The iterations are timestamped from WSL (stamp.sh, a systemd unit):
rem a PowerShell watcher started here with start /b shared the console, and the first attempt ended 3 s in on a Ctrl-C.
setlocal enabledelayedexpansion
set "CB=<COMSOL installation>\bin\win64"
set "BASE=C:\Users\[user]\syngas_ref"
cd /d "%BASE%\scripts"
for %%v in (original_rerun refine2_rerun original_tight refine2_tight) do (
  if not exist "%BASE%\exports\%%v" mkdir "%BASE%\exports\%%v"
  if not exist RjbRun_%%v.class "%CB%\comsolcompile.exe" RjbRun_%%v.java
  echo %%v start !date! !time!>> "%BASE%\logs\sequence_status.txt"
  "%CB%\comsolbatch.exe" -np 16 -inputfile RjbRun_%%v.class -batchlog "%BASE%\logs\%%v.log" > "%BASE%\logs\%%v_script.log" 2>&1 < nul
  echo %%v end !date! !time! exit !ERRORLEVEL!>> "%BASE%\logs\sequence_status.txt"
  ping -n 11 localhost > nul
)
echo all done !date! !time!>> "%BASE%\logs\sequence_status.txt"
