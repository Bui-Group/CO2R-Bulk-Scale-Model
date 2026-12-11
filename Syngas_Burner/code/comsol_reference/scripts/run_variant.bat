@echo off
rem Usage: run_variant.bat <original|cold|refine2> [cores]. Runs on [workstation] in C:\Users\[user]\syngas_ref.
setlocal
set "CB=<COMSOL installation>\bin\win64"
set "BASE=C:\Users\[user]\syngas_ref"
set "NP=%2"
if "%NP%"=="" set "NP=16"
set "EXP=%BASE%\exports\%1"
if not exist "%EXP%" mkdir "%EXP%"
if not exist "%BASE%\logs" mkdir "%BASE%\logs"
cd /d "%BASE%\scripts"
if not exist RjbRun_%1.class "%CB%\comsolcompile.exe" RjbRun_%1.java
"%CB%\comsolbatch.exe" -np %NP% -inputfile RjbRun_%1.class -batchlog "%BASE%\logs\%1.log"
echo exit %ERRORLEVEL%
