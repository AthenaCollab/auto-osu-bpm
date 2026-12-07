@echo off
rem Baseline benchmark: times every benchmark map found in your osu! Songs folder (short + long), then scores
rem it against the mappers' red lines. Shows live progress; the score table is also saved to score.txt.
rem   tests\baseline.bat [name]    results go to Documents\AutoTimer Bench\<name> (default: baseline)
setlocal
set "SONGS=%LOCALAPPDATA%\osu!\Songs"
set "OUT=%USERPROFILE%\Documents\AutoTimer Bench\%~1"
if "%~1"=="" set "OUT=%USERPROFILE%\Documents\AutoTimer Bench\baseline"
set "PY=%~dp0..\.venv\Scripts\python.exe"
chcp 65001 >nul
echo Timing benchmark maps into "%OUT%" (first run separates drums: a few minutes per song)
echo.
"%PY%" "%~dp0bench.py" run "%SONGS%" "%OUT%" all
echo.
echo Scoring...
"%PY%" "%~dp0bench.py" score "%SONGS%" "%OUT%" > "%OUT%\score_short.txt"
"%PY%" "%~dp0bench.py" score "%SONGS%" "%OUT%" long > "%OUT%\score_long.txt"
echo ===== short maps =====
type "%OUT%\score_short.txt"
echo.
echo ===== long maps =====
type "%OUT%\score_long.txt"
echo.
echo Saved: "%OUT%\score_short.txt" and score_long.txt
