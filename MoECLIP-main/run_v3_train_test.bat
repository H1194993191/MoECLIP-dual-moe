@echo off
setlocal enabledelayedexpansion

rem v3 train + industrial test script (ASCII only, GBK-safe)
rem v3 default: visual router OFF, state-aware dual text pools ON
cd /d "F:\HQB\Pycharm Project\Zero-shot anomaly detection\MoECLIP-dual-moe\MoECLIP-main"
call conda activate moeclip
set "CUDA_VISIBLE_DEVICES=1"

set "CKPT=ckpt\dual_moe_v3"
set "OUT=results\v3\logs"
if not exist "%OUT%" mkdir "%OUT%"

rem ---------- train on VisA ----------
echo ============================================================
echo [v3] TRAIN on VisA -^> %CKPT%
echo ============================================================
python train.py --dataset VisA --save_path "%CKPT%"
if errorlevel 1 (
    echo [v3][ERROR] training failed, skip testing.
    goto :end
)

rem ---------- test on 4 industrial datasets (all except VisA) ----------
for %%D in (MVTec BTAD RSDD DTD-Synthetic) do (
    echo ============================================================
    echo [v3] TEST dataset: %%D
    echo ============================================================
    if exist "%CKPT%\test.log" del /q "%CKPT%\test.log"
    python test.py --dataset %%D --save_path "%CKPT%"
    if exist "%CKPT%\test.log" (
        copy /y "%CKPT%\test.log" "%OUT%\%%D.log" >nul
        echo [v3] saved log: %OUT%\%%D.log
    ) else (
        echo [v3][WARN] %%D : test.log missing, test may have failed
    )
)

:end
echo ============================================================
echo [v3] All done. Logs in %OUT%
echo ============================================================
endlocal
