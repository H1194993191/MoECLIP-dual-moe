@echo off
setlocal enabledelayedexpansion

rem v3 medical-dataset test script (ASCII only, GBK-safe)
rem Uses VisA-trained v3 weights (ckpt/dual_moe_v3), default switches:
rem   use_visual_router=False (v2 off), use_state_pools=True (v3 on)
rem Logs go to results/v3/logs/<dataset>.log, existing logs are kept.

cd /d "F:\HQB\Pycharm Project\Zero-shot anomaly detection\MoECLIP-dual-moe\MoECLIP-main"
call conda activate moeclip
set "CUDA_VISIBLE_DEVICES=1"

set "CKPT=ckpt\dual_moe_v3"
set "OUT=results\v3\logs"
if not exist "%OUT%" mkdir "%OUT%"

for %%D in (Brain Liver Retina headct Endo Colon_clinicDB Colon_colonDB Colon_Kvasir Colon_cvc300) do (
    echo ============================================================
    echo [v3-med] Testing dataset: %%D
    echo ============================================================
    if exist "%CKPT%\test.log" del /q "%CKPT%\test.log"
    python test.py --dataset %%D --save_path "%CKPT%"
    if exist "%CKPT%\test.log" (
        copy /y "%CKPT%\test.log" "%OUT%\%%D.log" >nul
        echo [v3-med] saved log: %OUT%\%%D.log
    ) else (
        echo [v3-med][WARN] %%D : test.log missing, test may have failed
    )
)

echo ============================================================
echo [v3-med] All medical datasets finished. Logs in results\v3\logs\
echo ============================================================
endlocal
