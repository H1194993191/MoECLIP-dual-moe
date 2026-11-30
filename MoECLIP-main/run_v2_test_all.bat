@echo off
setlocal enabledelayedexpansion

rem v2 full-dataset test script (ASCII only, GBK-safe)
cd /d "F:\HQB\Pycharm Project\Zero-shot anomaly detection\MoECLIP-dual-moe\MoECLIP-main"
call conda activate moeclip
set "CUDA_VISIBLE_DEVICES=1"

set "CKPT=ckpt\dual_moe_v2"
set "OUT=results\v2\logs"
if not exist "%OUT%" mkdir "%OUT%"

for %%D in (MVTec BTAD RSDD DTD-Synthetic Brain Liver Retina headct Endo Colon_clinicDB Colon_colonDB Colon_Kvasir Colon_cvc300) do (
    echo ============================================================
    echo [v2] Testing dataset: %%D
    echo ============================================================
    if exist "%CKPT%\test.log" del /q "%CKPT%\test.log"
    python test.py --dataset %%D --save_path "%CKPT%" --use_visual_router --no_state_pools
    if exist "%CKPT%\test.log" (
        copy /y "%CKPT%\test.log" "%OUT%\%%D.log" >nul
        echo [v2] saved log: %OUT%\%%D.log
    ) else (
        echo [v2][WARN] %%D : test.log missing, test may have failed
    )
)

echo ============================================================
echo [v2] All datasets finished. Logs in results\v2\logs\
echo ============================================================
endlocal
