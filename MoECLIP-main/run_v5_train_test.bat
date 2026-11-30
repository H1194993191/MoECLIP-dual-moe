@echo off
setlocal enabledelayedexpansion

rem v5: V1 shared text MoE + two bounded learnable layer residual gates.
rem No visual router, no state-separated pools, no warm start, no extra loss.
cd /d "F:\HQB\Pycharm Project\Zero-shot anomaly detection\MoECLIP-dual-moe\MoECLIP-main"
call conda activate moeclip
set "CUDA_VISIBLE_DEVICES=0"

set "CKPT=ckpt\dual_moe_v5"
set "OUT=results\v5\logs"
if not exist "%OUT%" mkdir "%OUT%"

echo ============================================================
echo [v5] TRAIN on VisA -^> %CKPT%
echo ============================================================
python train.py --dataset VisA --save_path "%CKPT%" --no_state_pools --use_text_layer_gates --epoch 20
if errorlevel 1 (
    echo [v5][ERROR] training failed, skip testing.
    goto :end
)

for %%D in (MVTec BTAD Brain Liver Retina Colon_cvc300) do (
    echo ============================================================
    echo [v5] TEST dataset: %%D
    echo ============================================================
    if exist "%CKPT%\test.log" del /q "%CKPT%\test.log"
    python test.py --dataset %%D --save_path "%CKPT%" --no_state_pools --use_text_layer_gates
    if errorlevel 1 (
        echo [v5][ERROR] test failed: %%D
        goto :end
    )
    if exist "%CKPT%\test.log" (
        copy /y "%CKPT%\test.log" "%OUT%\%%D.log" >nul
        echo [v5] saved log: %OUT%\%%D.log
    ) else (
        echo [v5][ERROR] test.log missing: %%D
        goto :end
    )
)

:end
echo ============================================================
echo [v5] Finished. Checkpoints: %CKPT%; logs: %OUT%
echo ============================================================
endlocal
