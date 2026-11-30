@echo off
setlocal enabledelayedexpansion

rem v4: warm start from v1, copy shared text pool to both state pools,
rem freeze vision/text projection/normal pool, train abnormal pool only.
cd /d "F:\HQB\Pycharm Project\Zero-shot anomaly detection\MoECLIP-dual-moe\MoECLIP-main"
call conda activate moeclip
set "CUDA_VISIBLE_DEVICES=1"

set "V1=ckpt\dual_moe\moe_last.pth"
set "CKPT=ckpt\dual_moe_v4"
set "OUT=results\v4\logs"
if not exist "%OUT%" mkdir "%OUT%"

if not exist "%V1%" (
    echo [v4][ERROR] v1 checkpoint not found: %V1%
    goto :end
)

echo ============================================================
echo [v4] TRAIN on VisA -^> %CKPT%
echo ============================================================
python train.py --dataset VisA --save_path "%CKPT%" --init_from_v1 "%V1%" --train_abnormal_only --text_anchor_loss_lambda 0.05 --grad_clip_norm 1.0 --lr 0.00001 --epoch 5
if errorlevel 1 (
    echo [v4][ERROR] training failed, skip testing.
    goto :end
)

for %%D in (MVTec BTAD Brain Liver Retina Colon_cvc300) do (
    echo ============================================================
    echo [v4] TEST dataset: %%D
    echo ============================================================
    if exist "%CKPT%\test.log" del /q "%CKPT%\test.log"
    python test.py --dataset %%D --save_path "%CKPT%"
    if errorlevel 1 (
        echo [v4][ERROR] test failed: %%D
        goto :end
    )
    if exist "%CKPT%\test.log" (
        copy /y "%CKPT%\test.log" "%OUT%\%%D.log" >nul
        echo [v4] saved log: %OUT%\%%D.log
    ) else (
        echo [v4][ERROR] test.log missing: %%D
        goto :end
    )
)

:end
echo ============================================================
echo [v4] Finished. Checkpoints: %CKPT%; logs: %OUT%
echo ============================================================
endlocal
