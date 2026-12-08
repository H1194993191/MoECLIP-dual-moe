@echo off
setlocal

rem V1 ablation: text MoE ON, vision MoE OFF.
rem Keep the trainable vision seg/det projections for a fair V1 comparison.
rem Text: shared pool, 4 experts, Top-2, layers 8 and 11; 20 epochs.
pushd "%~dp0"
call conda activate moeclip
set "CUDA_VISIBLE_DEVICES=1"

set "CKPT_VISA=ckpt\v1_text_only\VisA"
set "CKPT_MVTEC=ckpt\v1_text_only\MVTec"
set "OUT=results\v1_text_only\logs"
if not exist "%OUT%" mkdir "%OUT%"

echo ============================================================
echo [v1-text-only] TRAIN on VisA -^> %CKPT_VISA%
echo ============================================================
python train.py --dataset VisA --save_path "%CKPT_VISA%" --moe_layers "" --text_moe_layers "8,11" --text_moe_num_experts 4 --text_moe_top_k 2 --no_state_pools --epoch 20 --lr 0.00005 --seed 111
if errorlevel 1 (
    echo [v1-text-only][ERROR] VisA training failed, skip testing.
    goto :end
)

for %%D in (MVTec BTAD RSDD DTD-Synthetic Brain Liver Retina Colon_clinicDB Colon_colonDB Colon_cvc300 Colon_Kvasir Endo headct) do (
    echo ============================================================
    echo [v1-text-only] TEST VisA weights on %%D
    echo ============================================================
    if exist "%CKPT_VISA%\test.log" del /q "%CKPT_VISA%\test.log"
    python test.py --dataset %%D --save_path "%CKPT_VISA%" --moe_layers "" --text_moe_layers "8,11" --text_moe_num_experts 4 --text_moe_top_k 2 --no_state_pools --seed 111
    if errorlevel 1 (
        echo [v1-text-only][ERROR] test failed: %%D
        goto :end
    )
    if exist "%CKPT_VISA%\test.log" (
        copy /y "%CKPT_VISA%\test.log" "%OUT%\%%D.log" >nul
    ) else (
        echo [v1-text-only][ERROR] test.log missing: %%D
        goto :end
    )
)

echo ============================================================
echo [v1-text-only] TRAIN on MVTec -^> %CKPT_MVTEC%
echo ============================================================
python train.py --dataset MVTec --save_path "%CKPT_MVTEC%" --moe_layers "" --text_moe_layers "8,11" --text_moe_num_experts 4 --text_moe_top_k 2 --no_state_pools --epoch 20 --lr 0.00005 --seed 111
if errorlevel 1 (
    echo [v1-text-only][ERROR] MVTec training failed, skip VisA testing.
    goto :end
)

echo ============================================================
echo [v1-text-only] TEST MVTec weights on VisA
echo ============================================================
if exist "%CKPT_MVTEC%\test.log" del /q "%CKPT_MVTEC%\test.log"
python test.py --dataset VisA --save_path "%CKPT_MVTEC%" --moe_layers "" --text_moe_layers "8,11" --text_moe_num_experts 4 --text_moe_top_k 2 --no_state_pools --seed 111
if errorlevel 1 (
    echo [v1-text-only][ERROR] VisA test failed.
    goto :end
)
if exist "%CKPT_MVTEC%\test.log" (
    copy /y "%CKPT_MVTEC%\test.log" "%OUT%\VisA.log" >nul
) else (
    echo [v1-text-only][ERROR] test.log missing: VisA
    goto :end
)

:end
echo ============================================================
echo [v1-text-only] Finished. Logs: %OUT%
echo ============================================================
popd
endlocal
