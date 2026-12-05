@echo off
setlocal enabledelayedexpansion

rem v6-A: stable class-level text directions guide visual MoE routing.
rem Optional argument "detach" runs v6-B with a detached text condition.
cd /d "%~dp0"
call conda activate moeclip
set "CUDA_VISIBLE_DEVICES=0"

set "VARIANT=v6"
set "EXTRA_ARGS="
if /I "%~1"=="detach" (
    set "VARIANT=v6_detach"
    set "EXTRA_ARGS=--detach_text_router_context"
) else if not "%~1"=="" (
    echo [v6][ERROR] Unknown variant: %~1. Use no argument for v6-A or "detach" for v6-B.
    exit /b 1
)

set "CKPT=ckpt\dual_moe_!VARIANT!"
set "OUT=results\!VARIANT!\logs"
set "EXIT_CODE=0"
if not exist "!OUT!" mkdir "!OUT!"

echo ============================================================
echo [!VARIANT!] TRAIN on VisA -^> !CKPT!
echo ============================================================
python train.py --dataset VisA --save_path "!CKPT!" --no_state_pools --use_text_guided_visual_router !EXTRA_ARGS! --epoch 20
if errorlevel 1 (
    echo [!VARIANT!][ERROR] training failed, skip testing.
    set "EXIT_CODE=1"
    goto :end
)

for %%D in (MVTec BTAD Brain Liver Retina) do (
    echo ============================================================
    echo [!VARIANT!] TEST dataset: %%D
    echo ============================================================
    if exist "!CKPT!\test.log" del /q "!CKPT!\test.log"
    python test.py --dataset %%D --save_path "!CKPT!" --no_state_pools --use_text_guided_visual_router
    if errorlevel 1 (
        echo [!VARIANT!][ERROR] test failed: %%D
        set "EXIT_CODE=1"
        goto :end
    )
    if exist "!CKPT!\test.log" (
        copy /y "!CKPT!\test.log" "!OUT!\%%D.log" >nul
        echo [!VARIANT!] saved log: !OUT!\%%D.log
    ) else (
        echo [!VARIANT!][ERROR] test.log missing: %%D
        set "EXIT_CODE=1"
        goto :end
    )
)

:end
echo ============================================================
echo [!VARIANT!] Finished. Checkpoints: !CKPT!; logs: !OUT!
echo ============================================================
endlocal & exit /b !EXIT_CODE!
