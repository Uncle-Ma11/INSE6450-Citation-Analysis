@echo off
REM ============================================================
REM  ACT2 Multi-Task Learning Experiments
REM  Run from project root:  scripts\run_act2_experiments.bat
REM ============================================================

echo ============================================================
echo  EXP 1: Improved baseline (patience=4, label_smoothing=0.05)
echo ============================================================
python scripts/train_act2_model.py ^
    --checkpoint act2_exp1_baseline.pt ^
    --patience 4 ^
    --label_smoothing 0.05 ^
    --aux_lambda 0.1
if %errorlevel% neq 0 goto :error

echo.
echo ============================================================
echo  EXP 2: + co_mentions metadata feature
echo ============================================================
python scripts/train_act2_model.py ^
    --checkpoint act2_exp2_comentions.pt ^
    --patience 4 ^
    --label_smoothing 0.05 ^
    --aux_lambda 0.1 ^
    --use_co_mentions
if %errorlevel% neq 0 goto :error

echo.
echo ============================================================
echo  EXP 3: + citing abstract (richest input config)
echo ============================================================
python scripts/train_act2_model.py ^
    --checkpoint act2_exp3_citing_abst.pt ^
    --patience 4 ^
    --label_smoothing 0.05 ^
    --aux_lambda 0.1 ^
    --use_co_mentions ^
    --use_citing_abstract
if %errorlevel% neq 0 goto :error

echo.
echo ============================================================
echo  EXP 4: Stronger function regularization (aux_lambda=0.3)
echo ============================================================
python scripts/train_act2_model.py ^
    --checkpoint act2_exp4_lambda03.pt ^
    --patience 4 ^
    --label_smoothing 0.05 ^
    --aux_lambda 0.3 ^
    --use_co_mentions
if %errorlevel% neq 0 goto :error

echo.
echo ============================================================
echo  ALL EXPERIMENTS COMPLETE
echo  Results saved in results/act2_exp*_metrics.json
echo ============================================================
goto :eof

:error
echo ERROR: Experiment failed with exit code %errorlevel%
exit /b %errorlevel%
