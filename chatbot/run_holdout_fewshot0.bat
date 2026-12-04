@echo off
cd /d C:\simhwa\rag\chatbot
set FEWSHOT=0
..\contest\.venv-gpu\Scripts\python.exe eval\run_eval.py --file scenarios_holdout.json --note "FEWSHOT=0 holdout run1"
..\contest\.venv-gpu\Scripts\python.exe eval\run_eval.py --file scenarios_holdout.json --note "FEWSHOT=0 holdout run2"
echo.
echo DONE. Check eval\results\history.csv
pause
