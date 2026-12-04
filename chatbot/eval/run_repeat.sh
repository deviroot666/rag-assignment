#!/bin/bash
# 평가셋 3개(dev·홀드아웃·홀드아웃2)를 N회 반복한다. 사용: bash eval/run_repeat.sh <프롬프트버전> "<메모>" [반복=3]
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
PY=../contest/.venv-gpu/Scripts/python.exe
N=${3:-3}
for i in $(seq 1 "$N"); do
  for f in scenarios.json scenarios_holdout.json scenarios_holdout2.json; do
    $PY eval/run_eval.py --file "$f" --prompt-ver "$1" --note "$2 (반복 $i/$N)"
  done
done
echo ALL_DONE
