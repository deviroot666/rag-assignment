#!/bin/bash
# 한 변수씩 비교 실험: 기준선 / Few-shot 제거 / 전체 이력. dev(24턴) + holdout(12턴), Haiku만.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
PY=../contest/.venv-gpu/Scripts/python.exe
run() {  # $1=라벨 $2=메모 ; 환경변수는 호출 전에 설정
  $PY eval/run_eval.py --prompt-ver "$1" --note "$2"
  $PY eval/run_eval.py --file scenarios_holdout.json --prompt-ver "$1" --note "$2"
}
run "v5-base2" "실험 기준선(재측정): Few-shot 포함, 상태+최근3턴"
FEWSHOT=0 run "v5-nofewshot" "실험 A: Few-shot 예시 전부 제거(나머지 동일)"
CONTEXT=full run "v5-fullctx" "실험 B: 상태 요약 없이 전체 이력(답변 원문 포함) 전달"
echo "ALL_DONE"
