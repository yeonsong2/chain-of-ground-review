#!/bin/bash
BASE=$(dirname "$0")
SCREENS="$BASE/tpanel-ui/images"
TESTS="$BASE/tpanel-ui/annotations"
RESULTS="$BASE/results"
mkdir -p "$RESULTS"

UITARS="/nas/home/lys0426/models/UI-TARS-1.5-7B"
QWEN32="/nas/home/lys0426/models/Qwen3-VL-32B-Instruct"

echo "===== [1/2] Single-step (Qwen3-VL-32B) ====="
python3 "$BASE/cli/main.py" \
  --mode dual \
  --model1 "$QWEN32" \
  --model2 "$QWEN32" \
  --batch --dataset_type tpanelui \
  --screens_dir "$SCREENS" \
  --tests_dir "$TESTS" \
  --output "$RESULTS/single_step.json"

echo ""
echo "===== [2/2] Dual-step (UI-TARS → Qwen3-VL-32B) ====="
python3 "$BASE/cli/main.py" \
  --mode dual \
  --model1 "$UITARS" \
  --model2 "$QWEN32" \
  --batch --dataset_type tpanelui \
  --screens_dir "$SCREENS" \
  --tests_dir "$TESTS" \
  --output "$RESULTS/dual_step.json"

echo ""
echo "===== 결과 비교 ====="
python3 - <<'EOF'
import json

def load(path):
    with open(path) as f:
        return json.load(f)

s = load("results/single_step.json")["metrics"]["overall"]
d = load("results/dual_step.json")["metrics"]["overall"]

print(f"{'':20s} {'Single-step':>12s} {'Dual-step':>12s} {'Δ':>8s}")
print("-" * 56)
print(f"{'Accuracy':20s} {s['action_acc']:>12.1%} {d['action_acc']:>12.1%} {d['action_acc']-s['action_acc']:>+8.1%}")
print(f"{'Correct / Total':20s} {s['num_correct_action']:>5}/{s['num_total']:<6} {d['num_correct_action']:>5}/{d['num_total']:<6}")
print(f"{'Text Acc':20s} {s['text_acc']:>12.1%} {d['text_acc']:>12.1%} {d['text_acc']-s['text_acc']:>+8.1%}")
print(f"{'Icon Acc':20s} {s['icon_acc']:>12.1%} {d['icon_acc']:>12.1%} {d['icon_acc']-s['icon_acc']:>+8.1%}")
EOF
