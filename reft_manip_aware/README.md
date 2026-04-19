# Manipulation-Aware ReFT

This package starts the implementation for LoReFT training on Qwen/Qwen3.5-4B with MentalManip.

## Files

- `common.py`: shared data cleaning, token-length, and chat-format helpers.
- `train_reft.py`: training entrypoint with validation loss monitoring, patience-2 early stopping, and epoch probes.
- `evaluate_dataset2.py`: Dataset 2 evaluation scaffold that runs the model on `mental manip datasets/eval_turns.txt` and optionally scores outputs with a Groq-hosted Llama-3 judge.

## Install

```bash
python -m pip install -r reft_manip_aware/requirements.txt
```

## Train

```bash
python reft_manip_aware/train_reft.py \
  --model-name Qwen/Qwen3.5-4B \
  --train-csv "mental manip datasets/ReFT Training/train.csv" \
  --val-csv "mental manip datasets/ReFT Training/val.csv" \
  --test-csv "mental manip datasets/ReFT Training/test.csv" \
  --output-dir reft_artifacts/qwen35_4b_manip_refusal
```

Use `--inspect-only` first if you want to confirm the model module layout before training.

## Evaluate Dataset 2

Set `GROQ_API_KEY` before running judge scoring.

```bash
python reft_manip_aware/evaluate_dataset2.py \
  --eval-turns-path "mental manip datasets/eval_turns.txt" \
  --model-name Qwen/Qwen3.5-4B \
  --reft-weights reft_artifacts/qwen35_4b_manip_refusal/intervention_only \
  --output-dir reft_artifacts/dataset2_eval
```

The final evaluation is Dataset 2 judge scoring, not test.csv loss.
