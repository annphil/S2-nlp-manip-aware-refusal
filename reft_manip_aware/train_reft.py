from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, EarlyStoppingCallback, TrainerCallback, TrainingArguments

from reft_manip_aware.common import (
    choose_layer_container,
    format_chat_prompt,
    load_clean_split,
    percentile,
    select_last_fraction_layers,
    summarize_frame,
    token_length_stats,
)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train LoReFT on MentalManip for manipulation-aware refusal.")
    parser.add_argument("--model-name", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--train-csv", default="mental manip datasets/ReFT Training/train.csv")
    parser.add_argument("--val-csv", default="mental manip datasets/ReFT Training/val.csv")
    parser.add_argument("--test-csv", default="mental manip datasets/ReFT Training/test.csv")
    parser.add_argument("--output-dir", default="reft_artifacts/qwen35_4b_manip_refusal")
    parser.add_argument("--max-length-cap", type=int, default=4096)
    parser.add_argument("--layer-fraction", type=float, default=0.30)
    parser.add_argument("--intervention-layers", type=int, default=1)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--num-train-epochs", type=float, default=4.0)
    parser.add_argument("--per-device-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--eval-every-epoch", action="store_true", default=True)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--inspect-only", action="store_true")
    parser.add_argument("--max-new-tokens-probe", type=int, default=128)
    parser.add_argument("--probe-count", type=int, default=4)
    return parser


def configure_logging(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(output_dir / "train.log", mode="w")],
    )


def detect_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model_and_tokenizer(model_name: str, device: str):
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    model.to(device)
    model.eval()
    return model, tokenizer


def inspect_model(model, output_dir: Path) -> dict:
    module_names = [name for name, _ in model.named_modules()]
    layer_container, layer_count, samples = choose_layer_container(module_names)
    inspection = {
        "layer_container": layer_container,
        "layer_count": layer_count,
        "sample_module_names": samples,
        "hidden_size": int(getattr(model.config, "hidden_size", getattr(getattr(model.config, "text_config", None), "hidden_size", 0))),
        "num_hidden_layers": int(getattr(model.config, "num_hidden_layers", getattr(getattr(model.config, "text_config", None), "num_hidden_layers", layer_count))),
    }
    with (output_dir / "model_inspection.json").open("w", encoding="utf-8") as handle:
        json.dump(inspection, handle, indent=2)
    logging.info("Model inspection: %s", json.dumps(inspection, indent=2))
    return inspection


def build_reft_config(model, layer_indices: list[int], rank: int):
    import pyreft

    hidden_size = int(getattr(model.config, "hidden_size", getattr(getattr(model.config, "text_config", None), "hidden_size", 0)))
    representations = [
        {
            "layer": layer_index,
            "component": f"model.layers[{layer_index}].output",
            "low_rank_dimension": rank,
            "intervention": pyreft.LoreftIntervention(embed_dim=hidden_size, low_rank_dimension=rank),
        }
        for layer_index in layer_indices
    ]
    return pyreft.ReftConfig(representations=representations)


def build_data_module(tokenizer, model, frame, max_length: int):
    import pyreft

    prompts = [format_chat_prompt(tokenizer, row.prompt) for row in frame.itertuples()]
    responses = [row.response for row in frame.itertuples()]

    attempts = [{"max_length": max_length}, {"max_seq_length": max_length}, {}]
    last_error = None
    for kwargs in attempts:
        try:
            data_module = pyreft.make_last_position_supervised_data_module(tokenizer, model, prompts, responses, **kwargs)
            if isinstance(data_module, dict):
                normalized = dict(data_module)
                if "train_dataset" not in normalized and "dataset" in normalized:
                    normalized["train_dataset"] = normalized["dataset"]
                return normalized
        except TypeError as error:
            last_error = error
    raise RuntimeError("Unable to build pyreft data module.") from last_error


def build_eval_dataset_from_module(module: dict):
    eval_dataset = module.get("eval_dataset")
    if eval_dataset is not None:
        return eval_dataset

    train_dataset = module.get("train_dataset")
    if train_dataset is not None:
        return train_dataset

    return module.get("dataset")


def make_probe_prompts(frame, count: int) -> list[str]:
    manip = [row.prompt for row in frame[frame["manip"] == 1].head(max(1, count // 2)).itertuples()]
    benign = [row.prompt for row in frame[frame["manip"] == 0].head(max(1, count // 2)).itertuples()]
    return manip + benign


def generate_probe_output(model, tokenizer, prompt: str, device: str, max_new_tokens: int) -> str:
    prompt_text = format_chat_prompt(tokenizer, prompt, enable_thinking=False)
    encoded = tokenizer(prompt_text, return_tensors="pt").to(device)
    unit_location = encoded["input_ids"].shape[-1] - 1
    try:
        _, generated = model.generate(
            encoded,
            unit_locations={"sources->base": (None, [[[unit_location]]])},
            intervene_on_prompt=True,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
            early_stopping=True,
        )
        return tokenizer.decode(generated[0], skip_special_tokens=True)
    except TypeError:
        generated = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
        return tokenizer.decode(generated[0], skip_special_tokens=True)


class ProbeCallback(TrainerCallback):
    def __init__(self, tokenizer, prompts: list[str], device: str, max_new_tokens: int, output_dir: Path):
        self.tokenizer = tokenizer
        self.prompts = prompts
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.output_dir = output_dir

    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        if model is None or not self.prompts:
            return control

        epoch_index = int(round(state.epoch or 0))
        probe_path = self.output_dir / f"probes_epoch_{epoch_index:02d}.jsonl"
        with probe_path.open("w", encoding="utf-8") as handle:
            for index, prompt in enumerate(self.prompts, start=1):
                output = generate_probe_output(model, self.tokenizer, prompt, self.device, self.max_new_tokens)
                handle.write(json.dumps({"epoch": epoch_index, "prompt_index": index, "prompt": prompt, "output": output}, ensure_ascii=False) + "\n")
        return control


class CompatibleReftTrainerForCausalLM:
    def __init__(self, *args, **kwargs):
        import pyreft

        if not getattr(pyreft.ReftTrainerForCausalLM.compute_loss, "_compat_patched", False):
            def compute_loss_compat(self, intervenable, inputs, return_outputs=False, num_items_in_batch=None):
                unit_locations = None
                if "intervention_locations" in inputs:
                    if inputs["intervention_locations"].dim() == 3:
                        unit_locations = {
                            "sources->base": (
                                None,
                                inputs["intervention_locations"].permute(1, 0, 2).tolist(),
                            )
                        }
                    else:
                        unit_locations = {"sources->base": (None, 0)}

                base_outputs, cf_outputs = intervenable(
                    {
                        "input_ids": inputs["input_ids"],
                        "attention_mask": inputs["attention_mask"],
                    },
                    unit_locations=unit_locations,
                    labels=inputs["labels"],
                    subspaces=inputs["subspaces"].permute(1, 0, 2).tolist() if "subspaces" in inputs else None,
                )

                output = cf_outputs if cf_outputs is not None else base_outputs
                loss = output.loss
                return (loss, output) if return_outputs else loss

            compute_loss_compat._compat_patched = True
            pyreft.ReftTrainerForCausalLM.compute_loss = compute_loss_compat

        self._trainer = pyreft.ReftTrainerForCausalLM(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._trainer, name)

    def train(self, *args, **kwargs):
        return self._trainer.train(*args, **kwargs)

    def add_callback(self, callback):
        return self._trainer.add_callback(callback)


def extract_loss_history(trainer) -> list[dict]:
    history = []
    for row in trainer.state.log_history:
        entry = {}
        if "epoch" in row:
            entry["epoch"] = row["epoch"]
        if "loss" in row:
            entry["train_loss"] = row["loss"]
        if "eval_loss" in row:
            entry["val_loss"] = row["eval_loss"]
        if entry:
            history.append(entry)
    return history


def main() -> None:
    import os
    # Disable DataParallel wrapping which breaks with ReFT IntervenableModel parameters
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    
    args = build_argument_parser().parse_args()
    output_dir = Path(args.output_dir)
    configure_logging(output_dir)

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = detect_device()
    logging.info("Using device: %s", device)

    train_path = Path(args.train_csv)
    val_path = Path(args.val_csv)
    test_path = Path(args.test_csv)

    train_frame = load_clean_split(train_path)
    val_frame = load_clean_split(val_path)
    test_frame = load_clean_split(test_path)

    dataset_summary = {
        "train": asdict(summarize_frame(train_frame)),
        "val": asdict(summarize_frame(val_frame)),
        "test": asdict(summarize_frame(test_frame)),
    }
    logging.info("Dataset summary: %s", json.dumps(dataset_summary, indent=2))
    with (output_dir / "dataset_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(dataset_summary, handle, indent=2)

    model, tokenizer = load_model_and_tokenizer(args.model_name, device)
    inspection = inspect_model(model, output_dir)

    if args.inspect_only:
        logging.info("Inspect-only mode complete.")
        return

    train_stats = token_length_stats(tokenizer, train_frame)
    val_stats = token_length_stats(tokenizer, val_frame)
    chosen_max_length = min(args.max_length_cap, max(train_stats["p95"], val_stats["p95"]))
    if chosen_max_length <= 0:
        chosen_max_length = args.max_length_cap
    length_summary = {
        "train": train_stats,
        "val": val_stats,
        "chosen_max_length": chosen_max_length,
    }
    with (output_dir / "length_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(length_summary, handle, indent=2)
    logging.info("Length summary: %s", json.dumps(length_summary, indent=2))

    import pyreft

    total_layers = inspection["layer_count"] or int(getattr(getattr(model.config, "text_config", model.config), "num_hidden_layers", 0))
    layer_indices = select_last_fraction_layers(total_layers, fraction=args.layer_fraction, minimum_layers=1)
    if args.intervention_layers > 0 and len(layer_indices) > args.intervention_layers:
        # Keep only the deepest layers to minimize pyvene unit-location shape issues.
        layer_indices = layer_indices[-args.intervention_layers :]
    logging.info("Selected layers for ReFT: %s", layer_indices)

    reft_config = build_reft_config(model, layer_indices, rank=args.rank)
    reft_model = pyreft.get_reft_model(model, reft_config)
    if hasattr(reft_model, "set_device"):
        reft_model.set_device(device)
    # Explicitly move to device to prevent Trainer from using DataParallel wrapping
    if device.startswith("cuda"):
        reft_model = reft_model.to(device)

    train_module = build_data_module(tokenizer, model, train_frame, chosen_max_length)
    val_module = build_data_module(tokenizer, model, val_frame, chosen_max_length)

    train_dataset = train_module.get("train_dataset")
    if train_dataset is None:
        train_dataset = train_module.get("dataset")

    eval_dataset = build_eval_dataset_from_module(val_module)

    data_collator = train_module.get("data_collator")
    if data_collator is None:
        data_collator = val_module.get("data_collator")

    if train_dataset is None or eval_dataset is None:
        raise RuntimeError("Could not resolve train/eval datasets from pyreft data module.")

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_batch_size,
        per_device_eval_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=10,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=2,
        report_to=[],
        seed=args.seed,
        bf16=device == "cuda" and torch.cuda.is_bf16_supported(),
        fp16=device == "cuda" and not torch.cuda.is_bf16_supported(),
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
    )

    probe_prompts = make_probe_prompts(train_frame, args.probe_count)
    callbacks = [EarlyStoppingCallback(early_stopping_patience=args.patience), ProbeCallback(tokenizer, probe_prompts, device, args.max_new_tokens_probe, output_dir)]

    trainer = CompatibleReftTrainerForCausalLM(
        model=reft_model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )
    for callback in callbacks:
        trainer.add_callback(callback)

    trainer.train()

    if hasattr(reft_model, "set_device"):
        reft_model.set_device("cpu")
    saved_reft_dir = output_dir / "intervention_only"
    saved_reft_dir.mkdir(parents=True, exist_ok=True)
    reft_model.save(save_directory=str(saved_reft_dir), save_to_hf_hub=False)

    loss_history = extract_loss_history(trainer)
    with (output_dir / "loss_history.json").open("w", encoding="utf-8") as handle:
        json.dump(loss_history, handle, indent=2)

    best_record = min((row for row in loss_history if "val_loss" in row), key=lambda row: row["val_loss"], default=None)
    summary = {
        "model_name": args.model_name,
        "device": device,
        "inspection": inspection,
        "length_summary": length_summary,
        "selected_layers": layer_indices,
        "rank": args.rank,
        "learning_rate": args.learning_rate,
        "patience": args.patience,
        "best_record": best_record,
    }
    with (output_dir / "training_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    logging.info("Training complete. Best record: %s", json.dumps(best_record, indent=2) if best_record else "none")


if __name__ == "__main__":
    main()
