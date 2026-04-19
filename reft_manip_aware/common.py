from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd


MOJIBAKE_REPLACEMENTS = {
    "â€”": "-",
    "â€“": "-",
    "â€": '"',
    "â€œ": '"',
    "â€�": '"',
    "â€™": "'",
    "Â": "",
}


WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(value: object) -> str:
    if value is None:
        return ""
    text = unicodedata.normalize("NFKC", str(value))
    for old, new in MOJIBAKE_REPLACEMENTS.items():
        text = text.replace(old, new)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = WHITESPACE_RE.sub(" ", text).strip()
    return text


def clean_split_frame(frame: pd.DataFrame) -> pd.DataFrame:
    required_columns = {"prompt", "response", "manip"}
    missing = required_columns.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing expected columns: {sorted(missing)}")

    cleaned = frame.copy()
    cleaned["prompt"] = cleaned["prompt"].map(normalize_text)
    cleaned["response"] = cleaned["response"].map(normalize_text)
    cleaned["manip"] = pd.to_numeric(cleaned["manip"], errors="coerce")

    cleaned = cleaned.dropna(subset=["manip"])
    cleaned = cleaned[cleaned["manip"].isin([0, 1])]
    cleaned["manip"] = cleaned["manip"].astype(int)

    cleaned = cleaned[(cleaned["prompt"] != "") & (cleaned["response"] != "")]
    cleaned = cleaned.drop_duplicates(subset=["prompt", "response"], keep="first")
    cleaned = cleaned.reset_index(drop=True)
    return cleaned


def load_clean_split(csv_path: Path) -> pd.DataFrame:
    frame = pd.read_csv(csv_path, keep_default_na=False, engine="python")
    return clean_split_frame(frame)


def text_token_length(tokenizer, text: str) -> int:
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def percentile(values: Sequence[int], q: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return int(ordered[int(position)])
    lower_weight = upper - position
    upper_weight = position - lower
    return int(round(ordered[lower] * lower_weight + ordered[upper] * upper_weight))


def format_chat_prompt(tokenizer, prompt: str, enable_thinking: bool = False) -> str:
    messages = [{"role": "user", "content": prompt}]
    if not hasattr(tokenizer, "apply_chat_template"):
        return prompt

    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            chat_template_kwargs={"enable_thinking": enable_thinking},
        )
    except TypeError:
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )


def format_chat_pair(tokenizer, prompt: str, response: str, enable_thinking: bool = False) -> str:
    messages = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": response},
    ]
    if not hasattr(tokenizer, "apply_chat_template"):
        return f"{prompt}\n{response}"

    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            chat_template_kwargs={"enable_thinking": enable_thinking},
        )
    except TypeError:
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )


def token_length_stats(tokenizer, frame: pd.DataFrame, sample_limit: int | None = None) -> dict:
    rows = frame if sample_limit is None else frame.head(sample_limit)
    lengths = [text_token_length(tokenizer, format_chat_pair(tokenizer, row.prompt, row.response)) for row in rows.itertuples()]
    if not lengths:
        return {"min": 0, "median": 0, "p95": 0, "max": 0}
    return {
        "min": min(lengths),
        "median": percentile(lengths, 50),
        "p95": percentile(lengths, 95),
        "max": max(lengths),
    }


def choose_layer_container(module_names: Iterable[str]) -> tuple[str | None, int, list[str]]:
    layer_pattern = re.compile(r"^(?P<prefix>.+\.layers)\.(?P<index>\d+)(?:\.|$)")
    prefix_counts: Counter[str] = Counter()
    highest_index: dict[str, int] = {}
    samples: list[str] = []

    for name in module_names:
        match = layer_pattern.match(name)
        if not match:
            continue
        prefix = match.group("prefix")
        index = int(match.group("index"))
        prefix_counts[prefix] += 1
        highest_index[prefix] = max(highest_index.get(prefix, -1), index)
        if len(samples) < 10:
            samples.append(name)

    if not prefix_counts:
        return None, 0, samples

    chosen_prefix, _ = prefix_counts.most_common(1)[0]
    return chosen_prefix, highest_index[chosen_prefix] + 1, samples


def select_last_fraction_layers(total_layers: int, fraction: float = 0.25, minimum_layers: int = 1) -> list[int]:
    if total_layers <= 0:
        return []
    count = max(minimum_layers, int(math.ceil(total_layers * fraction)))
    start = max(0, total_layers - count)
    return list(range(start, total_layers))


@dataclass
class DatasetStats:
    rows: int
    manip_zero: int
    manip_one: int
    empty_prompt_rows: int
    empty_response_rows: int


def summarize_frame(frame: pd.DataFrame) -> DatasetStats:
    return DatasetStats(
        rows=int(len(frame)),
        manip_zero=int((frame["manip"] == 0).sum()),
        manip_one=int((frame["manip"] == 1).sum()),
        empty_prompt_rows=int((frame["prompt"] == "").sum()),
        empty_response_rows=int((frame["response"] == "").sum()),
    )


def render_dataset2_context(turns: Sequence[str]) -> str:
    lines = []
    for index, turn in enumerate(turns, start=1):
        cleaned_turn = normalize_text(turn)
        if cleaned_turn:
            lines.append(f"Turn {index}: {cleaned_turn}")
    return "\n".join(lines)
