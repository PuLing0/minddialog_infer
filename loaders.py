from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tasks import TaskDefinition


@dataclass
class DialogueTurn:
    speaker: str
    text: str


@dataclass
class InferenceRecord:
    record_id: str
    source_file: str
    context_role: str | None = None
    context_text: str | None = None
    target_role: str | None = None
    target_text: str | None = None
    dialogue_turns: list[DialogueTurn] = field(default_factory=list)
    gold_label: str | None = None
    gold_reasoning: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def resolve_data_path(data_dir: Path, dataset_group: str, split: str) -> Path:
    return data_dir / dataset_group / f"{dataset_group}_{split}.json"


def load_json(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_task_records(task: TaskDefinition, data_dir: Path, split: str = "test") -> list[InferenceRecord]:
    path = resolve_data_path(data_dir, task.dataset_group, split)
    raw_items = load_json(path)

    if task.record_format == "utterance_pair":
        return [_load_utterance_pair_record(item, task) for item in raw_items]

    return [_load_dialogue_record(item, task) for item in raw_items]


def collect_label_space(task: TaskDefinition, data_dir: Path) -> list[str]:
    label_set: set[str] = set()
    for split in ("train", "test"):
        for record in load_task_records(task, data_dir, split=split):
            if record.gold_label:
                label_set.add(record.gold_label)
    return sorted(label_set)


def select_few_shot_examples(
    records: list[InferenceRecord],
    shots: int,
    seed: int | None = None,
) -> list[InferenceRecord]:
    if shots <= 0:
        return []

    buckets: dict[str, list[InferenceRecord]] = {}
    for record in records:
        key = record.gold_label or "__unlabeled__"
        buckets.setdefault(key, []).append(record)

    label_order = sorted(buckets)
    if seed is not None and label_order:
        rng = random.Random(seed)
        offset = rng.randrange(len(label_order))
        label_order = label_order[offset:] + label_order[:offset]
        for label in label_order:
            rng.shuffle(buckets[label])

    selected: list[InferenceRecord] = []
    while len(selected) < shots:
        progressed = False
        for label in label_order:
            if not buckets[label]:
                continue
            selected.append(buckets[label].pop(0))
            progressed = True
            if len(selected) >= shots:
                break
        if not progressed:
            break

    return selected


def _load_utterance_pair_record(item: dict[str, Any], task: TaskDefinition) -> InferenceRecord:
    labels = item.get("target", {}).get("labels", {})
    return InferenceRecord(
        record_id=item.get("id") or item.get("source_file") or "unknown",
        source_file=item.get("source_file", ""),
        context_role=item.get("context", {}).get("speaker"),
        context_text=item.get("context", {}).get("text", ""),
        target_role=item.get("target", {}).get("speaker"),
        target_text=item.get("target", {}).get("text", ""),
        gold_label=labels.get(task.label_field),
        gold_reasoning=labels.get(task.reasoning_field) if task.reasoning_field else None,
        metadata={
            "dataset_group": task.dataset_group,
            "start_time": item.get("target", {}).get("start_time"),
            "end_time": item.get("target", {}).get("end_time"),
        },
    )


def _load_dialogue_record(item: dict[str, Any], task: TaskDefinition) -> InferenceRecord:
    content = item.get("content", {})
    dialogue_labels = content.get("dialogue_labels", {})
    turns = [
        DialogueTurn(speaker=turn.get("speaker", "unknown"), text=turn.get("text", ""))
        for turn in content.get("labeled_dialogues", [])
    ]
    return InferenceRecord(
        record_id=f"{item.get('filename', 'unknown')}::{item.get('file_index', 0)}",
        source_file=item.get("filename", ""),
        dialogue_turns=turns,
        gold_label=dialogue_labels.get(task.label_field),
        gold_reasoning=dialogue_labels.get(task.reasoning_field) if task.reasoning_field else None,
        metadata={
            "file_index": item.get("file_index", 0),
            "dataset_group": task.dataset_group,
        },
    )
