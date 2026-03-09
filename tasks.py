from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Literal


TaskMode = Literal["classification", "generation"]
PromptType = Literal[
    "single_turn_label_selection",
    "multi_turn_label_selection",
    "reasoning_evaluation",
]
RecordFormat = Literal["utterance_pair", "dialogue"]


@dataclass(frozen=True)
class TaskDefinition:
    task_id: str
    aliases: tuple[str, ...]
    display_name: str
    mode: TaskMode
    prompt_type: PromptType
    dataset_group: str
    record_format: RecordFormat
    label_field: str
    label_space: tuple[str, ...] = ()
    reasoning_field: str | None = None
    label_source_task: str | None = None
    description: str = ""


TASKS: Dict[str, TaskDefinition] = {
    "cei": TaskDefinition(
        task_id="cei",
        aliases=("counselor", "counselor_intervention", "counselor_intervention_label"),
        display_name="CEI - Counselor Intervention Label Selection",
        mode="classification",
        prompt_type="single_turn_label_selection",
        dataset_group="counselor",
        record_format="utterance_pair",
        label_field="intervention_label",
        label_space=(
            "Challenge/Promotion",
            "Content Summary",
            "Emotional Response",
            "Guidance/Suggestion",
            "Insight/Interpretation",
            "Questioning/Exploration",
            "Relational Immediacy",
            "Support/Encouragement",
        ),
        description="Single-turn counselor intervention classification.",
    ),
    "cap": TaskDefinition(
        task_id="cap",
        aliases=("client_emotional_valence", "emotional_valence"),
        display_name="CAP - Client Emotional Valence Label Selection",
        mode="classification",
        prompt_type="single_turn_label_selection",
        dataset_group="client",
        record_format="utterance_pair",
        label_field="emotional_valence",
        label_space=("Negative", "Positive"),
        description="Single-turn client emotional valence classification.",
    ),
    "csa": TaskDefinition(
        task_id="csa",
        aliases=("client_basic_emotion", "basic_emotion"),
        display_name="CSA - Client Basic Emotion Label Selection",
        mode="classification",
        prompt_type="single_turn_label_selection",
        dataset_group="client",
        record_format="utterance_pair",
        label_field="basic_emotion",
        label_space=(
            "Anger",
            "Anticipation",
            "Disgust",
            "Fear",
            "Joy",
            "Sadness",
            "Surprise",
            "Trust",
        ),
        description="Single-turn client basic emotion classification.",
    ),
    "cra": TaskDefinition(
        task_id="cra",
        aliases=("client_response_label", "response_label"),
        display_name="CRA - Client Response Label Selection",
        mode="classification",
        prompt_type="single_turn_label_selection",
        dataset_group="client",
        record_format="utterance_pair",
        label_field="response_label",
        label_space=(
            "Agreement/Affirmation",
            "Direct Emotional Expression",
            "Emotional Withdrawal",
            "Insight/Realization",
            "Intention to Act",
            "Problem Description",
            "Resistance/Rebuttal",
            "Self-Reflection",
        ),
        description="Single-turn client response label classification.",
    ),
    "dtc": TaskDefinition(
        task_id="dtc",
        aliases=("topic", "dialogue_topic"),
        display_name="DTC - Dialogue Topic Classification",
        mode="classification",
        prompt_type="multi_turn_label_selection",
        dataset_group="topic",
        record_format="dialogue",
        label_field="dialogue_topic",
        label_space=(
            "Career",
            "Education",
            "Emotion & Stress",
            "Family Relationship",
            "Love & Marriage",
            "Other",
            "Self-growth",
            "Sex",
            "Social Relationship",
            "Substance Use",
        ),
        description="Multi-turn dialogue topic classification.",
    ),
    "dtr": TaskDefinition(
        task_id="dtr",
        aliases=("therapy", "therapy_method"),
        display_name="DTR - Dialogue Therapy Method Recognition",
        mode="classification",
        prompt_type="multi_turn_label_selection",
        dataset_group="therapy",
        record_format="dialogue",
        label_field="therapy_method",
        label_space=(
            "Cognitive Behavioral Therapy",
            "Family Therapy",
            "Humanistic Therapy",
            "Integrative Therapy",
            "Other Therapies",
            "Postmodern Therapy",
            "Psychoanalytic Therapy",
        ),
        description="Multi-turn therapy method classification.",
    ),
    "cer": TaskDefinition(
        task_id="cer",
        aliases=("client_emotion_reasoning",),
        display_name="CER - Client Emotion Reasoning Generation",
        mode="generation",
        prompt_type="reasoning_evaluation",
        dataset_group="client",
        record_format="utterance_pair",
        label_field="basic_emotion",
        label_space=(
            "Anger",
            "Anticipation",
            "Disgust",
            "Fear",
            "Joy",
            "Sadness",
            "Surprise",
            "Trust",
        ),
        reasoning_field="basic_emotion_reasoning",
        label_source_task="csa",
        description="Generate concise reasoning for the client basic emotion label.",
    ),
    "csr": TaskDefinition(
        task_id="csr",
        aliases=("counselor_intervention_reasoning",),
        display_name="CSR - Counselor Intervention Reasoning Generation",
        mode="generation",
        prompt_type="reasoning_evaluation",
        dataset_group="counselor",
        record_format="utterance_pair",
        label_field="intervention_label",
        label_space=(
            "Challenge/Promotion",
            "Content Summary",
            "Emotional Response",
            "Guidance/Suggestion",
            "Insight/Interpretation",
            "Questioning/Exploration",
            "Relational Immediacy",
            "Support/Encouragement",
        ),
        reasoning_field="reasoning",
        label_source_task="cei",
        description="Generate concise reasoning for the counselor intervention label.",
    ),
    "crr": TaskDefinition(
        task_id="crr",
        aliases=("client_response_reasoning",),
        display_name="CRR - Client Response Reasoning Generation",
        mode="generation",
        prompt_type="reasoning_evaluation",
        dataset_group="client",
        record_format="utterance_pair",
        label_field="response_label",
        label_space=(
            "Agreement/Affirmation",
            "Direct Emotional Expression",
            "Emotional Withdrawal",
            "Insight/Realization",
            "Intention to Act",
            "Problem Description",
            "Resistance/Rebuttal",
            "Self-Reflection",
        ),
        reasoning_field="response_label_reasoning",
        label_source_task="cra",
        description="Generate concise reasoning for the client response label.",
    ),
}


TASK_ORDER = ["cei", "cap", "csa", "cra", "dtc", "dtr", "cer", "csr", "crr"]


def get_task(task_name: str) -> TaskDefinition:
    normalized = task_name.strip().lower()
    if normalized in TASKS:
        return TASKS[normalized]

    for task in TASKS.values():
        if normalized in task.aliases:
            return task

    raise KeyError(f"Unknown task: {task_name}")


def expand_task_names(task_names: Iterable[str]) -> list[TaskDefinition]:
    names = [name.strip().lower() for name in task_names]
    if not names or names == ["all"] or "all" in names:
        return [TASKS[task_id] for task_id in TASK_ORDER]

    resolved: list[TaskDefinition] = []
    seen: set[str] = set()
    for name in names:
        task = get_task(name)
        if task.task_id not in seen:
            resolved.append(task)
            seen.add(task.task_id)
    return resolved


def list_supported_tasks() -> list[TaskDefinition]:
    return [TASKS[task_id] for task_id in TASK_ORDER]
