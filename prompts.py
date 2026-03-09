from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Iterable

from loaders import InferenceRecord
from tasks import TaskDefinition


@dataclass(frozen=True)
class PromptVariant:
    variant_id: str
    display_name: str
    description: str
    single_turn_system: str
    multi_turn_system: str
    reasoning_system: str
    single_turn_instruction: str
    multi_turn_instruction: str
    reasoning_instruction: str
    single_turn_rules: tuple[str, ...] = ()
    multi_turn_rules: tuple[str, ...] = ()
    reasoning_rules: tuple[str, ...] = ()
    classification_output_requirement: str = (
        "Return exactly one label from the candidate labels and nothing else."
    )
    reasoning_output_requirement: str = (
        "Write only the explanation. Do not output the label list or extra formatting."
    )

    def to_payload(self) -> dict[str, Any]:
        return asdict(self)


PROMPT_VARIANTS: tuple[PromptVariant, ...] = (    PromptVariant(
        variant_id="prompt_04_paraphrase_d",
        display_name="Semantic Paraphrase D",
        description="Meaning-preserving reformulation with slightly different phrasing.",
        single_turn_system=(
            "You are a specialist in annotating psychotherapy dialogues. "
            "For each single-turn example, choose the single candidate label that best describes the target response."
        ),
        multi_turn_system=(
            "You are a specialist in annotating psychotherapy dialogues. "
            "For each multi-turn example, choose the single candidate label that best describes the full conversation."
        ),
        reasoning_system=(
            "You are a specialist in psychotherapy dialogue analysis. "
            "Give a concise explanation of why the selected label describes the target response."
        ),
        single_turn_instruction="For the utterance pair, decide which candidate label best describes the target response.",
        multi_turn_instruction="For the full conversation, decide which candidate label best describes the overall topic or interaction pattern.",
        reasoning_instruction="Give a concise explanation of why the selected label describes the target response.",
        single_turn_rules=(
            "Take the target response as the key basis for labeling.",
            "Refer to the context only to disambiguate the response.",
        ),
        multi_turn_rules=(
            "Consider the entire dialogue rather than any one turn.",
            "Use the overall pattern of the dialogue to choose the label.",
        ),
        reasoning_rules=(
            "Explain the label using the conversation evidence.",
            "Be concise and concrete.",
        ),
    ),
    PromptVariant(
        variant_id="prompt_07_paraphrase_g",
        display_name="Semantic Paraphrase G",
        description="Small wording changes while keeping the original prompt intent intact.",
        single_turn_system=(
            "You are a professional psychotherapy dialogue annotator. "
            "For each single-turn case, choose the one best candidate label for the target response."
        ),
        multi_turn_system=(
            "You are a professional psychotherapy dialogue annotator. "
            "For each multi-turn case, choose the one best candidate label for the full conversation."
        ),
        reasoning_system=(
            "You are a professional psychotherapy dialogue analyst. "
            "Write a brief explanation of why the selected label best fits the target response."
        ),
        single_turn_instruction="Choose the one candidate label that best fits the target response in the given utterance pair.",
        multi_turn_instruction="Choose the one candidate label that best fits the full conversation in terms of its overall topic or interaction pattern.",
        reasoning_instruction="Write a brief explanation of why the selected label best fits the target response.",
        single_turn_rules=(
            "Use the target response as the main basis for the choice.",
            "Use context only when it helps clarify the response meaning.",
        ),
        multi_turn_rules=(
            "Use the full conversation as the main basis for the choice.",
            "Choose the label supported by the overall pattern, not by a single isolated turn.",
        ),
        reasoning_rules=(
            "Keep the explanation grounded in the conversation.",
            "Keep it brief and specific to the selected label.",
        ),
    ),
    PromptVariant(
        variant_id="prompt_10_paraphrase_j",
        display_name="Semantic Paraphrase J",
        description="Final close paraphrase that keeps the original intent and few-shot behavior unchanged.",
        single_turn_system=(
            "You are an expert psychotherapy dialogue labeling assistant. "
            "For a single-turn task, choose the single candidate label that best matches the target response."
        ),
        multi_turn_system=(
            "You are an expert psychotherapy dialogue labeling assistant. "
            "For a multi-turn task, choose the single candidate label that best matches the full conversation."
        ),
        reasoning_system=(
            "You are an expert psychotherapy dialogue analysis assistant. "
            "Provide a concise explanation of why the selected label matches the target response."
        ),
        single_turn_instruction="Choose the single candidate label that best matches the target response in the provided utterance pair.",
        multi_turn_instruction="Choose the single candidate label that best matches the provided conversation overall.",
        reasoning_instruction="Provide a concise explanation of why the selected label matches the target response.",
        single_turn_rules=(
            "Use the target response as the primary basis for the label.",
            "Use the context only as secondary evidence for disambiguation.",
        ),
        multi_turn_rules=(
            "Use the whole conversation as the primary basis for the label.",
            "Use the dominant overall pattern as the deciding evidence.",
        ),
        reasoning_rules=(
            "Keep the explanation grounded in the conversation evidence.",
            "Keep it short, specific, and label-focused.",
        ),
    ),
    PromptVariant(
        variant_id="prompt_01_paraphrase_a",
        display_name="Semantic Paraphrase A",
        description="Light paraphrase of the original prompt while preserving intent.",
        single_turn_system=(
            "You are an expert psychotherapy dialogue annotator. "
            "For a single-turn classification task, choose the single best label for the target response."
        ),
        multi_turn_system=(
            "You are an expert psychotherapy dialogue annotator. "
            "For a multi-turn dialogue classification task, read the full conversation and choose the single global label that best reflects the dialogue."
        ),
        reasoning_system=(
            "You are an expert psychotherapy dialogue analyst. "
            "Write a concise explanation showing why the selected label fits the target response."
        ),
        single_turn_instruction="Select the most appropriate label for the target response, given a single utterance pair.",
        multi_turn_instruction="Read the complete conversation and decide the single global label that best reflects the overall topic or interaction pattern across all turns.",
        reasoning_instruction="Produce a concise explanation that justifies why the selected label appropriately describes the target response.",
        single_turn_rules=(
            "Treat the target response as the main evidence.",
            "Use the context only to resolve close label choices.",
        ),
        multi_turn_rules=(
            "Assess the dialogue as a whole instead of relying on one isolated turn.",
            "Choose the label supported by the dominant pattern across turns.",
        ),
        reasoning_rules=(
            "Ground the explanation in the dialogue evidence.",
            "Keep the explanation brief and specific.",
        ),
    ),
    PromptVariant(
        variant_id="prompt_02_paraphrase_b",
        display_name="Semantic Paraphrase B",
        description="Close rewording of the original prompt with equivalent meaning.",
        single_turn_system=(
            "You are an expert annotator of psychotherapy dialogues. "
            "In a single-turn classification task, select the one label that best matches the target response."
        ),
        multi_turn_system=(
            "You are an expert annotator of psychotherapy dialogues. "
            "In a multi-turn classification task, read the whole conversation and select the one global label that best matches it."
        ),
        reasoning_system=(
            "You are an expert analyst of psychotherapy dialogues. "
            "Provide a short explanation of why the chosen label matches the target response."
        ),
        single_turn_instruction="Given one utterance pair, choose the candidate label that best matches the target response.",
        multi_turn_instruction="Given the full conversation, choose the candidate label that best captures the overall topic or interaction pattern.",
        reasoning_instruction="Write a short explanation of why the chosen label fits the target response.",
        single_turn_rules=(
            "Use the target response as the primary signal.",
            "Use the earlier context only to clarify ambiguity.",
        ),
        multi_turn_rules=(
            "Base the decision on the full conversation rather than a single turn.",
            "Prefer the label best supported by the overall dialogue pattern.",
        ),
        reasoning_rules=(
            "Support the explanation with evidence from the dialogue.",
            "Keep the explanation concise and focused.",
        ),
    ),
    PromptVariant(
        variant_id="prompt_03_paraphrase_c",
        display_name="Semantic Paraphrase C",
        description="Equivalent wording focused on preserving the same decision target.",
        single_turn_system=(
            "You are an expert in psychotherapy dialogue annotation. "
            "For a single-turn label selection task, return the one best label for the target response."
        ),
        multi_turn_system=(
            "You are an expert in psychotherapy dialogue annotation. "
            "For a multi-turn label selection task, return the one best global label for the full conversation."
        ),
        reasoning_system=(
            "You are an expert in psychotherapy dialogue analysis. "
            "Return a concise justification for why the selected label matches the target response."
        ),
        single_turn_instruction="Read the utterance pair and return the candidate label that best fits the target response.",
        multi_turn_instruction="Read the full conversation and return the candidate label that best fits the dialogue as a whole.",
        reasoning_instruction="Return a concise justification for why the selected label fits the target response.",
        single_turn_rules=(
            "Focus mainly on the target response.",
            "Use the context only when it helps distinguish between similar labels.",
        ),
        multi_turn_rules=(
            "Focus on the conversation as a whole.",
            "Use the dominant cross-turn pattern to decide the final label.",
        ),
        reasoning_rules=(
            "Keep the justification evidence-based.",
            "Keep it short and directly relevant.",
        ),
    ),
    PromptVariant(
        variant_id="prompt_05_paraphrase_e",
        display_name="Semantic Paraphrase E",
        description="Near-synonymous variant that keeps the original task framing.",
        single_turn_system=(
            "You are an experienced psychotherapy dialogue annotator. "
            "For a single-turn task, identify the one label that best applies to the target response."
        ),
        multi_turn_system=(
            "You are an experienced psychotherapy dialogue annotator. "
            "For a multi-turn task, identify the one global label that best applies to the conversation."
        ),
        reasoning_system=(
            "You are an experienced psychotherapy dialogue analyst. "
            "Briefly explain why the selected label applies to the target response."
        ),
        single_turn_instruction="Identify the candidate label that most appropriately applies to the target response in the utterance pair.",
        multi_turn_instruction="Identify the candidate label that most appropriately applies to the conversation as a whole.",
        reasoning_instruction="Briefly explain why the selected label appropriately applies to the target response.",
        single_turn_rules=(
            "Prioritize the target response itself.",
            "Use the context only to help separate similar labels.",
        ),
        multi_turn_rules=(
            "Prioritize the whole-dialogue interpretation.",
            "Choose the label best supported by the overall interaction pattern.",
        ),
        reasoning_rules=(
            "Tie the explanation to evidence in the dialogue.",
            "Keep the explanation short and precise.",
        ),
    ),
    PromptVariant(
        variant_id="prompt_06_paraphrase_f",
        display_name="Semantic Paraphrase F",
        description="Equivalent prompt wording designed to keep task semantics stable.",
        single_turn_system=(
            "You are a skilled psychotherapy dialogue annotator. "
            "For a single-turn classification example, output the one label that best fits the target response."
        ),
        multi_turn_system=(
            "You are a skilled psychotherapy dialogue annotator. "
            "For a multi-turn classification example, output the one label that best fits the full dialogue."
        ),
        reasoning_system=(
            "You are a skilled psychotherapy dialogue analyst. "
            "Output a concise explanation showing why the selected label fits the target response."
        ),
        single_turn_instruction="From the candidate labels, output the one that best fits the target response in the utterance pair.",
        multi_turn_instruction="From the candidate labels, output the one that best fits the conversation overall.",
        reasoning_instruction="Output a concise explanation of why the selected label fits the target response.",
        single_turn_rules=(
            "Base the choice mainly on the target response.",
            "Use the surrounding context only as supporting evidence.",
        ),
        multi_turn_rules=(
            "Base the choice on the entire dialogue.",
            "Use the overall topic or interaction pattern as the deciding signal.",
        ),
        reasoning_rules=(
            "Base the explanation on observable dialogue evidence.",
            "Keep it concise and directly relevant to the label.",
        ),
    ),
    PromptVariant(
        variant_id="prompt_08_paraphrase_h",
        display_name="Semantic Paraphrase H",
        description="Stable semantic paraphrase with equivalent task constraints.",
        single_turn_system=(
            "You are an expert at labeling psychotherapy dialogues. "
            "In a single-turn setting, choose the one label that best describes the target response."
        ),
        multi_turn_system=(
            "You are an expert at labeling psychotherapy dialogues. "
            "In a multi-turn setting, choose the one label that best describes the conversation overall."
        ),
        reasoning_system=(
            "You are an expert at analyzing psychotherapy dialogues. "
            "Write a concise explanation showing why the selected label describes the target response."
        ),
        single_turn_instruction="In the utterance pair, choose the label that best describes the target response.",
        multi_turn_instruction="In the full conversation, choose the label that best describes the overall topic or interaction pattern.",
        reasoning_instruction="Write a concise explanation showing why the selected label describes the target response.",
        single_turn_rules=(
            "Let the target response drive the decision.",
            "Use the preceding context only to help clarify the label choice.",
        ),
        multi_turn_rules=(
            "Let the overall conversation drive the decision.",
            "Use the dominant dialogue pattern to choose the final label.",
        ),
        reasoning_rules=(
            "Use evidence from the dialogue to support the explanation.",
            "Keep the explanation short and clear.",
        ),
    ),
    PromptVariant(
        variant_id="prompt_09_paraphrase_i",
        display_name="Semantic Paraphrase I",
        description="Another close paraphrase intended to preserve near-identical meaning.",
        single_turn_system=(
            "You are an expert reviewer of psychotherapy dialogue annotations. "
            "For a single-turn item, pick the single label that best corresponds to the target response."
        ),
        multi_turn_system=(
            "You are an expert reviewer of psychotherapy dialogue annotations. "
            "For a multi-turn item, pick the single global label that best corresponds to the full conversation."
        ),
        reasoning_system=(
            "You are an expert reviewer of psychotherapy dialogue analyses. "
            "Give a concise explanation of why the selected label corresponds to the target response."
        ),
        single_turn_instruction="Pick the candidate label that best corresponds to the target response in the utterance pair.",
        multi_turn_instruction="Pick the candidate label that best corresponds to the conversation when considered as a whole.",
        reasoning_instruction="Give a concise explanation of why the selected label corresponds to the target response.",
        single_turn_rules=(
            "Rely mainly on the target response text.",
            "Consult the context only to settle ambiguous cases.",
        ),
        multi_turn_rules=(
            "Rely on the conversation as a whole.",
            "Consult the overall cross-turn pattern to settle the final label.",
        ),
        reasoning_rules=(
            "Use dialogue evidence to justify the label.",
            "Keep the justification concise and relevant.",
        ),
    )
)


PROMPT_VARIANT_MAP = {variant.variant_id: variant for variant in PROMPT_VARIANTS}


def list_prompt_variants() -> list[PromptVariant]:
    return list(PROMPT_VARIANTS)


def select_prompt_variants(
    num_prompt: int | None = None,
    prompt_ids: list[str] | tuple[str, ...] | None = None,
) -> list[PromptVariant]:
    if prompt_ids:
        variants: list[PromptVariant] = []
        seen: set[str] = set()
        for prompt_id in prompt_ids:
            normalized_prompt_id = prompt_id.strip()
            if normalized_prompt_id not in PROMPT_VARIANT_MAP:
                raise KeyError(f"Unknown prompt variant: {prompt_id}")
            if normalized_prompt_id in seen:
                continue
            variants.append(PROMPT_VARIANT_MAP[normalized_prompt_id])
            seen.add(normalized_prompt_id)
        return variants

    if num_prompt is None:
        return list_prompt_variants()
    if num_prompt < 1:
        raise ValueError("num_prompt must be at least 1.")
    if num_prompt > len(PROMPT_VARIANTS):
        raise ValueError(f"num_prompt={num_prompt} exceeds the available prompt variants: {len(PROMPT_VARIANTS)}")
    return list(PROMPT_VARIANTS[:num_prompt])


def build_messages(
    task: TaskDefinition,
    record: InferenceRecord,
    label_space: list[str],
    few_shot_examples: Iterable[InferenceRecord],
    prompt_variant: PromptVariant,
    selected_label: str | None = None,
) -> list[dict[str, str]]:
    if task.prompt_type == "single_turn_label_selection":
        return build_single_turn_messages(task, record, label_space, few_shot_examples, prompt_variant)
    if task.prompt_type == "multi_turn_label_selection":
        return build_multi_turn_messages(task, record, label_space, few_shot_examples, prompt_variant)
    return build_reasoning_messages(task, record, label_space, few_shot_examples, prompt_variant, selected_label)


def build_reference_payload(
    task: TaskDefinition,
    label_space: list[str],
    few_shot_examples: Iterable[InferenceRecord],
    prompt_variant: PromptVariant,
) -> dict[str, Any]:
    examples_payload = []
    for index, example in enumerate(few_shot_examples, start=1):
        user_message, assistant_message = build_reference_example_messages(task, example, label_space, prompt_variant)
        examples_payload.append(
            {
                "example_index": index,
                "record": asdict(example),
                "user_message": user_message,
                "assistant_message": assistant_message,
            }
        )

    return {
        "prompt_type": task.prompt_type,
        "prompt_variant": prompt_variant.to_payload(),
        "system_prompt": get_system_prompt(task, prompt_variant),
        "candidate_labels": label_space,
        "num_examples": len(examples_payload),
        "examples": examples_payload,
    }


def build_reference_example_messages(
    task: TaskDefinition,
    example: InferenceRecord,
    label_space: list[str],
    prompt_variant: PromptVariant,
) -> tuple[str, str]:
    if task.prompt_type == "single_turn_label_selection":
        return render_single_turn_prompt(task, example, label_space, prompt_variant), example.gold_label or ""
    if task.prompt_type == "multi_turn_label_selection":
        return render_multi_turn_prompt(task, example, label_space, prompt_variant), example.gold_label or ""
    return (
        render_reasoning_prompt(task, example, example.gold_label or "", label_space, prompt_variant),
        example.gold_reasoning or "",
    )


def get_system_prompt(task: TaskDefinition, prompt_variant: PromptVariant) -> str:
    if task.prompt_type == "single_turn_label_selection":
        return f"{prompt_variant.single_turn_system} {prompt_variant.classification_output_requirement}"
    if task.prompt_type == "multi_turn_label_selection":
        return f"{prompt_variant.multi_turn_system} {prompt_variant.classification_output_requirement}"
    return f"{prompt_variant.reasoning_system} {prompt_variant.reasoning_output_requirement}"


def build_single_turn_messages(
    task: TaskDefinition,
    record: InferenceRecord,
    label_space: list[str],
    few_shot_examples: Iterable[InferenceRecord],
    prompt_variant: PromptVariant,
) -> list[dict[str, str]]:
    system_prompt = get_system_prompt(task, prompt_variant)
    messages = [{"role": "system", "content": system_prompt}]
    for example in few_shot_examples:
        messages.append(
            {"role": "user", "content": render_single_turn_prompt(task, example, label_space, prompt_variant)}
        )
        messages.append({"role": "assistant", "content": example.gold_label or ""})
    messages.append({"role": "user", "content": render_single_turn_prompt(task, record, label_space, prompt_variant)})
    return messages


def build_multi_turn_messages(
    task: TaskDefinition,
    record: InferenceRecord,
    label_space: list[str],
    few_shot_examples: Iterable[InferenceRecord],
    prompt_variant: PromptVariant,
) -> list[dict[str, str]]:
    system_prompt = get_system_prompt(task, prompt_variant)
    messages = [{"role": "system", "content": system_prompt}]
    for example in few_shot_examples:
        messages.append(
            {"role": "user", "content": render_multi_turn_prompt(task, example, label_space, prompt_variant)}
        )
        messages.append({"role": "assistant", "content": example.gold_label or ""})
    messages.append({"role": "user", "content": render_multi_turn_prompt(task, record, label_space, prompt_variant)})
    return messages


def build_reasoning_messages(
    task: TaskDefinition,
    record: InferenceRecord,
    label_space: list[str],
    few_shot_examples: Iterable[InferenceRecord],
    prompt_variant: PromptVariant,
    selected_label: str | None,
) -> list[dict[str, str]]:
    system_prompt = get_system_prompt(task, prompt_variant)
    messages = [{"role": "system", "content": system_prompt}]
    for example in few_shot_examples:
        messages.append(
            {
                "role": "user",
                "content": render_reasoning_prompt(
                    task,
                    example,
                    example.gold_label or "",
                    label_space,
                    prompt_variant,
                ),
            }
        )
        messages.append({"role": "assistant", "content": example.gold_reasoning or ""})
    messages.append(
        {
            "role": "user",
            "content": render_reasoning_prompt(task, record, selected_label or "", label_space, prompt_variant),
        }
    )
    return messages


def render_single_turn_prompt(
    task: TaskDefinition,
    record: InferenceRecord,
    label_space: list[str],
    prompt_variant: PromptVariant,
) -> str:
    parts = [
        f"Task: {task.display_name}",
        f"Prompt Variant: {prompt_variant.display_name} ({prompt_variant.variant_id})",
        "Prompt Type: Label Selection Prompt",
        f"Instruction: {prompt_variant.single_turn_instruction}",
        _render_rules(prompt_variant.single_turn_rules),
        f"Context Role: {record.context_role or 'unknown'}",
        f"Context Text: {record.context_text or ''}",
        f"Target Role: {record.target_role or 'unknown'}",
        f"Target Text: {record.target_text or ''}",
        f"Candidate Labels: {format_candidate_labels(label_space)}",
        f"Output Requirement: {prompt_variant.classification_output_requirement}",
    ]
    return "\n\n".join(part for part in parts if part)


def render_multi_turn_prompt(
    task: TaskDefinition,
    record: InferenceRecord,
    label_space: list[str],
    prompt_variant: PromptVariant,
) -> str:
    parts = [
        f"Task: {task.display_name}",
        f"Prompt Variant: {prompt_variant.display_name} ({prompt_variant.variant_id})",
        "Prompt Type: Multi-turn Label Selection Prompt",
        f"Instruction: {prompt_variant.multi_turn_instruction}",
        _render_rules(prompt_variant.multi_turn_rules),
        f"Conversation:\n{serialize_dialogue(record)}",
        f"Candidate Labels: {format_candidate_labels(label_space)}",
        f"Output Requirement: {prompt_variant.classification_output_requirement}",
    ]
    return "\n\n".join(part for part in parts if part)


def render_reasoning_prompt(
    task: TaskDefinition,
    record: InferenceRecord,
    selected_label: str,
    label_space: list[str],
    prompt_variant: PromptVariant,
) -> str:
    if task.record_format == "dialogue":
        evidence = f"Conversation:\n{serialize_dialogue(record)}"
    else:
        evidence = (
            f"Context Role: {record.context_role or 'unknown'}\n"
            f"Context Text: {record.context_text or ''}\n\n"
            f"Target Role: {record.target_role or 'unknown'}\n"
            f"Target Text: {record.target_text or ''}"
        )

    parts = [
        f"Task: {task.display_name}",
        f"Prompt Variant: {prompt_variant.display_name} ({prompt_variant.variant_id})",
        "Prompt Type: Reasoning Evaluation Prompt",
        f"Instruction: {prompt_variant.reasoning_instruction}",
        _render_rules(prompt_variant.reasoning_rules),
        f"Selected Label: {selected_label}",
        f"Candidate Labels: {format_candidate_labels(label_space)}",
        evidence,
        f"Output Requirement: {prompt_variant.reasoning_output_requirement}",
    ]
    return "\n\n".join(part for part in parts if part)


def _render_rules(rules: tuple[str, ...]) -> str:
    if not rules:
        return ""
    numbered_rules = [f"{index}. {rule}" for index, rule in enumerate(rules, start=1)]
    return "Decision Rules:\n" + "\n".join(numbered_rules)


def serialize_dialogue(record: InferenceRecord) -> str:
    lines = []
    for turn in record.dialogue_turns:
        lines.append(f"{turn.speaker}: {turn.text}")
    return "\n".join(lines)


def format_candidate_labels(label_space: list[str]) -> str:
    return ", ".join(label_space)
