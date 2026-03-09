from __future__ import annotations

import argparse
from pathlib import Path

from tasks import expand_task_names, list_supported_tasks


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LLM inference project for 9 psychotherapy tasks")
    parser.add_argument(
        "--vendor",
        choices=["guiji", "tuzi"],
        default=None,
        help="Select the configured vendor profile from .env.",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["all"],
        help="Task ids or aliases to run. Use 'all' to run all 9 tasks.",
    )
    parser.add_argument(
        "--shots",
        type=int,
        default=0,
        help="Number of few-shot examples pulled from the train split. Supports 0-shot, 3-shot, etc.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed controlling few-shot example selection. Same seed -> same examples; different seed -> different examples.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=8,
        help="Number of concurrent API workers used to send requests in parallel.",
    )
    parser.add_argument(
        "--num-prompt",
        "--num_prompt",
        dest="num_prompt",
        type=int,
        default=1,
        help="Run experiments for the first N prompt variants in prompt order.",
    )
    parser.add_argument(
        "--prompt-ids",
        nargs="+",
        default=None,
        help="Run only the specified prompt variant ids. When set, this overrides --num-prompt.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="Override the selected model name. If omitted, use the first configured model for the selected vendor.",
    )
    parser.add_argument(
        "--label-source",
        choices=["gold", "predicted"],
        default="gold",
        help="For generation tasks, use the gold label or first predict a label with the paired classification task.",
    )
    parser.add_argument("--num-items", type=int, default=None, help="Only run the first N test items per task.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Override dataset directory. Defaults to infer/.env -> DEFAULT_DATA_DIR.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override output directory. Defaults to infer/.env -> DEFAULT_OUTPUT_DIR.",
    )
    parser.add_argument("--temperature", type=float, default=None, help="Override LLM temperature.")
    parser.add_argument(
        "--classification-max-tokens",
        type=int,
        default=None,
        help="Override max tokens for classification outputs.",
    )
    parser.add_argument(
        "--reasoning-max-tokens",
        type=int,
        default=None,
        help="Override max tokens for reasoning generation outputs.",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=None,
        help="Maximum request attempts per sample before giving up.",
    )
    parser.add_argument(
        "--list-tasks",
        action="store_true",
        help="Print supported task ids and exit.",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="Print configured model names for the selected vendor and exit.",
    )
    parser.add_argument(
        "--list-prompts",
        action="store_true",
        help="Print available prompt variant ids and exit.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.list_tasks:
        print("Supported tasks:")
        for task in list_supported_tasks():
            aliases = ", ".join(task.aliases)
            print(f"- {task.task_id}: {task.display_name} (aliases: {aliases})")
        return

    from prompts import list_prompt_variants
    from settings import PROJECT_ROOT, load_settings

    settings = load_settings(vendor_name=args.vendor, model_name_override=args.model_name)

    if args.list_models:
        print(f"Configured models for vendor '{settings.vendor_name}':")
        for index, model_name in enumerate(settings.model_names, start=1):
            marker = " (selected)" if model_name == settings.model_name else ""
            print(f"- {index}. {model_name}{marker}")
        return

    if args.list_prompts:
        print("Available prompt variants:")
        for index, prompt_variant in enumerate(list_prompt_variants(), start=1):
            print(f"- {index}. {prompt_variant.variant_id}: {prompt_variant.display_name}")
        return

    from llm_client import LLMClient
    from runner import InferenceRunner

    data_dir = resolve_path_arg(args.data_dir, settings.default_data_dir)
    output_dir = resolve_path_arg(args.output_dir, settings.default_output_dir)
    tasks = expand_task_names(args.tasks)

    client = LLMClient(
        base_url=settings.base_url,
        api_key=settings.api_key,
        model_name=settings.model_name,
        timeout_seconds=settings.timeout_seconds,
        trust_env=settings.trust_env,
    )

    runner = InferenceRunner(
        client=client,
        data_dir=data_dir,
        output_dir=output_dir,
        temperature=args.temperature if args.temperature is not None else settings.temperature,
        classification_max_tokens=(
            args.classification_max_tokens
            if args.classification_max_tokens is not None
            else settings.classification_max_tokens
        ),
        reasoning_max_tokens=(
            args.reasoning_max_tokens
            if args.reasoning_max_tokens is not None
            else settings.reasoning_max_tokens
        ),
        max_attempts=args.max_attempts if args.max_attempts is not None else settings.max_attempts,
        shots=args.shots,
        seed=args.seed,
        num_workers=args.num_workers,
        num_prompt=args.num_prompt,
        prompt_ids=args.prompt_ids,
        label_source=args.label_source,
        num_items=args.num_items,
    )

    print("=" * 80)
    print("LLM INFERENCE PROJECT")
    print("=" * 80)
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Vendor: {settings.vendor_name}")
    print(f"Configured models: {list(settings.model_names)}")
    print(f"Selected model: {settings.model_name}")
    print(f"Base URL: {settings.base_url}")
    print(f"Trust env proxies: {settings.trust_env}")
    print(f"Tasks: {[task.task_id for task in tasks]}")
    print(f"Shots: {args.shots}")
    print(f"Seed: {args.seed}")
    print(f"Num workers: {args.num_workers}")
    print(f"Num prompt variants: {args.num_prompt}")
    print(f"Prompt ids override: {args.prompt_ids}")
    print(f"Label source: {args.label_source}")
    print(f"Max attempts: {args.max_attempts if args.max_attempts is not None else settings.max_attempts}")
    print(f"Data dir: {data_dir}")
    print(f"Output dir: {output_dir}")
    print("=" * 80)

    summary_path = runner.run(tasks)
    print(f"Run summary saved to: {summary_path}")


def resolve_path_arg(arg_value: Path | None, default_value: Path) -> Path:
    if arg_value is None:
        return default_value
    if arg_value.is_absolute():
        return arg_value
    from settings import PROJECT_ROOT

    return (PROJECT_ROOT / arg_value).resolve()


if __name__ == "__main__":
    main()
