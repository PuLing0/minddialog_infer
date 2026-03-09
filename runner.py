from __future__ import annotations

import concurrent.futures
import json
from collections import deque
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
import threading
from typing import Any

from tqdm import tqdm

from llm_client import LLMClient
from loaders import InferenceRecord, collect_label_space, load_task_records, select_few_shot_examples
from metrics import compute_classification_metrics, compute_generation_metrics
from parsers import ClassificationParser, INVALID_LABEL, ReasoningParser
from prompts import PromptVariant, build_messages, build_reference_payload, select_prompt_variants
from tasks import TASKS, TaskDefinition


@dataclass
class TaskRunContext:
    task: TaskDefinition
    prompt_variant: PromptVariant
    requested: bool
    task_dir: Path | None
    test_records: list[InferenceRecord]
    few_shot_examples: list[InferenceRecord]
    label_space: list[str]
    reference_path: Path | None = None


@dataclass(frozen=True)
class InferenceJob:
    job_type: str
    task: TaskDefinition
    prompt_variant: PromptVariant
    record_index: int
    record: InferenceRecord
    label_space: tuple[str, ...]
    few_shot_examples: tuple[InferenceRecord, ...]
    dependency_key: tuple[str, str, str] | None = None

    @property
    def bucket_key(self) -> tuple[str, str]:
        return (self.prompt_variant.variant_id, self.task.task_id)

    @property
    def prediction_key(self) -> tuple[str, str, str]:
        return (self.prompt_variant.variant_id, self.task.task_id, self.record.record_id)

    @property
    def history_key(self) -> tuple[str, str, str, str]:
        return (
            self.prompt_variant.variant_id,
            self.task.task_id,
            self.record.record_id,
            self.job_type,
        )


@dataclass(frozen=True)
class PendingInferenceJob:
    job: InferenceJob
    attempt: int = 1


@dataclass
class JobResult:
    pending_job: PendingInferenceJob
    row: dict[str, Any]
    predicted_label: str | None = None

    @property
    def job(self) -> InferenceJob:
        return self.pending_job.job


class InferenceRunner:
    def __init__(
        self,
        client: LLMClient,
        data_dir: Path,
        output_dir: Path,
        temperature: float,
        classification_max_tokens: int,
        reasoning_max_tokens: int,
        max_attempts: int = 5,
        shots: int = 0,
        seed: int | None = None,
        num_workers: int = 8,
        label_source: str = "gold",
        num_items: int | None = None,
        num_prompt: int = 1,
        prompt_ids: list[str] | tuple[str, ...] | None = None,
    ):
        self.client = client
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.temperature = temperature
        self.classification_max_tokens = classification_max_tokens
        self.reasoning_max_tokens = reasoning_max_tokens
        self.max_attempts = max(1, max_attempts)
        self.shots = shots
        self.seed = seed
        self.num_workers = max(1, num_workers)
        self.label_source = label_source
        self.num_items = num_items
        self.num_prompt = num_prompt
        self.prompt_ids = tuple(prompt_ids or ())
        self.prediction_cache: dict[tuple[str, str, str], str] = {}
        self.cache_lock = threading.Lock()

    def run(self, tasks: list[TaskDefinition]) -> Path:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = self.output_dir / f"run_{timestamp}"
        run_dir.mkdir(parents=True, exist_ok=True)
        prompt_variants = select_prompt_variants(self.num_prompt, self.prompt_ids)
        prompt_dirs = {prompt_variant.variant_id: run_dir / prompt_variant.variant_id for prompt_variant in prompt_variants}
        for prompt_dir in prompt_dirs.values():
            prompt_dir.mkdir(parents=True, exist_ok=True)

        contexts = self._build_task_contexts(tasks, prompt_variants, prompt_dirs)
        requested_results = self._build_requested_results(contexts)
        ready_jobs, waiting_generation_jobs, total_jobs = self._build_jobs(contexts)

        model_config_path = run_dir / "model_config.json"
        with model_config_path.open("w", encoding="utf-8") as file:
            json.dump(
                {
                    "model": self._build_model_payload(),
                    "inference_config": self._build_inference_config_payload(),
                    "task_ids": [task.task_id for task in tasks],
                    "prompt_variants": [prompt_variant.to_payload() for prompt_variant in prompt_variants],
                },
                file,
                indent=2,
                ensure_ascii=False,
            )

        failed_requests_payload = self._execute_jobs(
            ready_jobs,
            waiting_generation_jobs,
            requested_results,
            contexts,
            total_jobs,
        )

        failed_requests_path = run_dir / "failed_requests.json"
        with failed_requests_path.open("w", encoding="utf-8") as file:
            json.dump(failed_requests_payload, file, indent=2, ensure_ascii=False)

        prompt_experiments = self._write_requested_outputs(
            tasks,
            prompt_variants,
            prompt_dirs,
            contexts,
            requested_results,
        )

        run_summary: dict[str, Any] = {
            "timestamp": timestamp,
            "shots": self.shots,
            "seed": self.seed,
            "num_workers": self.num_workers,
            "num_prompt": self.num_prompt,
            "prompt_ids": list(self.prompt_ids),
            "label_source": self.label_source,
            "data_dir": str(self.data_dir),
            "output_dir": str(run_dir),
            "model": self._build_model_payload(),
            "inference_config": self._build_inference_config_payload(),
            "model_config_file": str(model_config_path),
            "failed_requests_file": str(failed_requests_path),
            "failed_request_count": failed_requests_payload["num_failed_requests"],
            "prompt_variants": [prompt_variant.to_payload() for prompt_variant in prompt_variants],
            "prompt_experiments": prompt_experiments,
        }

        summary_path = run_dir / "run_summary.json"
        with summary_path.open("w", encoding="utf-8") as file:
            json.dump(run_summary, file, indent=2, ensure_ascii=False)
        return summary_path

    def _build_task_contexts(
        self,
        tasks: list[TaskDefinition],
        prompt_variants: list[PromptVariant],
        prompt_dirs: dict[str, Path],
    ) -> dict[tuple[str, str], TaskRunContext]:
        contexts: dict[tuple[str, str], TaskRunContext] = {}
        requested_task_ids = {task.task_id for task in tasks}

        for prompt_variant in prompt_variants:
            for task in tasks:
                task_dir = prompt_dirs[prompt_variant.variant_id] / task.task_id
                self._ensure_task_context(contexts, prompt_variant, task, requested=True, task_dir=task_dir)

                if task.mode == "generation" and self.label_source == "predicted" and task.label_source_task:
                    label_task = TASKS[task.label_source_task]
                    label_task_requested = label_task.task_id in requested_task_ids
                    label_task_dir = (
                        prompt_dirs[prompt_variant.variant_id] / label_task.task_id if label_task_requested else None
                    )
                    self._ensure_task_context(
                        contexts,
                        prompt_variant,
                        label_task,
                        requested=label_task_requested,
                        task_dir=label_task_dir,
                    )

        return contexts

    def _ensure_task_context(
        self,
        contexts: dict[tuple[str, str], TaskRunContext],
        prompt_variant: PromptVariant,
        task: TaskDefinition,
        requested: bool,
        task_dir: Path | None,
    ) -> TaskRunContext:
        context_key = (prompt_variant.variant_id, task.task_id)
        if context_key in contexts:
            context = contexts[context_key]
            if requested and not context.requested:
                context.requested = True
                context.task_dir = task_dir
                if task_dir is not None:
                    task_dir.mkdir(parents=True, exist_ok=True)
                    context.reference_path = self._write_reference_file(
                        task_dir,
                        task,
                        context.label_space,
                        context.few_shot_examples,
                        prompt_variant,
                    )
            return context

        test_records = load_task_records(task, self.data_dir, split="test")
        if self.num_items is not None and self.num_items > 0:
            test_records = test_records[: self.num_items]

        train_records = load_task_records(task, self.data_dir, split="train")
        few_shot_examples = select_few_shot_examples(train_records, self.shots, seed=self.seed)
        label_task = TASKS[task.label_source_task] if task.label_source_task else task
        label_space = list(label_task.label_space) if label_task.label_space else collect_label_space(label_task, self.data_dir)

        reference_path: Path | None = None
        if requested and task_dir is not None:
            task_dir.mkdir(parents=True, exist_ok=True)
            reference_path = self._write_reference_file(task_dir, task, label_space, few_shot_examples, prompt_variant)

        context = TaskRunContext(
            task=task,
            prompt_variant=prompt_variant,
            requested=requested,
            task_dir=task_dir if requested else None,
            test_records=test_records,
            few_shot_examples=few_shot_examples,
            label_space=label_space,
            reference_path=reference_path,
        )
        contexts[context_key] = context
        return context

    def _build_requested_results(
        self,
        contexts: dict[tuple[str, str], TaskRunContext],
    ) -> dict[tuple[str, str], list[dict[str, Any] | None]]:
        return {
            context_key: [None] * len(context.test_records)
            for context_key, context in contexts.items()
            if context.requested
        }

    def _build_jobs(
        self,
        contexts: dict[tuple[str, str], TaskRunContext],
    ) -> tuple[list[InferenceJob], dict[tuple[str, str, str], list[InferenceJob]], int]:
        ready_jobs: list[InferenceJob] = []
        waiting_generation_jobs: dict[tuple[str, str, str], list[InferenceJob]] = {}
        total_jobs = 0

        for context in contexts.values():
            if context.task.mode == "classification":
                for index, record in enumerate(context.test_records):
                    ready_jobs.append(self._build_job("classification", context, index, record))
                    total_jobs += 1
                continue

            if not context.requested:
                continue

            for index, record in enumerate(context.test_records):
                dependency_key: tuple[str, str, str] | None = None
                if self.label_source == "predicted" and context.task.label_source_task:
                    dependency_key = (
                        context.prompt_variant.variant_id,
                        context.task.label_source_task,
                        record.record_id,
                    )
                    waiting_generation_jobs.setdefault(dependency_key, []).append(
                        self._build_job("generation", context, index, record, dependency_key)
                    )
                else:
                    ready_jobs.append(self._build_job("generation", context, index, record))
                total_jobs += 1

        ready_jobs = self._sort_jobs(ready_jobs)
        for dependency_key, jobs in list(waiting_generation_jobs.items()):
            waiting_generation_jobs[dependency_key] = self._sort_jobs(jobs)

        return ready_jobs, waiting_generation_jobs, total_jobs

    def _build_job(
        self,
        job_type: str,
        context: TaskRunContext,
        record_index: int,
        record: InferenceRecord,
        dependency_key: tuple[str, str, str] | None = None,
    ) -> InferenceJob:
        return InferenceJob(
            job_type=job_type,
            task=context.task,
            prompt_variant=context.prompt_variant,
            record_index=record_index,
            record=record,
            label_space=tuple(context.label_space),
            few_shot_examples=tuple(context.few_shot_examples),
            dependency_key=dependency_key,
        )

    def _sort_jobs(self, jobs: list[InferenceJob]) -> list[InferenceJob]:
        return sorted(
            jobs,
            key=lambda job: (
                -self._estimate_record_size(job.record),
                job.prompt_variant.variant_id,
                job.task.task_id,
                job.record_index,
            ),
        )

    def _estimate_record_size(self, record: InferenceRecord) -> int:
        if record.dialogue_turns:
            total_text_length = sum(len(turn.text or "") for turn in record.dialogue_turns)
            return total_text_length + len(record.dialogue_turns) * 100
        return len(record.context_text or "") + len(record.target_text or "")

    def _execute_jobs(
        self,
        ready_jobs: list[InferenceJob],
        waiting_generation_jobs: dict[tuple[str, str, str], list[InferenceJob]],
        requested_results: dict[tuple[str, str], list[dict[str, Any] | None]],
        contexts: dict[tuple[str, str], TaskRunContext],
        total_jobs: int,
    ) -> dict[str, Any]:
        if total_jobs <= 0:
            return {
                "num_failed_requests": 0,
                "max_attempts": self.max_attempts,
                "failed_requests": [],
            }

        finalized_rows_by_history_key: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        attempt_histories: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
        request_queue: deque[PendingInferenceJob] = deque(PendingInferenceJob(job=job) for job in ready_jobs)

        def submit_next(
            executor: concurrent.futures.ThreadPoolExecutor,
            active_futures: dict[concurrent.futures.Future[JobResult], PendingInferenceJob],
        ) -> None:
            while request_queue and len(active_futures) < self.num_workers:
                pending_job = request_queue.popleft()
                future = executor.submit(self._execute_job, pending_job)
                active_futures[future] = pending_job

        active_futures: dict[concurrent.futures.Future[JobResult], PendingInferenceJob] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            submit_next(executor, active_futures)

            with tqdm(total=total_jobs, desc="global inference", unit="job") as progress_bar:
                while active_futures:
                    done, _ = concurrent.futures.wait(
                        active_futures,
                        return_when=concurrent.futures.FIRST_COMPLETED,
                    )
                    for future in done:
                        pending_job = active_futures.pop(future)
                        result = future.result()
                        history_key = result.job.history_key
                        attempt_histories.setdefault(history_key, []).append(
                            {
                                "attempt": result.row["attempt_count"],
                                "raw_response": result.row.get("raw_response", ""),
                                "error": result.row.get("error", ""),
                                "predicted_label": result.row.get("predicted_label"),
                                "generated_reasoning": result.row.get("generated_reasoning"),
                                "label_used": result.row.get("label_used"),
                            }
                        )

                        if self._should_retry(result.row, pending_job.attempt):
                            request_queue.append(replace(pending_job, attempt=pending_job.attempt + 1))
                        else:
                            finalized_rows_by_history_key[history_key] = result.row
                            self._store_job_result(result, requested_results)

                            if result.job.job_type == "classification":
                                dependent_jobs = waiting_generation_jobs.pop(result.job.prediction_key, [])
                                for dependent_job in dependent_jobs:
                                    request_queue.append(PendingInferenceJob(job=dependent_job))

                            progress_bar.update(1)
                            progress_bar.set_postfix_str(
                                f"{result.job.prompt_variant.variant_id}:{result.job.task.task_id}:{result.job.record_index + 1}",
                                refresh=False,
                            )

                    submit_next(executor, active_futures)

        if waiting_generation_jobs:
            unresolved = sorted(
                f"{prompt_id}/{task_id}/{record_id}"
                for prompt_id, task_id, record_id in waiting_generation_jobs
            )
            raise RuntimeError(f"Unresolved generation dependencies remain: {unresolved[:5]}")

        failed_requests = []
        for history_key, row in finalized_rows_by_history_key.items():
            if not row.get("retry_exhausted"):
                continue
            context_key = row["prompt_id"], row["task_id"]
            failed_requests.append(
                self._build_failed_request_payload(
                    row=row,
                    attempt_history=attempt_histories.get(history_key, []),
                    requested_task=contexts[context_key].requested if context_key in contexts else False,
                )
            )

        return {
            "num_failed_requests": len(failed_requests),
            "max_attempts": self.max_attempts,
            "failed_requests": failed_requests,
        }

    def _execute_job(self, pending_job: PendingInferenceJob) -> JobResult:
        if pending_job.job.job_type == "classification":
            return self._execute_classification_job(pending_job)
        return self._execute_generation_job(pending_job)

    def _execute_classification_job(self, pending_job: PendingInferenceJob) -> JobResult:
        job = pending_job.job
        parser = ClassificationParser(list(job.label_space))
        raw_response = ""
        error = ""
        try:
            messages = build_messages(
                job.task,
                job.record,
                list(job.label_space),
                list(job.few_shot_examples),
                job.prompt_variant,
            )
            raw_response = self.client.chat(
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.classification_max_tokens,
            )
            predicted_label = parser.parse(raw_response)
            if predicted_label == INVALID_LABEL:
                error = "Failed to parse model response into a valid label."
        except Exception as exc:  # pragma: no cover - runtime/network path
            predicted_label = INVALID_LABEL
            error = str(exc)

        row = {
            "task_id": job.task.task_id,
            "job_type": job.job_type,
            "prompt_id": job.prompt_variant.variant_id,
            "prompt_name": job.prompt_variant.display_name,
            "record_id": job.record.record_id,
            "source_file": job.record.source_file,
            "prompt_type": job.task.prompt_type,
            "gold_label": job.record.gold_label,
            "predicted_label": predicted_label,
            "is_correct": predicted_label == job.record.gold_label,
            "raw_response": raw_response,
            "error": error,
            "attempt_count": pending_job.attempt,
            "max_attempts": self.max_attempts,
            "retry_exhausted": predicted_label == INVALID_LABEL and pending_job.attempt >= self.max_attempts,
        }
        return JobResult(pending_job=pending_job, row=row, predicted_label=predicted_label)

    def _execute_generation_job(self, pending_job: PendingInferenceJob) -> JobResult:
        job = pending_job.job
        parser = ReasoningParser()
        label_used = self._resolve_label_for_generation(job)
        raw_response = ""
        error = ""
        try:
            messages = build_messages(
                job.task,
                job.record,
                list(job.label_space),
                list(job.few_shot_examples),
                job.prompt_variant,
                selected_label=label_used,
            )
            raw_response = self.client.chat(
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.reasoning_max_tokens,
            )
            generated_reasoning = parser.parse(raw_response)
            if not generated_reasoning:
                error = "Failed to parse a non-empty reasoning response."
        except Exception as exc:  # pragma: no cover - runtime/network path
            generated_reasoning = ""
            error = str(exc)

        row = {
            "task_id": job.task.task_id,
            "job_type": job.job_type,
            "prompt_id": job.prompt_variant.variant_id,
            "prompt_name": job.prompt_variant.display_name,
            "record_id": job.record.record_id,
            "source_file": job.record.source_file,
            "prompt_type": job.task.prompt_type,
            "gold_label": job.record.gold_label,
            "label_used": label_used,
            "reference_reasoning": job.record.gold_reasoning,
            "generated_reasoning": generated_reasoning,
            "raw_response": raw_response,
            "error": error,
            "attempt_count": pending_job.attempt,
            "max_attempts": self.max_attempts,
            "retry_exhausted": (not generated_reasoning) and pending_job.attempt >= self.max_attempts,
        }
        return JobResult(pending_job=pending_job, row=row)

    def _should_retry(self, row: dict[str, Any], attempt: int) -> bool:
        if row.get("job_type") == "classification":
            return row.get("predicted_label") == INVALID_LABEL and attempt < self.max_attempts
        return not row.get("generated_reasoning") and attempt < self.max_attempts

    def _resolve_label_for_generation(self, job: InferenceJob) -> str:
        if self.label_source == "gold" or not job.task.label_source_task:
            return job.record.gold_label or ""
        if job.dependency_key is None:
            return INVALID_LABEL
        with self.cache_lock:
            return self.prediction_cache.get(job.dependency_key, INVALID_LABEL)

    def _store_job_result(
        self,
        result: JobResult,
        requested_results: dict[tuple[str, str], list[dict[str, Any] | None]],
    ) -> None:
        if result.predicted_label is not None:
            with self.cache_lock:
                self.prediction_cache[result.job.prediction_key] = result.predicted_label

        bucket_key = result.job.bucket_key
        if bucket_key not in requested_results:
            return
        requested_results[bucket_key][result.job.record_index] = result.row

    def _build_failed_request_payload(
        self,
        row: dict[str, Any],
        attempt_history: list[dict[str, Any]],
        requested_task: bool,
    ) -> dict[str, Any]:
        return {
            "job_type": row["job_type"],
            "prompt_id": row["prompt_id"],
            "prompt_name": row["prompt_name"],
            "task_id": row["task_id"],
            "record_id": row["record_id"],
            "source_file": row["source_file"],
            "requested_task": requested_task,
            "gold_label": row.get("gold_label"),
            "predicted_label": row.get("predicted_label"),
            "label_used": row.get("label_used"),
            "generated_reasoning": row.get("generated_reasoning"),
            "attempt_count": row["attempt_count"],
            "max_attempts": row["max_attempts"],
            "failure_count": len(attempt_history),
            "final_raw_response": row.get("raw_response", ""),
            "final_error": row.get("error", ""),
            "attempt_history": attempt_history,
        }

    def _write_requested_outputs(
        self,
        tasks: list[TaskDefinition],
        prompt_variants: list[PromptVariant],
        prompt_dirs: dict[str, Path],
        contexts: dict[tuple[str, str], TaskRunContext],
        requested_results: dict[tuple[str, str], list[dict[str, Any] | None]],
    ) -> dict[str, Any]:
        prompt_experiments: dict[str, Any] = {}

        for prompt_variant in prompt_variants:
            prompt_dir = prompt_dirs[prompt_variant.variant_id]
            prompt_rows = []
            prompt_summary: dict[str, Any] = {
                "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
                "prompt_variant": prompt_variant.to_payload(),
                "shots": self.shots,
                "seed": self.seed,
                "num_workers": self.num_workers,
                "num_prompt": self.num_prompt,
                "prompt_ids": list(self.prompt_ids),
                "label_source": self.label_source,
                "data_dir": str(self.data_dir),
                "output_dir": str(prompt_dir),
                "model": self._build_model_payload(),
                "inference_config": self._build_inference_config_payload(),
                "tasks": {},
            }

            for task in tasks:
                context_key = (prompt_variant.variant_id, task.task_id)
                context = contexts[context_key]
                rows = [row for row in requested_results[context_key] if row is not None]
                prompt_rows.extend(rows)
                task_summary = self._write_task_outputs(context, rows)
                prompt_summary["tasks"][task.task_id] = task_summary

            prompt_summary["failed_request_count"] = sum(1 for row in prompt_rows if row.get("retry_exhausted"))
            prompt_summary_path = prompt_dir / "run_summary.json"
            with prompt_summary_path.open("w", encoding="utf-8") as file:
                json.dump(prompt_summary, file, indent=2, ensure_ascii=False)

            prompt_experiments[prompt_variant.variant_id] = {
                "prompt_variant": prompt_variant.to_payload(),
                "run_summary_file": str(prompt_summary_path),
                "failed_request_count": prompt_summary["failed_request_count"],
                "tasks": prompt_summary["tasks"],
            }

        return prompt_experiments

    def _write_task_outputs(
        self,
        context: TaskRunContext,
        rows: list[dict[str, Any]],
    ) -> dict[str, Any]:
        if context.task_dir is None:
            raise RuntimeError(f"Missing task output directory for requested task: {context.task.task_id}")

        predictions_path = context.task_dir / "predictions.jsonl"
        with predictions_path.open("w", encoding="utf-8") as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")

        if context.task.mode == "classification":
            metrics = compute_classification_metrics(rows)
        else:
            metrics = compute_generation_metrics(rows)

        task_summary = {
            "task_id": context.task.task_id,
            "display_name": context.task.display_name,
            "mode": context.task.mode,
            "prompt_type": context.task.prompt_type,
            "prompt_variant": context.prompt_variant.to_payload(),
            "shots": self.shots,
            "seed": self.seed,
            "num_workers": self.num_workers,
            "num_items": len(rows),
            "failed_request_count": sum(1 for row in rows if row.get("retry_exhausted")),
            "model": self._build_model_payload(),
            "inference_config": self._build_inference_config_payload(),
            "metrics": metrics,
            "predictions_file": str(predictions_path),
            "reference_file": str(context.reference_path) if context.reference_path else None,
        }

        summary_path = context.task_dir / "summary.json"
        with summary_path.open("w", encoding="utf-8") as file:
            json.dump(task_summary, file, indent=2, ensure_ascii=False)
        return task_summary

    def _build_model_payload(self) -> dict[str, Any]:
        return {
            "model_name": self.client.model_name,
            "base_url": self.client.base_url,
            "timeout_seconds": self.client.timeout_seconds,
            "api_key_configured": self.client.api_key_configured,
        }

    def _build_inference_config_payload(self) -> dict[str, Any]:
        return {
            "temperature": self.temperature,
            "classification_max_tokens": self.classification_max_tokens,
            "reasoning_max_tokens": self.reasoning_max_tokens,
            "max_attempts": self.max_attempts,
            "shots": self.shots,
            "seed": self.seed,
            "num_workers": self.num_workers,
            "num_prompt": self.num_prompt,
            "prompt_ids": list(self.prompt_ids),
            "label_source": self.label_source,
            "num_items": self.num_items,
        }

    def _write_reference_file(
        self,
        task_dir: Path,
        task: TaskDefinition,
        label_space: list[str],
        few_shot_examples: list[InferenceRecord],
        prompt_variant: PromptVariant,
    ) -> Path | None:
        if self.shots <= 0 or not few_shot_examples:
            return None

        reference_payload = build_reference_payload(task, label_space, few_shot_examples, prompt_variant)
        reference_payload.update(
            {
                "task_id": task.task_id,
                "display_name": task.display_name,
                "shots": self.shots,
                "seed": self.seed,
                "num_prompt": self.num_prompt,
                "prompt_ids": list(self.prompt_ids),
                "model": self._build_model_payload(),
                "inference_config": self._build_inference_config_payload(),
            }
        )

        reference_path = task_dir / "ref.json"
        with reference_path.open("w", encoding="utf-8") as file:
            json.dump(reference_payload, file, indent=2, ensure_ascii=False)
        return reference_path
