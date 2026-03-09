from __future__ import annotations

from statistics import mean
from typing import Any

try:
    from sklearn.metrics import f1_score
except ImportError:  # pragma: no cover - optional dependency at runtime
    f1_score = None

try:
    from rouge_score import rouge_scorer
except ImportError:  # pragma: no cover - optional dependency at runtime
    rouge_scorer = None

try:
    from bert_score import score as bertscore_score
except ImportError:  # pragma: no cover - optional dependency at runtime
    bertscore_score = None


def compute_classification_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    valid_rows = [row for row in rows if row.get("gold_label")]
    if not valid_rows:
        return {"num_samples": 0, "accuracy": None, "macro_f1": None, "per_label": {}}

    correct = sum(1 for row in valid_rows if row.get("is_correct"))
    gold_labels = [row["gold_label"] for row in valid_rows]
    predicted_labels = [row.get("predicted_label", "") for row in valid_rows]

    per_label: dict[str, dict[str, int | float]] = {}
    for row in valid_rows:
        label = row["gold_label"]
        stats = per_label.setdefault(label, {"total": 0, "correct": 0})
        stats["total"] += 1
        if row.get("is_correct"):
            stats["correct"] += 1

    for stats in per_label.values():
        stats["accuracy"] = round(stats["correct"] / stats["total"], 4) if stats["total"] else None

    macro_f1 = _compute_macro_f1(gold_labels, predicted_labels)

    return {
        "num_samples": len(valid_rows),
        "correct": correct,
        "accuracy": round(correct / len(valid_rows), 4),
        "macro_f1": macro_f1,
        "per_label": per_label,
    }


def compute_generation_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    valid_rows = [row for row in rows if row.get("reference_reasoning") is not None]
    if not valid_rows:
        return {"num_samples": 0}

    predictions = [row.get("generated_reasoning", "") for row in valid_rows]
    references = [row.get("reference_reasoning", "") for row in valid_rows]
    exact_match = sum(1 for pred, ref in zip(predictions, references) if pred.strip() == ref.strip())

    metrics: dict[str, Any] = {
        "num_samples": len(valid_rows),
        "exact_match_rate": round(exact_match / len(valid_rows), 4),
        "avg_prediction_words": round(mean(_word_count(text) for text in predictions), 2),
        "avg_reference_words": round(mean(_word_count(text) for text in references), 2),
    }

    label_rows = [row for row in valid_rows if row.get("gold_label") and row.get("label_used")]
    if label_rows:
        label_correct = sum(1 for row in label_rows if row["label_used"] == row["gold_label"])
        metrics["label_accuracy"] = round(label_correct / len(label_rows), 4)

    metrics["rougeL_f1"] = _compute_rouge_l_f1(predictions, references)
    metrics["bertscore_f1"] = _compute_bertscore_f1(predictions, references)

    return metrics


def _word_count(text: str) -> int:
    return len(text.split())


def _compute_macro_f1(gold_labels: list[str], predicted_labels: list[str]) -> float | None:
    if f1_score is None:
        return None
    return round(f1_score(gold_labels, predicted_labels, average="macro", zero_division=0), 4)


def _compute_rouge_l_f1(predictions: list[str], references: list[str]) -> float | None:
    if rouge_scorer is None:
        return None

    try:
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        rouge_scores = []
        for pred, ref in zip(predictions, references):
            rouge_scores.append(scorer.score(ref, pred)["rougeL"].fmeasure)
        return round(mean(rouge_scores), 4)
    except Exception:  # pragma: no cover - runtime/model resource path
        return None


def _compute_bertscore_f1(predictions: list[str], references: list[str]) -> float | None:
    if bertscore_score is None:
        return None

    try:
        precision, recall, f1 = bertscore_score(
            predictions,
            references,
            model_type="bert-base-multilingual-cased",
            verbose=False,
            batch_size=16,
        )
    except Exception:  # pragma: no cover - runtime/model resource path
        return None
    return round(float(f1.mean().item()), 4)
