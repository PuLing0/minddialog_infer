from __future__ import annotations

import difflib
import re


INVALID_LABEL = "__INVALID_LABEL__"


def normalize_text(text: str) -> str:
    cleaned = text.strip().strip('"').strip("'")
    cleaned = cleaned.replace("`", "")
    cleaned = re.sub(r"^label\s*:\s*", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def normalized_key(text: str) -> str:
    lowered = normalize_text(text).lower()
    return re.sub(r"[^a-z0-9]+", " ", lowered).strip()


class ClassificationParser:
    def __init__(self, valid_labels: list[str]):
        self.valid_labels = valid_labels
        self.valid_label_map = {normalized_key(label): label for label in valid_labels}

    def parse(self, response_text: str) -> str:
        if not response_text:
            return INVALID_LABEL

        text = normalize_text(response_text)
        first_line = next((line.strip() for line in text.splitlines() if line.strip()), text)
        normalized = normalized_key(first_line)

        if normalized in self.valid_label_map:
            return self.valid_label_map[normalized]

        for label in self.valid_labels:
            label_key = normalized_key(label)
            if label_key and label_key in normalized:
                return label

        close_matches = difflib.get_close_matches(
            normalized,
            list(self.valid_label_map.keys()),
            n=1,
            cutoff=0.6,
        )
        if close_matches:
            return self.valid_label_map[close_matches[0]]

        return INVALID_LABEL


class ReasoningParser:
    def parse(self, response_text: str) -> str:
        if not response_text:
            return ""

        text = normalize_text(response_text)
        text = re.sub(r"^reasoning\s*:\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"^explanation\s*:\s*", "", text, flags=re.IGNORECASE)
        return text.strip()

