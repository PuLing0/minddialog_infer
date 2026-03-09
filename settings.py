from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - environment dependency path
    def load_dotenv(*_args, **_kwargs):
        return False


PROJECT_ROOT = Path(__file__).resolve().parent
ENV_FILE = PROJECT_ROOT / ".env"
load_dotenv(ENV_FILE)
DEFAULT_VENDOR = "tuzi"
SUPPORTED_VENDORS = ("guiji", "tuzi")


@dataclass(frozen=True)
class Settings:
    vendor_name: str
    base_url: str
    api_key: str
    model_name: str
    model_names: tuple[str, ...]
    trust_env: bool
    temperature: float
    classification_max_tokens: int
    reasoning_max_tokens: int
    max_attempts: int
    timeout_seconds: int
    default_data_dir: Path
    default_output_dir: Path


def load_settings(
    vendor_name: str | None = None,
    model_name_override: str | None = None,
) -> Settings:
    default_data_dir = _resolve_project_path(os.getenv("DEFAULT_DATA_DIR", "../final_data"))
    default_output_dir = _resolve_project_path(os.getenv("DEFAULT_OUTPUT_DIR", "./results"))
    resolved_vendor = _resolve_vendor_name(vendor_name)
    env_prefix = resolved_vendor.upper()
    model_names = _load_vendor_model_names(env_prefix)
    selected_model_name = (model_name_override or "").strip() or model_names[0]

    return Settings(
        vendor_name=resolved_vendor,
        base_url=_load_vendor_value(env_prefix, "BASE_URL", "http://localhost:8000/v1"),
        api_key=_load_vendor_value(env_prefix, "API_KEY", "your-api-key-here"),
        model_name=selected_model_name,
        model_names=model_names,
        trust_env=_parse_bool_env(os.getenv("LLM_TRUST_ENV"), default=False),
        temperature=float(os.getenv("LLM_TEMPERATURE", "0.1")),
        classification_max_tokens=int(os.getenv("LLM_CLASSIFICATION_MAX_TOKENS", "32")),
        reasoning_max_tokens=int(os.getenv("LLM_REASONING_MAX_TOKENS", "192")),
        max_attempts=int(os.getenv("LLM_MAX_ATTEMPTS", "5")),
        timeout_seconds=int(os.getenv("LLM_TIMEOUT_SECONDS", "120")),
        default_data_dir=default_data_dir,
        default_output_dir=default_output_dir,
    )


def _resolve_vendor_name(vendor_name: str | None) -> str:
    if vendor_name:
        normalized = vendor_name.strip().lower()
        if normalized not in SUPPORTED_VENDORS:
            raise ValueError(f"Unsupported vendor: {vendor_name}. Expected one of {SUPPORTED_VENDORS}.")
        return normalized

    for candidate in (DEFAULT_VENDOR, *SUPPORTED_VENDORS):
        env_prefix = candidate.upper()
        if _has_vendor_config(env_prefix):
            return candidate
    return DEFAULT_VENDOR


def _has_vendor_config(env_prefix: str) -> bool:
    return bool(_load_vendor_model_names(env_prefix))


def _load_vendor_model_names(env_prefix: str) -> tuple[str, ...]:
    for key in (f"{env_prefix}_MODELS", f"{env_prefix}_MODEL"):
        env_value = os.getenv(key)
        if env_value and not _looks_like_incomplete_list(env_value):
            parsed = _parse_model_names(env_value)
            if parsed:
                return parsed

    for key in (f"{env_prefix}_MODELS", f"{env_prefix}_MODEL"):
        file_value = _read_env_value_from_file(key)
        parsed = _parse_model_names(file_value)
        if parsed:
            return parsed

    fallback = _load_legacy_model_names()
    if fallback:
        return fallback
    return ("your-model-name-here",)


def _load_legacy_model_names() -> tuple[str, ...]:
    for key in ("LLM_MODELS", "LLM_MODEL"):
        env_value = os.getenv(key)
        if env_value and not _looks_like_incomplete_list(env_value):
            parsed = _parse_model_names(env_value)
            if parsed:
                return parsed

    for key in ("LLM_MODELS", "LLM_MODEL"):
        file_value = _read_env_value_from_file(key)
        parsed = _parse_model_names(file_value)
        if parsed:
            return parsed

    return ()


def _load_vendor_value(env_prefix: str, suffix: str, default: str) -> str:
    key = f"{env_prefix}_{suffix}"
    env_value = os.getenv(key)
    if env_value:
        return env_value

    file_value = _read_env_value_from_file(key)
    if file_value:
        return file_value.strip()

    legacy_key = f"LLM_{suffix}"
    legacy_env_value = os.getenv(legacy_key)
    if legacy_env_value:
        return legacy_env_value

    legacy_file_value = _read_env_value_from_file(legacy_key)
    if legacy_file_value:
        return legacy_file_value.strip()

    return default


def _parse_model_names(raw_value: str | None) -> tuple[str, ...]:
    if raw_value is None:
        return ()

    text = raw_value.strip()
    if not text:
        return ()

    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]

    parts = re.split(r"[\n,]+", text)
    model_names = []
    for part in parts:
        candidate = part.strip().strip('"').strip("'")
        if not candidate:
            continue
        model_names.append(candidate)

    deduplicated: list[str] = []
    seen: set[str] = set()
    for model_name in model_names:
        if model_name not in seen:
            deduplicated.append(model_name)
            seen.add(model_name)
    return tuple(deduplicated)


def _looks_like_incomplete_list(raw_value: str) -> bool:
    text = raw_value.strip()
    return text.startswith("[") and not text.endswith("]")


def _read_env_value_from_file(key: str) -> str | None:
    if not ENV_FILE.exists():
        return None

    lines = ENV_FILE.read_text(encoding="utf-8").splitlines()
    prefix = f"{key}="

    for index, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if not line.startswith(prefix):
            continue

        value = line.split("=", 1)[1].strip()
        if value.startswith("["):
            collected = [value]
            balance = value.count("[") - value.count("]")
            next_index = index + 1
            while balance > 0 and next_index < len(lines):
                next_line = lines[next_index].strip()
                collected.append(next_line)
                balance += next_line.count("[") - next_line.count("]")
                next_index += 1
            return "\n".join(collected)
        return value
    return None


def _parse_bool_env(raw_value: str | None, default: bool) -> bool:
    if raw_value is None:
        return default

    normalized = raw_value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    return default


def _resolve_project_path(raw_value: str) -> Path:
    path = Path(raw_value)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()
