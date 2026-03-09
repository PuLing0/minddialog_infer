from __future__ import annotations


class LLMClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model_name: str,
        timeout_seconds: int = 120,
        trust_env: bool = False,
    ):
        try:
            from openai import DefaultHttpxClient, OpenAI
        except ImportError as exc:  # pragma: no cover - environment dependency path
            raise ImportError(
                "The 'openai' package is required. Install dependencies with: pip install -r infer/requirements.txt"
            ) from exc

        self.base_url = base_url
        self.model_name = model_name
        self.timeout_seconds = timeout_seconds
        self.trust_env = trust_env
        self.api_key_configured = bool(api_key and api_key != "your-api-key-here")
        self.client = OpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=timeout_seconds,
            http_client=DefaultHttpxClient(trust_env=trust_env),
        )

    def chat(self, messages: list[dict[str, str]], temperature: float, max_tokens: int) -> str:
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        message = response.choices[0].message
        return message.content or ""
