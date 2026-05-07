import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv


@dataclass(frozen=True)
class LLMSettings:
    api_key: str = ""
    model_name: str = ""
    base_url: str = ""
    timeout_seconds: int = 30

    @classmethod
    def from_env(cls) -> "LLMSettings":
        load_dotenv()
        return cls(
            api_key=os.getenv("API_KEY", ""),
            model_name=os.getenv("MODEL_NAME", ""),
            base_url=os.getenv("BASE_URL", ""),
            timeout_seconds=int(os.getenv("LLM_TIMEOUT_SECONDS", "30")),
        )

    def with_overrides(
        self,
        *,
        api_key: str | None = None,
        model_name: str | None = None,
        base_url: str | None = None,
    ) -> "LLMSettings":
        return LLMSettings(
            api_key=api_key if api_key is not None else self.api_key,
            model_name=model_name if model_name is not None else self.model_name,
            base_url=base_url if base_url is not None else self.base_url,
            timeout_seconds=self.timeout_seconds,
        )


