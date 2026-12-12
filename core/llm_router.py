import os
import json
import time
from typing import Type, TypeVar
from dotenv import load_dotenv
from google import genai
from google.genai import types
from openai import OpenAI
from pydantic import BaseModel

load_dotenv()

T = TypeVar("T", bound=BaseModel)


class DualModelRouter:
    """
    Multi-Model Ensemble Router:
    - Primary: Gemini (gemini-3.1-flash-lite)
    - Secondary: OpenRouter (openrouter/free) — logs exact resolved model ID from API response
    - Graceful degradation: If one model fails/times out, returns single-model result flagged for human verification
    """

    def __init__(self) -> None:
        self.gemini_model = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
        self.openrouter_model = os.getenv("OPENROUTER_MODEL", "openrouter/free")

        raw_keys = [
            os.getenv("GOOGLE_API_KEY"),
            os.getenv("GOOGLE_API_KEY_2"),
            os.getenv("GOOGLE_API_KEY_3"),
            os.getenv("GOOGLE_API_KEY_4"),
            os.getenv("GOOGLE_API_KEY_5"),
        ]
        self.gemini_keys = [k.strip() for k in raw_keys if k and k.strip()]
        self._key_idx = 0

        or_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        self.or_client = (
            OpenAI(base_url="https://openrouter.ai/api/v1", api_key=or_key, timeout=25.0)
            if or_key
            else None
        )

    def _next_gemini_client(self) -> genai.Client:
        if not self.gemini_keys:
            raise RuntimeError("No GOOGLE_API_KEY* found in .env")
        key = self.gemini_keys[self._key_idx % len(self.gemini_keys)]
        self._key_idx += 1
        return genai.Client(api_key=key)

    def ask_gemini(self, prompt: str, system: str = "", json_mode: bool = False) -> str:
        last_err = None
        for _ in range(max(1, len(self.gemini_keys))):
            try:
                client = self._next_gemini_client()
                config = types.GenerateContentConfig(
                    system_instruction=system or None,
                    temperature=0.1,
                    response_mime_type="application/json" if json_mode else "text/plain",
                )
                resp = client.models.generate_content(
                    model=self.gemini_model,
                    contents=prompt,
                    config=config,
                )
                return (resp.text or "").strip()
            except Exception as exc:
                last_err = exc
                time.sleep(0.35)
        raise RuntimeError(f"All Gemini keys failed: {last_err}")

    def ask_openrouter_with_meta(
        self, prompt: str, system: str = "", json_mode: bool = False
    ) -> tuple[str, str]:
        if not self.or_client:
            raise RuntimeError("OPENROUTER_API_KEY missing in .env")
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        if json_mode:
            prompt = prompt + "\n\nReturn ONLY valid JSON with no markdown fences."
        messages.append({"role": "user", "content": prompt})

        resp = self.or_client.chat.completions.create(
            model=self.openrouter_model,
            messages=messages,
            temperature=0.1,
        )
        resolved_model = getattr(resp, "model", None) or self.openrouter_model
        text = (resp.choices[0].message.content or "").strip()
        if text.startswith("```"):
            text = text.strip("`").replace("json\n", "", 1).strip()
        return text, str(resolved_model)

    def ask_openrouter(self, prompt: str, system: str = "", json_mode: bool = False) -> str:
        text, _ = self.ask_openrouter_with_meta(prompt, system=system, json_mode=json_mode)
        return text

    def ensemble_structured(
        self, prompt: str, system: str, schema: Type[T]
    ) -> tuple[T | None, T | None, dict]:
        """Runs both models independently and parses into the same Pydantic schema."""
        schema_hint = json.dumps(schema.model_json_schema(), indent=2)
        full_prompt = f"{prompt}\n\nRequired JSON Schema:\n{schema_hint}"

        gemini_obj, or_obj = None, None
        status = {
            "gemini": "ok",
            "gemini_model": self.gemini_model,
            "openrouter": "ok",
            "openrouter_model": self.openrouter_model,
        }

        try:
            raw_g = self.ask_gemini(full_prompt, system=system, json_mode=True)
            gemini_obj = schema.model_validate_json(raw_g)
        except Exception as e:
            status["gemini"] = f"degraded ({type(e).__name__})"

        try:
            raw_o, resolved_or = self.ask_openrouter_with_meta(
                full_prompt, system=system, json_mode=True
            )
            status["openrouter_model"] = resolved_or
            or_obj = schema.model_validate_json(raw_o)
        except Exception as e:
            status["openrouter"] = f"degraded ({type(e).__name__})"

        return gemini_obj, or_obj, status