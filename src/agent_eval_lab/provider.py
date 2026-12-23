"""One serial provider gateway, with persistent pre-call budget reservations.

No prompts, keys, or HTTP exception bodies enter the ledger. Reservations survive
crashes and unknown provider outcomes. All retries must pass through this gateway.
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import httpx
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict


class Message(BaseModel):
    model_config = ConfigDict(extra="allow")
    content: str | None


class Choice(BaseModel):
    model_config = ConfigDict(extra="allow")
    finish_reason: str
    message: Message


class ModelResponse(BaseModel):
    """Response fields used by the controlled user. Preserve other API fields."""

    model_config = ConfigDict(extra="allow")
    choices: list[Choice]
    usage: dict


class BudgetExceeded(RuntimeError):
    pass


class ProviderError(RuntimeError):
    pass


class DeepSeekGateway:
    def __init__(self, root: Path, ceiling: float = 5.0):
        if not 0 < ceiling <= 30:
            raise ValueError("Budget must be within the authorized CNY 30")
        load_dotenv(root / ".secrets/deepseek.env", override=False)
        key = os.environ.get("DEEPSEEK_API_KEY")
        if not key:
            raise ProviderError("DEEPSEEK_API_KEY is missing")
        self.client = httpx.Client(
            base_url="https://api.deepseek.com",
            timeout=90,
            headers={"Authorization": "Bearer " + key},
        )
        self.ledger = root / "artifacts/usage.jsonl"
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        self.ceiling = ceiling
        self.phase = "unspecified"

    def rows(self):
        return (
            [json.loads(line) for line in self.ledger.read_text().splitlines()]
            if self.ledger.exists()
            else []
        )

    def spent(self):
        # Each call starts with a durable reservation. Settle only on known usage.
        calls = {}
        for row in self.rows():
            calls[row["call_id"]] = row["charged_upper_cny"]
        return sum(calls.values())

    def record(self, row):
        with self.ledger.open("a") as f:
            f.write(json.dumps({"time_utc": datetime.now(timezone.utc).isoformat(), **row}) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def balance(self):
        try:
            response = self.client.get("/user/balance")
            if response.status_code != 200:
                raise ProviderError(f"Balance HTTP {response.status_code}")
            return response.json()
        except httpx.HTTPError:
            raise ProviderError("Balance request failed; details suppressed") from None

    def complete(self, *, model, messages, tools=None, tool_choice=None, **kwargs):
        if model != "deepseek/deepseek-flash":
            raise ProviderError("Only the priced, authorized pilot model is allowed")
        max_tokens = kwargs.get("max_tokens", 2048)
        if not 0 < max_tokens <= 2048:
            raise ValueError("Pilot output must be bounded at 2048 tokens")
        body = {
            "model": "deepseek-flash",
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0,
            "thinking": {"type": "disabled"},
        }
        if tools:
            body.update(tools=tools, tool_choice=tool_choice or "auto")
        if kwargs.get("response_format"):
            body["response_format"] = kwargs["response_format"]
        # UTF-8 bytes upper-bound normal text tokenization; 4096 covers framing.
        # Peak uncached rates deliberately overestimate off-peak/cached billing.
        reserve = (
            (len(json.dumps(body, ensure_ascii=False).encode()) + 4096) * 2 + max_tokens * 8
        ) / 1e6
        if self.spent() + reserve > self.ceiling:
            raise BudgetExceeded("Pilot budget guard: adjust scale before further calls")
        import uuid

        call_id = str(uuid.uuid4())
        base = {"call_id": call_id, "phase": self.phase, "charged_upper_cny": reserve}
        self.record({**base, "status": "reserved"})
        try:
            response = self.client.post("/chat/completions", json=body)
        except httpx.HTTPError:
            self.record({**base, "status": "unknown_transport_outcome"})
            raise ProviderError("Provider request failed; reservation retained") from None
        if response.status_code != 200:
            self.record({**base, "status": "http_error", "http_status": response.status_code})
            raise ProviderError(f"Provider HTTP {response.status_code}; reservation retained")
        data = response.json()
        usage = data.get("usage", {})
        if "prompt_tokens" not in usage or "completion_tokens" not in usage:
            raise ProviderError("Missing usage; reservation retained")
        peak_cost = (usage["prompt_tokens"] * 2 + usage["completion_tokens"] * 8) / 1e6
        self.record(
            {
                **base,
                "status": "completed",
                "usage": usage,
                "charged_upper_cny": peak_cost,
                "response_model": data.get("model"),
                "finish_reason": data["choices"][0].get("finish_reason"),
            }
        )
        return ModelResponse(**data)
