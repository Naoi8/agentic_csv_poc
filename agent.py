"""Core goal-oriented agent loop, written from scratch (no agent framework).

Loop: Goal -> Planner (LLM) -> Tool Selection -> Action -> Observation
      -> Evaluation -> (Feedback to LLM) -> ... -> FINAL_ANSWER
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from typing import Any

from dotenv import load_dotenv
import openai
from openai import OpenAI

import tools

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DEFAULT_MODEL = "deepseek-chat"

_TRANSIENT_ERRORS = (
    openai.RateLimitError,
    openai.APIConnectionError,
    openai.APITimeoutError,
    openai.InternalServerError,
)

EMPTY_CONTENT_MAX_RETRIES = 3
EMPTY_CONTENT_RETRY_DELAY = 1.5  # seconds


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #


def _load_config() -> tuple[str | None, str | None, str | None]:
    """Return (base_url, api_key, model) from .env or environment variables."""
    load_dotenv()
    base_url = os.getenv("BASE_URL") or os.getenv("OPENAI_BASE_URL") or None
    api_key = os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY") or None
    model = os.getenv("MODEL_NAME") or os.getenv("OPENAI_MODEL") or None
    return base_url, api_key, model


SYSTEM_PROMPT_TEMPLATE = """\
You are a goal-oriented data-analysis agent. Answer the user's question about a CSV
dataset by reasoning step by step and calling the available tools.

Available tools (JSON schema):
{schemas}

RULES:
1. Put your step-by-step reasoning into the "thought" field.
2. To use a tool, set "action" to the tool name and "action_input" to a JSON object
   with that tool's arguments.
3. When you have enough information to answer the user, set "action" to
   "FINAL_ANSWER" and put the final answer text into "action_input" as {{"answer": "..."}}.
4. Reply with ONLY one valid JSON object and nothing else: no markdown fences, no prose.
5. The only accepted JSON shape is:
   {{"thought": "...", "action": "tool_name" | "FINAL_ANSWER", "action_input": {{...}}}}
6. Never assume a column name. If unsure, call get_dataset_info first.
7. If a tool returns an error, read the error text, fix your arguments and retry.
8. Call tools one at a time and base the final answer strictly on their results.
"""


def build_system_prompt() -> str:
    schemas = json.dumps(tools.TOOL_DESCRIPTIONS, ensure_ascii=False, indent=2)
    return SYSTEM_PROMPT_TEMPLATE.format(schemas=schemas)


# --------------------------------------------------------------------------- #
# Result dataclass
# --------------------------------------------------------------------------- #


@dataclass
class AgentResult:
    status: str  # SUCCESS | FAILED | MAX_STEPS_REACHED
    answer: str | None = None
    steps: int = 0
    elapsed_seconds: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    memory: list[dict[str, Any]] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Agent
# --------------------------------------------------------------------------- #


class Agent:
    def __init__(
        self,
        max_steps: int = 6,
        enable_feedback: bool = True,
        temperature: float = 0.0,
        verbose: bool = True,
        max_retries: int = 5,
        retry_delay: float = 3.0,
    ) -> None:
        base_url, api_key, model = _load_config()
        if not api_key:
            raise RuntimeError(
                "No API key found. Create a .env file (see .env.example) or set "
                "the API_KEY environment variable."
            )
        self.model = model or DEFAULT_MODEL
        self.client = OpenAI(base_url=base_url or None, api_key=api_key)
        self.max_steps = max_steps
        self.enable_feedback = enable_feedback
        self.temperature = temperature
        self.verbose = verbose
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.system_prompt = build_system_prompt()
        self.memory: list[dict[str, Any]] = []
        self._usage: dict[str, int] = {"prompt": 0, "completion": 0, "total": 0}

    # -- LLM -------------------------------------------------------------- #

    def _call_llm(self, messages: list[dict[str, str]]) -> str:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                content = self._call_llm_once(messages)
            except _TRANSIENT_ERRORS as exc:
                last_exc = exc
                delay = self.retry_delay * (attempt + 1)
                if self.verbose:
                    print(
                        f"    [retry {attempt + 1}/{self.max_retries}] "
                        f"{type(exc).__name__}, sleeping {delay}s ..."
                    )
                time.sleep(delay)
                continue

            if content.strip():
                return content

            # Empty reply: retry a few times so blank responses don't consume agent steps.
            for empty_attempt in range(EMPTY_CONTENT_MAX_RETRIES):
                if self.verbose:
                    print(
                        f"    [retry] empty response "
                        f"({empty_attempt + 1}/{EMPTY_CONTENT_MAX_RETRIES}), "
                        f"sleeping {EMPTY_CONTENT_RETRY_DELAY}s ..."
                    )
                time.sleep(EMPTY_CONTENT_RETRY_DELAY)
                try:
                    content = self._call_llm_once(messages)
                except _TRANSIENT_ERRORS as exc:
                    last_exc = exc
                    break
                if content.strip():
                    return content
            else:
                # All empty-content retries exhausted without a transient error.
                return content

        raise last_exc  # type: ignore[misc]

    def _call_llm_once(
        self, messages: list[dict[str, str]], use_json_format: bool = True
    ) -> str:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        if use_json_format:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            response = self.client.chat.completions.create(**kwargs)
        except openai.BadRequestError:
            if use_json_format:
                # Provider rejected response_format -> fall back to a plain request.
                if self.verbose:
                    print("    [warn] response_format unsupported, retrying without it ...")
                return self._call_llm_once(messages, use_json_format=False)
            raise
        usage = getattr(response, "usage", None)
        if usage is not None:
            self._usage["prompt"] += getattr(usage, "prompt_tokens", 0) or 0
            self._usage["completion"] += getattr(usage, "completion_tokens", 0) or 0
            self._usage["total"] += getattr(usage, "total_tokens", 0) or 0
        return response.choices[0].message.content or ""

    # -- Parsing ----------------------------------------------------------- #

    @staticmethod
    def _extract_json(raw: str) -> str:
        """Strip markdown fences and isolate the first JSON object."""
        text = (raw or "").strip()
        fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
        if fence:
            return fence.group(1).strip()
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            return text[start : end + 1]
        return text

    @staticmethod
    def _parse_response(raw: str) -> tuple[dict[str, Any] | None, str | None]:
        text = Agent._extract_json(raw)
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            return None, f"Invalid JSON: {exc}"
        if not isinstance(data, dict):
            return None, "JSON response must be an object."
        if "action" not in data:
            return None, "JSON response is missing the required 'action' field."
        return data, None

    @staticmethod
    def _extract_answer(action_input: Any) -> str:
        if isinstance(action_input, dict):
            return str(action_input.get("answer") or "").strip()
        return str(action_input or "").strip()

    # -- Tool execution ---------------------------------------------------- #

    @staticmethod
    def _execute_tool(action: str, action_input: Any) -> tuple[Any, str | None]:
        if action not in tools.TOOL_REGISTRY:
            return None, (
                f"Unknown tool '{action}'. "
                f"Available tools: {sorted(tools.TOOL_REGISTRY)}"
            )
        if not isinstance(action_input, dict):
            return None, f"action_input for '{action}' must be a JSON object."
        fn = tools.TOOL_REGISTRY[action]
        try:
            return fn(**action_input), None
        except TypeError as exc:
            return None, f"Invalid arguments for '{action}': {exc}"
        except ValueError as exc:
            return None, str(exc)
        except Exception as exc:  # noqa: BLE001
            return None, f"Tool '{action}' failed: {exc}"

    # -- Logging ----------------------------------------------------------- #

    def _log_step(
        self,
        step: int,
        thought: str,
        action: str,
        action_input: Any,
        detail: str,
        ok: bool,
    ) -> None:
        if not self.verbose:
            return
        tag = "OK  " if ok else "FAIL"
        print(f"  ---- Step {step} ----")
        print(f"    [{tag}] thought : {thought}")
        print(f"    [{tag}] action  : {action}")
        print(f"    [{tag}] args    : {json.dumps(action_input, ensure_ascii=False)}")
        print(f"    [{tag}] result  : {detail}")
        print()

    def _finish(self, result: AgentResult, steps: int, started: float) -> AgentResult:
        result.steps = steps
        result.elapsed_seconds = round(time.perf_counter() - started, 3)
        result.prompt_tokens = self._usage["prompt"]
        result.completion_tokens = self._usage["completion"]
        result.total_tokens = self._usage["total"]
        result.memory = list(self.memory)
        if self.verbose:
            print(
                f"  === FINISHED: status={result.status} | steps={result.steps} | "
                f"time={result.elapsed_seconds}s | tokens={result.total_tokens} ==="
            )
            print()
        return result

    # -- Main loop ---------------------------------------------------------- #

    def run(self, goal: str) -> AgentResult:
        started = time.perf_counter()
        self._usage = {"prompt": 0, "completion": 0, "total": 0}
        self.memory = []

        # Memory: full history of assistant calls + observations, re-sent every iteration.
        messages: list[dict[str, str]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": goal},
        ]

        if self.verbose:
            print(f"  === GOAL: {goal} ===")
            print()

        steps = 0
        while steps < self.max_steps:
            steps += 1
            raw = self._call_llm(messages)
            parsed, parse_error = self._parse_response(raw)

            if parsed is None:
                self._log_step(
                    steps, "", "(parse error)", {}, f"Parse error: {parse_error}", False
                )
                if not self.enable_feedback:
                    return self._finish(AgentResult(status="FAILED"), steps, started)
                messages.append({"role": "assistant", "content": raw})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Observation: your previous response could not be parsed as "
                            f"JSON. {parse_error}. Reply with ONLY a valid JSON object."
                        ),
                    }
                )
                continue

            thought = str(parsed.get("thought") or "")
            action = parsed.get("action")
            action_input = parsed.get("action_input", {})

            if action == "FINAL_ANSWER":
                answer = self._extract_answer(action_input)
                self._log_step(steps, thought, action, {}, f"Answer: {answer}", True)
                return self._finish(
                    AgentResult(status="SUCCESS", answer=answer), steps, started
                )

            result, err = self._execute_tool(action, action_input)
            self.memory.append(
                {
                    "step": steps,
                    "thought": thought,
                    "action": action,
                    "action_input": action_input,
                    "success": err is None,
                    "observation": err if err is not None else result,
                }
            )
            messages.append({"role": "assistant", "content": raw})

            if err is not None:
                self._log_step(
                    steps, thought, action, action_input, f"Error: {err}", False
                )
                if not self.enable_feedback:
                    return self._finish(AgentResult(status="FAILED"), steps, started)
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Observation: tool '{action}' returned an error: {err}. "
                            "Read it, correct your arguments and try again."
                        ),
                    }
                )
            else:
                self._log_step(
                    steps,
                    thought,
                    action,
                    action_input,
                    json.dumps(result, ensure_ascii=False),
                    True,
                )
                messages.append(
                    {
                        "role": "user",
                        "content": f"Observation: {json.dumps(result, ensure_ascii=False)}",
                    }
                )

        return self._finish(AgentResult(status="MAX_STEPS_REACHED"), steps, started)
