"""AWS Bedrock Converse API provider implementation."""

from __future__ import annotations

import os
from typing import Any, Generator

import boto3
from botocore.config import Config as BotoConfig
from botocore.exceptions import NoCredentialsError, PartialCredentialsError

from coder_agent.config import Config
from coder_agent.providers.base import LLMProvider
from coder_agent.providers.registry import DEFAULT_REGISTRY
from coder_agent.providers.resilience import RetryConfig, execute_with_retry, stream_with_retry
from coder_agent.safety_secrets import redact_secrets
from coder_agent.types import Message, TokenUsage, ToolCall, ToolDefinition


class BedrockProvider(LLMProvider):
    """AWS Bedrock integration using the standardized Converse API."""

    def __init__(self, config: Config, retry_config: RetryConfig | None = None):
        region = config.aws_region or os.environ.get("AWS_REGION") or "us-east-1"
        boto_kwargs: dict[str, Any] = {
            "service_name": "bedrock-runtime",
            "region_name": region,
            "config": BotoConfig(retries={"max_attempts": 3, "mode": "standard"}),
        }

        # Optional explicit credentials
        if config.aws_access_key_id:
            boto_kwargs["aws_access_key_id"] = config.aws_access_key_id
        if config.aws_secret_access_key:
            boto_kwargs["aws_secret_access_key"] = config.aws_secret_access_key
        if config.aws_session_token:
            boto_kwargs["aws_session_token"] = config.aws_session_token

        self.client = boto3.client(**boto_kwargs)
        self._config = config
        self.model = config.model or "anthropic.claude-sonnet-4-20250514-v1:0"
        self.max_tokens = config.max_tokens
        self.retry_config = retry_config or RetryConfig()

    def _raise_missing_credentials(self, exc: Exception) -> None:
        """Raise clear actionable error explaining missing Bedrock credentials."""
        status = DEFAULT_REGISTRY.validate_provider_credentials("bedrock", self._config)
        is_default = getattr(self._config, "provider_source", "default") == "default"
        msg = DEFAULT_REGISTRY.format_missing_credentials_error(
            status, config=self._config, is_default_provider=is_default
        )
        raise RuntimeError(msg) from exc

    @property
    def name(self) -> str:
        return f"bedrock ({self.model})"

    def _format_tools(self, tools: list[ToolDefinition]) -> dict[str, Any]:
        return {
            "tools": [
                {
                    "toolSpec": {
                        "name": t.name,
                        "description": t.description,
                        "inputSchema": {"json": t.parameters},
                    }
                }
                for t in tools
            ]
        }

    def _format_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        formatted = []
        for m in messages:
            role = m.get("role")
            if role == "user":
                formatted.append({"role": "user", "content": [{"text": redact_secrets(m.get("content", ""))}]})
            elif role == "assistant":
                blocks: list[dict[str, Any]] = []
                text_content = m.get("content", "")
                if text_content:
                    blocks.append({"text": text_content})
                for tc in m.get("tool_calls", []):
                    blocks.append(
                        {
                            "toolUse": {
                                "toolUseId": tc.id,
                                "name": tc.name,
                                "input": tc.input,
                            }
                        }
                    )
                if not blocks:
                    blocks.append({"text": ""})
                formatted.append({"role": "assistant", "content": blocks})
            elif role == "tool_results":
                blocks = []
                for res in m.get("results", []):
                    blocks.append(
                        {
                            "toolResult": {
                                "toolUseId": res.tool_use_id,
                                "content": [{"text": redact_secrets(res.content)}],
                                "status": "error" if res.is_error else "success",
                            }
                        }
                    )
                formatted.append({"role": "user", "content": blocks})
        return formatted

    def _parse_response(self, response: dict[str, Any]) -> Message:
        output_msg = response.get("output", {}).get("message", {})
        raw_content = output_msg.get("content", [])

        text_parts = []
        tool_calls: list[ToolCall] = []

        for block in raw_content:
            if "text" in block:
                text_parts.append(block["text"])
            elif "toolUse" in block:
                tu = block["toolUse"]
                tool_calls.append(
                    ToolCall(
                        id=tu.get("toolUseId", ""),
                        name=tu.get("name", ""),
                        input=tu.get("input", {}),
                    )
                )

        stop_reason = "tool_use" if response.get("stopReason") == "tool_use" else "end_turn"
        usage_data = response.get("usage", {})
        input_tokens = usage_data.get("inputTokens", 0)
        output_tokens = usage_data.get("outputTokens", 0)

        return Message(
            role="assistant",
            content="".join(text_parts),
            tool_calls=tool_calls,
            stop_reason=stop_reason,
            usage=TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens),
        )

    def send_message(
        self,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[ToolDefinition],
    ) -> Message:
        def _call() -> Message:
            kwargs: dict[str, Any] = {
                "modelId": self.model,
                "messages": self._format_messages(messages),
                "inferenceConfig": {"maxTokens": self.max_tokens},
            }
            if system:
                kwargs["system"] = [{"text": system}]
            if tools:
                kwargs["toolConfig"] = self._format_tools(tools)

            try:
                response = self.client.converse(**kwargs)
            except (NoCredentialsError, PartialCredentialsError) as exc:
                self._raise_missing_credentials(exc)
            return self._parse_response(response)

        return execute_with_retry(_call, self.retry_config)

    def stream_message(
        self,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[ToolDefinition],
    ) -> Generator[str | Message, None, Message]:
        def _create_stream() -> Generator[str | Message, None, Message]:
            kwargs: dict[str, Any] = {
                "modelId": self.model,
                "messages": self._format_messages(messages),
                "inferenceConfig": {"maxTokens": self.max_tokens},
            }
            if system:
                kwargs["system"] = [{"text": system}]
            if tools:
                kwargs["toolConfig"] = self._format_tools(tools)

            try:
                response = self.client.converse_stream(**kwargs)
            except (NoCredentialsError, PartialCredentialsError) as exc:
                self._raise_missing_credentials(exc)
            stream = response.get("stream")

            text_parts: list[str] = []
            tool_calls: list[ToolCall] = []
            stop_reason = "end_turn"
            input_tokens = 0
            output_tokens = 0

            current_tool_id = ""
            current_tool_name = ""
            current_tool_input_json = ""

            if stream:
                for event in stream:
                    if "contentBlockStart" in event:
                        start = event["contentBlockStart"].get("start", {})
                        if "toolUse" in start:
                            tu = start["toolUse"]
                            current_tool_id = tu.get("toolUseId", "")
                            current_tool_name = tu.get("name", "")
                            current_tool_input_json = ""
                    elif "contentBlockDelta" in event:
                        delta = event["contentBlockDelta"].get("delta", {})
                        if "text" in delta:
                            chunk = delta["text"]
                            text_parts.append(chunk)
                            yield chunk
                        elif "toolUse" in delta:
                            input_chunk = delta["toolUse"].get("input", "")
                            current_tool_input_json += input_chunk
                    elif "contentBlockStop" in event:
                        if current_tool_name:
                            import json

                            try:
                                parsed_input = (
                                    json.loads(current_tool_input_json)
                                    if current_tool_input_json
                                    else {}
                                )
                            except json.JSONDecodeError:
                                parsed_input = {}
                            tool_calls.append(
                                ToolCall(
                                    id=current_tool_id,
                                    name=current_tool_name,
                                    input=parsed_input,
                                )
                            )
                            current_tool_name = ""
                            current_tool_id = ""
                            current_tool_input_json = ""
                    elif "messageStop" in event:
                        stop_reason = (
                            "tool_use"
                            if event["messageStop"].get("stopReason") == "tool_use"
                            else "end_turn"
                        )
                    elif "metadata" in event:
                        usage = event["metadata"].get("usage", {})
                        input_tokens = usage.get("inputTokens", 0)
                        output_tokens = usage.get("outputTokens", 0)

            final_msg = Message(
                role="assistant",
                content="".join(text_parts),
                tool_calls=tool_calls,
                stop_reason=stop_reason,
                usage=TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens),
            )
            yield final_msg
            return final_msg

        return (yield from stream_with_retry(_create_stream, self.retry_config))
