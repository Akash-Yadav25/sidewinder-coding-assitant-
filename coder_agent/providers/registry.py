"""Unified model capability registry and provider credential detection."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from coder_agent.config import Config

DEFAULT_PROVIDER = "bedrock"

DEFAULT_MODELS: dict[str, str] = {
    "bedrock": "anthropic.claude-sonnet-4-20250514-v1:0",
    "anthropic": "claude-sonnet-4-20250514",
    "azure": "gpt-4o",
    "ollama": "qwen3",
}

PROVIDER_MODEL_ENV_VARS: dict[str, str] = {
    "bedrock": "CODER_AGENT_BEDROCK_MODEL",
    "anthropic": "CODER_AGENT_ANTHROPIC_MODEL",
    "azure": "CODER_AGENT_AZURE_MODEL",
    "ollama": "CODER_AGENT_OLLAMA_MODEL",
}

_PROVIDER_ALIASES: dict[str, str] = {
    "azure_openai": "azure",
    "azure-openai": "azure",
    "local": "ollama",
    "openai_compatible": "ollama",
}


@dataclass(frozen=True)
class ModelCapability:
    """Metadata and limits describing an LLM model option."""

    model_id: str
    provider: str
    display_name: str
    context_window: int
    max_output_tokens: int
    input_cost_per_m: float
    output_cost_per_m: float
    supports_tools: bool = True
    supports_streaming: bool = True
    supports_reasoning: bool = False
    tier: str = "balanced"  # "flagship" | "balanced" | "fast" | "local"
    recommended: bool = True


@dataclass(frozen=True)
class CredentialStatus:
    """Credential readiness result for a specific provider."""

    provider: str
    available: bool
    missing_items: tuple[str, ...] = ()
    source_summary: str = ""
    guidance: str = ""


_BUILTIN_MODELS: tuple[ModelCapability, ...] = (
    # AWS Bedrock (default provider)
    ModelCapability(
        model_id="anthropic.claude-sonnet-4-20250514-v1:0",
        provider="bedrock",
        display_name="Claude Sonnet 4 (Bedrock)",
        context_window=200_000,
        max_output_tokens=16_384,
        input_cost_per_m=3.00,
        output_cost_per_m=15.00,
        supports_reasoning=True,
        tier="balanced",
    ),
    ModelCapability(
        model_id="anthropic.claude-opus-4-20250514-v1:0",
        provider="bedrock",
        display_name="Claude Opus 4 (Bedrock)",
        context_window=200_000,
        max_output_tokens=16_384,
        input_cost_per_m=15.00,
        output_cost_per_m=75.00,
        supports_reasoning=True,
        tier="flagship",
    ),
    ModelCapability(
        model_id="anthropic.claude-3-5-sonnet-20241022-v2:0",
        provider="bedrock",
        display_name="Claude 3.5 Sonnet v2 (Bedrock)",
        context_window=200_000,
        max_output_tokens=8_192,
        input_cost_per_m=3.00,
        output_cost_per_m=15.00,
        tier="balanced",
    ),
    ModelCapability(
        model_id="anthropic.claude-3-5-haiku-20241022-v1:0",
        provider="bedrock",
        display_name="Claude 3.5 Haiku (Bedrock)",
        context_window=200_000,
        max_output_tokens=8_192,
        input_cost_per_m=0.80,
        output_cost_per_m=4.00,
        tier="fast",
    ),
    # Direct Anthropic API
    ModelCapability(
        model_id="claude-sonnet-4-20250514",
        provider="anthropic",
        display_name="Claude Sonnet 4",
        context_window=200_000,
        max_output_tokens=16_384,
        input_cost_per_m=3.00,
        output_cost_per_m=15.00,
        supports_reasoning=True,
        tier="balanced",
    ),
    ModelCapability(
        model_id="claude-opus-4-20250514",
        provider="anthropic",
        display_name="Claude Opus 4",
        context_window=200_000,
        max_output_tokens=16_384,
        input_cost_per_m=15.00,
        output_cost_per_m=75.00,
        supports_reasoning=True,
        tier="flagship",
        recommended=False,
    ),
    ModelCapability(
        model_id="claude-3-5-sonnet-20241022",
        provider="anthropic",
        display_name="Claude 3.5 Sonnet",
        context_window=200_000,
        max_output_tokens=8_192,
        input_cost_per_m=3.00,
        output_cost_per_m=15.00,
        tier="balanced",
    ),
    ModelCapability(
        model_id="claude-3-5-haiku-20241022",
        provider="anthropic",
        display_name="Claude 3.5 Haiku",
        context_window=200_000,
        max_output_tokens=8_192,
        input_cost_per_m=0.80,
        output_cost_per_m=4.00,
        tier="fast",
    ),
    # Azure OpenAI
    ModelCapability(
        model_id="gpt-4o",
        provider="azure",
        display_name="GPT-4o (Azure)",
        context_window=128_000,
        max_output_tokens=16_384,
        input_cost_per_m=2.50,
        output_cost_per_m=10.00,
        tier="balanced",
    ),
    ModelCapability(
        model_id="gpt-4o-mini",
        provider="azure",
        display_name="GPT-4o Mini (Azure)",
        context_window=128_000,
        max_output_tokens=16_384,
        input_cost_per_m=0.15,
        output_cost_per_m=0.60,
        tier="fast",
    ),
    ModelCapability(
        model_id="gpt-4-turbo",
        provider="azure",
        display_name="GPT-4 Turbo (Azure)",
        context_window=128_000,
        max_output_tokens=4_096,
        input_cost_per_m=10.00,
        output_cost_per_m=30.00,
        tier="flagship",
        recommended=False,
    ),
    # Ollama / Local OpenAI-compatible
    ModelCapability(
        model_id="qwen3",
        provider="ollama",
        display_name="Qwen 3 (Local)",
        context_window=32_768,
        max_output_tokens=8_192,
        input_cost_per_m=0.0,
        output_cost_per_m=0.0,
        supports_reasoning=True,
        tier="local",
    ),
    ModelCapability(
        model_id="llama3.3",
        provider="ollama",
        display_name="Llama 3.3 (Local)",
        context_window=32_768,
        max_output_tokens=8_192,
        input_cost_per_m=0.0,
        output_cost_per_m=0.0,
        tier="local",
    ),
    ModelCapability(
        model_id="deepseek-coder:6.7b",
        provider="ollama",
        display_name="DeepSeek Coder 6.7B (Local)",
        context_window=16_384,
        max_output_tokens=4_096,
        input_cost_per_m=0.0,
        output_cost_per_m=0.0,
        tier="local",
    ),
)

# Compatibility pricing lookup matching substrings/aliases cleanly
MODEL_PRICING: dict[str, tuple[float, float]] = {
    "claude-sonnet-4": (3.00, 15.00),
    "claude-sonnet-4-20250514": (3.00, 15.00),
    "claude-3-5-sonnet-20241022": (3.00, 15.00),
    "claude-3-5-sonnet-20240620": (3.00, 15.00),
    "claude-3-5-haiku-20241022": (0.80, 4.00),
    "claude-opus-4": (15.00, 75.00),
    "claude-3-opus-20240229": (15.00, 75.00),
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-2024-08-06": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4-turbo": (10.00, 30.00),
    "ollama": (0.00, 0.00),
}
for _cap in _BUILTIN_MODELS:
    MODEL_PRICING.setdefault(_cap.model_id, (_cap.input_cost_per_m, _cap.output_cost_per_m))


def normalize_provider_name(provider: str) -> str:
    """Normalize provider alias into canonical registry provider name."""
    lowered = (provider or DEFAULT_PROVIDER).strip().lower()
    return _PROVIDER_ALIASES.get(lowered, lowered)


def _has_boto3_credentials(region: str) -> bool:
    """Check whether boto3 default credential chain resolves credentials."""
    try:
        import boto3

        session = boto3.Session(region_name=region)
        creds = session.get_credentials()
        if creds is None:
            return False
        frozen = creds.get_frozen_credentials()
        return bool(frozen and frozen.access_key and frozen.secret_key)
    except Exception:
        return False


class ModelRegistry:
    """Central registry for model metadata, pricing, limits, and credential checks."""

    def __init__(self, models: tuple[ModelCapability, ...] = _BUILTIN_MODELS):
        self._models: list[ModelCapability] = list(models)
        self._by_key: dict[tuple[str, str], ModelCapability] = {
            (m.provider, m.model_id): m for m in self._models
        }

    def list_models(
        self, provider: str | None = None, *, recommended_only: bool = False
    ) -> list[ModelCapability]:
        """List known models, optionally scoped to one provider."""
        target = normalize_provider_name(provider) if provider else None
        out: list[ModelCapability] = []
        for m in self._models:
            if target and m.provider != target:
                continue
            if recommended_only and not m.recommended:
                continue
            out.append(m)
        return out

    def get_model(self, provider: str, model_id: str) -> ModelCapability:
        """Resolve ModelCapability for ``(provider, model_id)`` with smart fallbacks."""
        norm_provider = normalize_provider_name(provider)
        clean_id = (model_id or DEFAULT_MODELS.get(norm_provider, "")).strip()

        exact = self._by_key.get((norm_provider, clean_id))
        if exact is not None:
            return exact

        lowered = clean_id.lower()
        for m in self._models:
            if m.provider == norm_provider and (m.model_id.lower() in lowered or lowered in m.model_id.lower()):
                return m

        for m in self._models:
            if m.model_id.lower() in lowered:
                return ModelCapability(
                    model_id=clean_id,
                    provider=norm_provider,
                    display_name=clean_id,
                    context_window=m.context_window,
                    max_output_tokens=m.max_output_tokens,
                    input_cost_per_m=0.0 if norm_provider == "ollama" else m.input_cost_per_m,
                    output_cost_per_m=0.0 if norm_provider == "ollama" else m.output_cost_per_m,
                    supports_tools=m.supports_tools,
                    supports_streaming=m.supports_streaming,
                    supports_reasoning=m.supports_reasoning,
                    tier=m.tier,
                    recommended=False,
                )

        # Conservative provider defaults for custom/unknown deployment names
        if norm_provider == "ollama":
            return ModelCapability(
                model_id=clean_id or DEFAULT_MODELS["ollama"],
                provider="ollama",
                display_name=clean_id or DEFAULT_MODELS["ollama"],
                context_window=32_768,
                max_output_tokens=8_192,
                input_cost_per_m=0.0,
                output_cost_per_m=0.0,
                tier="local",
                recommended=False,
            )
        if norm_provider == "azure":
            in_p, out_p = self.get_pricing("azure", clean_id)
            return ModelCapability(
                model_id=clean_id or DEFAULT_MODELS["azure"],
                provider="azure",
                display_name=clean_id or DEFAULT_MODELS["azure"],
                context_window=128_000,
                max_output_tokens=16_384,
                input_cost_per_m=in_p,
                output_cost_per_m=out_p,
                tier="balanced",
                recommended=False,
            )
        in_p, out_p = self.get_pricing(norm_provider, clean_id)
        return ModelCapability(
            model_id=clean_id or DEFAULT_MODELS.get(norm_provider, DEFAULT_MODELS[DEFAULT_PROVIDER]),
            provider=norm_provider,
            display_name=clean_id,
            context_window=200_000 if "claude" in lowered else 128_000,
            max_output_tokens=8_192,
            input_cost_per_m=in_p,
            output_cost_per_m=out_p,
            tier="balanced",
            recommended=False,
        )

    def get_context_window(self, provider: str, model_id: str) -> int:
        """Return nominal context window size in tokens."""
        return self.get_model(provider, model_id).context_window

    def get_pricing(self, provider: str, model_id: str) -> tuple[float, float]:
        """Return ``(input_cost_per_m, output_cost_per_m)`` in USD."""
        norm_provider = normalize_provider_name(provider)
        if norm_provider == "ollama":
            return (0.0, 0.0)

        clean_id = (model_id or "").strip()
        exact = self._by_key.get((norm_provider, clean_id))
        if exact is not None:
            return (exact.input_cost_per_m, exact.output_cost_per_m)

        model_lower = clean_id.lower()
        for key, pair in MODEL_PRICING.items():
            if key in model_lower:
                return pair
        return (3.00, 15.00)

    def resolve_model_for_provider(self, provider: str, config: Config | None = None) -> str:
        """Pick provider's configured model env override or built-in default."""
        norm_provider = normalize_provider_name(provider)
        env_key = PROVIDER_MODEL_ENV_VARS.get(norm_provider)
        if env_key and os.environ.get(env_key):
            return os.environ[env_key].strip()
        if config is not None and normalize_provider_name(config.provider) == norm_provider and config.model:
            return config.model
        return DEFAULT_MODELS.get(norm_provider, DEFAULT_MODELS[DEFAULT_PROVIDER])

    def validate_provider_credentials(
        self,
        provider: str,
        config: Config | None = None,
        *,
        for_suggestion_filter: bool = False,
    ) -> CredentialStatus:
        """Check credential readiness for ``provider`` without mutating active config.

        When ``for_suggestion_filter=True``, ``ollama`` only counts as configured if an
        explicit Ollama env var or non-default URL was provided, so default localhost URLs
        do not clutter suggestions unless the user runs or configures Ollama.
        """
        norm = normalize_provider_name(provider)

        if norm == "bedrock":
            region = (
                (config.aws_region if config else "")
                or os.environ.get("AWS_REGION")
                or os.environ.get("AWS_DEFAULT_REGION")
                or "us-east-1"
            )
            ak = (config.aws_access_key_id if config else "") or os.environ.get("AWS_ACCESS_KEY_ID", "")
            sk = (config.aws_secret_access_key if config else "") or os.environ.get("AWS_SECRET_ACCESS_KEY", "")
            token = (config.aws_session_token if config else "") or os.environ.get("AWS_SESSION_TOKEN", "")
            profile = os.environ.get("AWS_PROFILE", "") or os.environ.get("AWS_DEFAULT_PROFILE", "")
            bearer = os.environ.get("AWS_BEARER_TOKEN_BEDROCK", "")
            web_id = os.environ.get("AWS_WEB_IDENTITY_TOKEN_FILE", "")

            if ak and sk:
                return CredentialStatus(
                    provider="bedrock",
                    available=True,
                    source_summary=f"AWS static/STS keys ({region})",
                )
            if bearer:
                return CredentialStatus(
                    provider="bedrock",
                    available=True,
                    source_summary=f"AWS_BEARER_TOKEN_BEDROCK ({region})",
                )
            if profile or token or web_id:
                label = f"AWS_PROFILE={profile}" if profile else "AWS session/web-identity env"
                if _has_boto3_credentials(region) or (profile and not for_suggestion_filter):
                    return CredentialStatus(
                        provider="bedrock",
                        available=True,
                        source_summary=f"{label} ({region})",
                    )
            if _has_boto3_credentials(region):
                return CredentialStatus(
                    provider="bedrock",
                    available=True,
                    source_summary=f"AWS default credential chain ({region})",
                )

            missing: list[str] = []
            if ak and not sk:
                missing.append("AWS_SECRET_ACCESS_KEY")
            elif sk and not ak:
                missing.append("AWS_ACCESS_KEY_ID")
            else:
                missing.append("AWS_ACCESS_KEY_ID + AWS_SECRET_ACCESS_KEY (or AWS_PROFILE / IAM role)")

            return CredentialStatus(
                provider="bedrock",
                available=False,
                missing_items=tuple(missing),
                guidance=(
                    f"AWS Bedrock credentials not found (region: {region}). "
                    "Set AWS_ACCESS_KEY_ID + AWS_SECRET_ACCESS_KEY, configure AWS_PROFILE, "
                    "or ensure an active IAM/SSO session in ~/.aws/credentials."
                ),
            )

        if norm == "anthropic":
            key = (config.anthropic_api_key if config else "") or os.environ.get("ANTHROPIC_API_KEY", "")
            if key:
                return CredentialStatus(
                    provider="anthropic",
                    available=True,
                    source_summary="ANTHROPIC_API_KEY",
                )
            return CredentialStatus(
                provider="anthropic",
                available=False,
                missing_items=("ANTHROPIC_API_KEY",),
                guidance="Missing Anthropic API key. Set ANTHROPIC_API_KEY or configure it in .env / .coder-agent.json.",
            )

        if norm == "azure":
            endpoint = (config.azure_endpoint if config else "") or os.environ.get("AZURE_OPENAI_ENDPOINT", "")
            key = (config.azure_api_key if config else "") or os.environ.get("AZURE_OPENAI_API_KEY", "")
            missing = []
            if not endpoint:
                missing.append("AZURE_OPENAI_ENDPOINT")
            if not key:
                missing.append("AZURE_OPENAI_API_KEY")
            if not missing:
                return CredentialStatus(
                    provider="azure",
                    available=True,
                    source_summary="AZURE_OPENAI_ENDPOINT + AZURE_OPENAI_API_KEY",
                )
            return CredentialStatus(
                provider="azure",
                available=False,
                missing_items=tuple(missing),
                guidance=f"Missing Azure OpenAI configuration: {', '.join(missing)}.",
            )

        if norm == "ollama":
            env_url = os.environ.get("OLLAMA_BASE_URL", "")
            env_key = os.environ.get("OLLAMA_API_KEY", "")
            env_model = os.environ.get(PROVIDER_MODEL_ENV_VARS["ollama"], "")
            cfg_url = config.ollama_base_url if config else ""
            explicitly_configured = bool(
                env_url
                or env_key
                or env_model
                or (config is not None and normalize_provider_name(config.provider) == "ollama")
                or (cfg_url and cfg_url != "http://localhost:11434/v1")
            )
            if for_suggestion_filter and not explicitly_configured:
                return CredentialStatus(
                    provider="ollama",
                    available=False,
                    missing_items=("OLLAMA_BASE_URL",),
                    guidance="Ollama is only suggested automatically when OLLAMA_BASE_URL or CODER_AGENT_OLLAMA_MODEL is set.",
                )
            url_display = env_url or cfg_url or "http://localhost:11434/v1"
            return CredentialStatus(
                provider="ollama",
                available=True,
                source_summary=f"Endpoint {url_display}",
            )

        return CredentialStatus(
            provider=norm,
            available=False,
            missing_items=(norm,),
            guidance=f"Unsupported provider '{provider}'. Available options: bedrock, anthropic, azure, ollama.",
        )

    def detect_configured_providers(
        self, config: Config | None = None, *, for_suggestion_filter: bool = True
    ) -> dict[str, CredentialStatus]:
        """Return credential status keyed by canonical provider name."""
        return {
            prov: self.validate_provider_credentials(
                prov, config, for_suggestion_filter=for_suggestion_filter
            )
            for prov in ("bedrock", "anthropic", "azure", "ollama")
        }

    def list_suggested_models(
        self,
        config: Config | None = None,
        *,
        only_available: bool = True,
        recommended_only: bool = True,
    ) -> list[ModelCapability]:
        """Return model suggestions filtered strictly to credential-ready providers when requested."""
        statuses = self.detect_configured_providers(config, for_suggestion_filter=True)
        out: list[ModelCapability] = []
        for cap in self._models:
            if recommended_only and not cap.recommended:
                continue
            if only_available and not statuses[cap.provider].available:
                continue
            out.append(cap)
        return out

    def format_missing_credentials_error(
        self,
        status: CredentialStatus,
        config: Config | None = None,
        *,
        is_default_provider: bool = False,
    ) -> str:
        """Build an explicit, actionable credential error message."""
        role_label = (
            f"Default provider '{status.provider}'"
            if is_default_provider
            else f"Configured provider '{status.provider}'"
        )
        lines = [
            f"{role_label} is missing required credentials.",
        ]
        if status.missing_items:
            lines.append(f"  Missing: {', '.join(status.missing_items)}")
        if status.guidance:
            lines.append(f"  Action : {status.guidance}")

        if is_default_provider:
            statuses = self.detect_configured_providers(config, for_suggestion_filter=True)
            ready = [p for p, st in statuses.items() if p != status.provider and st.available]
            if ready:
                ready_str = ", ".join(ready)
                lines.append(
                    f"  Detected credentials for: {ready_str}. "
                    f"Pass '-p {ready[0]}' or set CODER_AGENT_PROVIDER={ready[0]} to use another configured provider."
                )
        return "\n".join(lines)


DEFAULT_REGISTRY = ModelRegistry()
