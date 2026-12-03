"""Validated TOML settings and resolution for LLM roles and audio mixing."""

from __future__ import annotations

import math
import os
import re
import tomllib
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

INDEX_API_URL = "https://index-translate.bilibili.com/v1/chat/completions"
INDEX_USER_AGENT = "Index-Translate-Client/1.0"
TRANSLATE_MODEL = "Index-Translate-35B-A3B"
HOMURA_MODEL = "Index-Homura-9B"
_ENV_PREFIX = "YT2BILI_"
ENV_LLM_BASE_URL = f"{_ENV_PREFIX}LLM_BASE_URL"
ENV_LLM_API_KEY = f"{_ENV_PREFIX}LLM_API_KEY"
ENV_LLM_MODEL = f"{_ENV_PREFIX}LLM_MODEL"
ENV_TIER2_BASE_URL = f"{_ENV_PREFIX}TIER2_BASE_URL"
ENV_TIER2_API_KEY = f"{_ENV_PREFIX}TIER2_API_KEY"
ENV_TIER2_MODEL = f"{_ENV_PREFIX}TIER2_MODEL"


class ConfigError(ValueError):
    """Invalid application configuration."""


@dataclass(frozen=True)
class AudioMixConfig:
    """Resolved mix settings; weights are linear gains before loudness normalization.

    Select styles with resolve_audio_mix_config(preset=...), which applies the
    preset before explicit parameters. Direct construction validates all fields.
    """

    preset: str = "wilderness"
    dub_weight: float = 1.0
    orig_weight: float = 0.14
    bgm_weight: float = 0.65
    duck_threshold: float = 0.012
    duck_ratio: float = 12.0
    duck_attack_ms: float = 12.0
    duck_release_ms: float = 750.0
    duck_knee: float = 4.0
    orig_vocal_cut_db: float = -5.0
    target_lufs: float = -16.0
    bgm_mode: str = "auto"

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            _validate_audio_field(name, value, f"audio.{name}")
        object.__setattr__(self, "preset", AUDIO_PRESET_ALIASES.get(self.preset, self.preset))


AUDIO_PRESET_ALIASES = {"discovery": "wilderness", "dub-only": "clean"}
AUDIO_PRESETS: dict[str, dict[str, float]] = {
    "wilderness": {},
    "balanced": dict(orig_weight=0.22, bgm_weight=0.75, duck_ratio=8.0,
                     duck_release_ms=450.0, orig_vocal_cut_db=-2.5),
    "subtle": dict(orig_weight=0.08, bgm_weight=0.5, duck_ratio=14.0,
                   duck_release_ms=900.0, orig_vocal_cut_db=-7.0),
    "clean": dict(orig_weight=0.0, bgm_weight=0.0, orig_vocal_cut_db=0.0),
    "custom": {},
}
_AUDIO_BOUNDS = {
    "dub_weight": (0.0, 2.0), "orig_weight": (0.0, 2.0), "bgm_weight": (0.0, 2.0),
    "duck_threshold": (0.001, 1.0), "duck_ratio": (1.0, 20.0),
    "duck_attack_ms": (0.1, 2000.0), "duck_release_ms": (10.0, 9000.0),
    "duck_knee": (1.0, 8.0), "orig_vocal_cut_db": (-18.0, 0.0),
    "target_lufs": (-24.0, -9.0),
}
_AUDIO_FIELDS = set(_AUDIO_BOUNDS) | {"preset", "bgm_mode"}
AUDIO_BGM_MODES = ("auto", "none", "duck-original", "separate-cpu")


def _validate_audio_field(name: str, value: Any, location: str) -> None:
    if name == "preset":
        valid = isinstance(value, str) and value in (AUDIO_PRESETS.keys() | AUDIO_PRESET_ALIASES.keys())
    elif name == "bgm_mode":
        valid = isinstance(value, str) and value in AUDIO_BGM_MODES
    else:
        low, high = _AUDIO_BOUNDS[name]
        valid = type(value) in (int, float) and (type(value) is int or math.isfinite(value))
        if valid:
            valid = low <= value <= high and (name != "dub_weight" or value > 0)
    if not valid:
        raise ConfigError(f"{location}: invalid type or out-of-range value for {name}")


def _audio_table(value: Any, location: str) -> dict[str, Any]:
    table = _table(value, _AUDIO_FIELDS, location)
    for name, item in table.items():
        _validate_audio_field(name, item, f"{location}.{name}")
    return table


def _apply_audio_layer(values: dict[str, Any], layer: dict[str, Any]) -> None:
    """A preset replaces lower layers; explicit fields in its own layer win."""
    _audio_table(layer, "audio")
    if "preset" in layer:
        preset = AUDIO_PRESET_ALIASES.get(layer["preset"], layer["preset"])
        # Styles change gains/EQ/ducking, while BGM routing has its own priority.
        values.update({name: value for name, value in asdict(AudioMixConfig()).items() if name != "bgm_mode"})
        values.update(AUDIO_PRESETS[preset])
        values["preset"] = preset
    values.update({name: value for name, value in layer.items() if name != "preset"})


@dataclass(frozen=True)
class StageLLMParams:
    max_tokens: int | None = None
    max_tokens_per_cue: int | None = None
    max_tokens_offset: int | None = None
    max_tokens_cap: int | None = None
    temperature: float | None = None
    retries: int | None = None
    max_batch_size: int | None = None
    max_cues_per_batch: int | None = None


@dataclass(frozen=True)
class RoleConfig(StageLLMParams):
    base_url: str | None = None
    model: str | None = None
    api_key_env: str | None = None
    timeout: float | None = None
    supports_temperature: bool | None = None
    enable_thinking_false: bool | None = None
    user_agent: str | None = None
    enabled: bool | None = None
    extra_body: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AppConfig:
    tier1: RoleConfig = field(default_factory=RoleConfig)
    tier2: RoleConfig = field(default_factory=RoleConfig)
    fallback: RoleConfig = field(default_factory=RoleConfig)
    stages: dict[str, StageLLMParams] = field(default_factory=dict)
    audio: AudioMixConfig | None = None
    # None means a directly constructed AudioMixConfig supplies all fields.
    # Loaded TOML retains the explicit field set so defaults are not overrides.
    _audio_fields: frozenset[str] | None = field(default=None, repr=False)


@dataclass(frozen=True)
class LLMConfig:
    """Resolved endpoint, credentials, capabilities, and optional stage settings.

    The original seven positional fields retain their order and defaults.
    """

    base_url: str = INDEX_API_URL
    api_key: str = field(default="", repr=False)
    model: str = TRANSLATE_MODEL
    user_agent: str = INDEX_USER_AGENT
    enable_thinking_false: bool = True
    supports_temperature: bool = True
    timeout: float = 60
    temperature: float | None = None
    max_tokens: int | None = None
    max_tokens_per_cue: int | None = None
    max_tokens_cap: int | None = None
    retries: int | None = None
    max_batch_size: int | None = None
    max_cues_per_batch: int | None = None
    extra_body: dict[str, Any] = field(default_factory=dict)
    stage_overrides: dict[str, StageLLMParams] = field(default_factory=dict)
    max_tokens_offset: int | None = None

    def __repr__(self) -> str:
        return f"LLMConfig({sanitize_llm_config_for_report(self)!r})"


# These values preserve the pre-TOML pipeline, including its adaptive budgets.
STAGE_DEFAULTS = {
    "glossary": StageLLMParams(max_tokens=1400, temperature=0.1, retries=3),
    "enrich_glossary": StageLLMParams(max_tokens=1600, temperature=0.1, retries=2),
    "translate_block": StageLLMParams(
        max_tokens=1600, max_tokens_per_cue=170, max_tokens_offset=360,
        max_tokens_cap=6144, temperature=0.15, retries=2, max_batch_size=6,
    ),
    "translate_fallback_single": StageLLMParams(max_tokens=256, temperature=0.1, retries=3),
    "reflect_polish": StageLLMParams(max_tokens=1800, temperature=0.15, retries=2, max_batch_size=8),
    "batch_surgical_rewrite": StageLLMParams(
        max_tokens=2048, max_tokens_per_cue=280, max_tokens_cap=None,
        temperature=0.15, retries=2, max_batch_size=10,
    ),
    "batch_group_rewrite": StageLLMParams(
        max_tokens=2048, max_tokens_per_cue=280, max_tokens_cap=None,
        temperature=0.15, retries=2, max_cues_per_batch=12,
    ),
    "timing_fallback": StageLLMParams(max_tokens=220, temperature=0.15, retries=3),
}
STAGE_ALIASES = {
    "glossary_pre_block_classify": "enrich_glossary",
    "translate_budgeted": "translate_block",
    "homura_fallback": "timing_fallback",
    "homura_shorten": "timing_fallback",
    "homura_expand": "timing_fallback",
}
INDEX_CALL_DEFAULTS = StageLLMParams(max_tokens=2048, temperature=0.1, retries=3)
_RESERVED_EXTRA_KEYS = {
    "model", "messages", "api_key", "authorization", "stream", "max_tokens", "temperature",
}
_POSITIVE_INTS = {
    "max_tokens", "max_tokens_per_cue", "max_tokens_cap", "retries", "max_batch_size", "max_cues_per_batch",
}
_BOOL_FIELDS = {"enabled", "supports_temperature", "enable_thinking_false"}
_STRING_FIELDS = {"base_url", "model", "api_key_env", "user_agent"}


def validate_extra_body(value: Any, location: str = "extra_body") -> None:
    """Only JSON data without request control or credential keys may be merged."""
    if not isinstance(value, dict):
        raise ConfigError(f"{location} must be a table/object")

    def walk(item: Any) -> None:
        if isinstance(item, dict):
            for key, child in item.items():
                if not isinstance(key, str) or key.lower() in _RESERVED_EXTRA_KEYS:
                    raise ConfigError(f"{location} contains a reserved or invalid key: {key!r}")
                walk(child)
        elif isinstance(item, list):
            for child in item:
                walk(child)
        elif item is not None and type(item) not in (str, int, float, bool):
            raise ConfigError(f"{location} must contain only JSON values")
        elif type(item) is float and not math.isfinite(item):
            raise ConfigError(f"{location} must contain finite numbers")

    walk(value)


def _validate_field(name: str, value: Any, location: str) -> None:
    valid = True
    if name in _POSITIVE_INTS:
        valid = type(value) is int and value >= 1
    elif name == "max_tokens_offset":
        valid = type(value) is int and value >= 0
    elif name in ("timeout", "temperature"):
        valid = type(value) in (int, float) and (type(value) is int or math.isfinite(value))
        if valid:
            valid = value > 0 if name == "timeout" else 0 <= value <= 2
    elif name in _BOOL_FIELDS:
        valid = type(value) is bool
    elif name in _STRING_FIELDS:
        valid = isinstance(value, str)
    elif name == "extra_body":
        validate_extra_body(value, location)
    if not valid:
        raise ConfigError(f"{location}: invalid type or out-of-range value for {name}")


def _table(value: Any, allowed: set[str], location: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"{location} must be a TOML table")
    unknown = value.keys() - allowed
    if unknown:
        raise ConfigError(f"{location}: unknown fields/sections: {', '.join(sorted(unknown))}")
    for name, item in value.items():
        _validate_field(name, item, f"{location}.{name}")
    return value


def load_app_config(config_path: str | Path | None = None) -> AppConfig:
    """Discover explicit path, YT2BILI_CONFIG, or ./yt2bili.toml, then validate."""
    env_path = os.environ.get("YT2BILI_CONFIG", "").strip()
    required = config_path is not None or bool(env_path)
    path = Path(config_path) if config_path is not None else Path(env_path or "yt2bili.toml")
    try:
        with path.open("rb") as stream:
            raw = tomllib.load(stream)
    except FileNotFoundError:
        if required:
            raise FileNotFoundError(f"LLM configuration file not found: {path}") from None
        return AppConfig()
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        raise ConfigError(f"Invalid TOML in {path}: {exc}") from exc
    try:
        def reject_plaintext(value: Any) -> None:
            if isinstance(value, dict):
                for key, child in value.items():
                    if key.lower() == "api_key":
                        raise ConfigError('plaintext api_key is forbidden; use api_key_env = "ENV_VAR_NAME"')
                    reject_plaintext(child)
            elif isinstance(value, list):
                for child in value:
                    reject_plaintext(child)

        reject_plaintext(raw.get("llm", {}))
        _table(raw, {"llm", "audio"}, "config")
        llm = _table(raw.get("llm", {}), {"tier1", "tier2", "fallback", "stages"}, "llm")
        role_fields = {f.name for f in fields(RoleConfig)}
        roles = {
            name: RoleConfig(**_table(
                llm.get(name, {}), role_fields if name == "tier2" else role_fields - {"enabled"}, f"llm.{name}",
            ))
            for name in ("tier1", "tier2", "fallback")
        }
        stages_raw = _table(llm.get("stages", {}), set(STAGE_DEFAULTS) | {"homura_fallback"}, "llm.stages")
        stages = {}
        for name, values in stages_raw.items():
            canonical = STAGE_ALIASES.get(name, name)
            if canonical in stages:
                raise ConfigError("Use only one of timing_fallback and homura_fallback")
            allowed = {key for key, val in asdict(STAGE_DEFAULTS[canonical]).items() if val is not None}
            # A cap or offset can be added to any adaptive token budget.
            if "max_tokens_per_cue" in allowed:
                allowed |= {"max_tokens_cap", "max_tokens_offset"}
            stages[canonical] = StageLLMParams(**_table(values, allowed, f"llm.stages.{name}"))
        audio_raw = _audio_table(raw["audio"], "audio") if "audio" in raw else None
        audio_values = asdict(AudioMixConfig())
        if audio_raw is not None:
            _apply_audio_layer(audio_values, audio_raw)
        return AppConfig(
            **roles, stages=stages,
            audio=AudioMixConfig(**audio_values) if audio_raw is not None else None,
            _audio_fields=frozenset(audio_raw) if audio_raw is not None else None,
        )
    except ConfigError as exc:
        raise ConfigError(f"{path}: {exc}") from exc


def resolve_audio_mix_config(
    *, app_config: AppConfig | None = None, **overrides: Any,
) -> AudioMixConfig:
    """Resolve CLI > environment > TOML, applying presets at their own layer.

    A higher-layer preset resets lower-layer settings to the selected style;
    explicit fields at the same or a higher layer survive that style selection.
    All fields support YT2BILI_AUDIO_<FIELD_NAME> environment variables.
    """
    unknown = overrides.keys() - _AUDIO_FIELDS
    if unknown:
        raise ConfigError(f"Unknown audio overrides: {', '.join(sorted(unknown))}")
    values = asdict(AudioMixConfig())
    if app_config is not None and app_config.audio is not None:
        file_values = asdict(app_config.audio)
        if app_config._audio_fields is not None:
            file_values = {name: file_values[name] for name in app_config._audio_fields}
        _apply_audio_layer(values, file_values)
    env_values: dict[str, Any] = {}
    for name in _AUDIO_FIELDS:
        env_name = f"YT2BILI_AUDIO_{name.upper()}"
        value = os.environ.get(env_name, "").strip()
        if not value:
            continue
        if name in _AUDIO_BOUNDS:
            try:
                value = float(value)
            except ValueError:
                raise ConfigError(f"{env_name} must be a number") from None
        _validate_audio_field(name, value, env_name)
        env_values[name] = value
    _apply_audio_layer(values, env_values)
    _apply_audio_layer(values, {name: value for name, value in overrides.items() if value is not None})
    return AudioMixConfig(**values)


def sanitize_audio_config_for_report(cfg: AudioMixConfig) -> dict[str, Any]:
    """Serialize the validated, finite mix settings as JSON-safe metadata."""
    return asdict(cfg)


def _is_index_endpoint(url: str) -> bool:
    return urlsplit(url).hostname == "index-translate.bilibili.com"


def _model_supports_temperature(model_name: str) -> bool:
    low = (model_name or "").strip().lower()
    base = low.rsplit("/", 1)[-1]
    return not (low.startswith("anycodex/") or re.match(r"^(?:gpt-6|o1|o3|o4)(?:[-.]|$)", base))


def _normalize_chat_url(url: str) -> str:
    clean = (url or "").strip().rstrip("/")
    if not clean:
        return INDEX_API_URL
    parts = urlsplit(clean)
    path = parts.path.rstrip("/")
    if not path.endswith("/chat/completions"):
        path += "/chat/completions"
    return urlunsplit((parts.scheme, parts.netloc, path, parts.query, parts.fragment))


def _resolve_role(
    role: str, app_config: AppConfig | None, explicit: dict[str, Any],
    *, inherited_url: str | None = None, inherited_key: str | None = None,
) -> LLMConfig | None:
    app = app_config if app_config is not None else AppConfig()
    table = getattr(app, role)
    unknown = explicit.keys() - ({f.name for f in fields(RoleConfig)} | {"api_key"})
    if unknown:
        raise ConfigError(f"Unknown {role} overrides: {', '.join(sorted(unknown))}")
    prefix = "YT2BILI_" + {"tier1": "LLM", "tier2": "TIER2", "fallback": "FALLBACK"}[role] + "_"

    def pick(name: str, default: Any = None) -> Any:
        if explicit.get(name) is not None:
            value = explicit[name]
        elif os.environ.get(prefix + name.upper(), "").strip():
            value = os.environ[prefix + name.upper()].strip()
            if name in _BOOL_FIELDS:
                if value.lower() not in ("true", "false", "1", "0"):
                    raise ConfigError(f"{prefix}{name.upper()} must be true/false or 1/0")
                value = value.lower() in ("true", "1")
            elif name in _POSITIVE_INTS or name == "max_tokens_offset":
                try:
                    value = int(value)
                except ValueError:
                    raise ConfigError(f"{prefix}{name.upper()} must be an integer") from None
            elif name in ("timeout", "temperature"):
                try:
                    value = float(value)
                except ValueError:
                    raise ConfigError(f"{prefix}{name.upper()} must be a number") from None
        else:
            value = getattr(table, name, None)
            if value is None:
                value = default
        if value is not None:
            _validate_field(name, value, f"{role}.{name}")
        return value

    default_model = {"tier1": TRANSLATE_MODEL, "tier2": "", "fallback": HOMURA_MODEL}[role]
    model = pick("model", default_model).strip()
    url = pick("base_url", "" if role == "tier2" else INDEX_API_URL).strip()
    if role == "tier2":
        if not pick("enabled", True) or not model:
            return None
        url = url or (inherited_url or "")
        # Old resolve_tier2_config callers without a Tier-1 URL remain disabled.
        if not url:
            return None
    url = _normalize_chat_url(url)
    model = model or default_model
    key_env = pick("api_key_env", "")
    if explicit.get("api_key") is not None:
        key = explicit["api_key"].strip()
    elif explicit.get("api_key_env") is not None:
        key = os.environ.get(explicit["api_key_env"], "").strip()
    elif os.environ.get(prefix + "API_KEY", "").strip():
        key = os.environ[prefix + "API_KEY"].strip()
    elif key_env:
        key = os.environ.get(key_env, "").strip()
    else:
        key = (inherited_key or "") if role == "tier2" else ""
    is_index = _is_index_endpoint(url)
    params = {f.name: pick(f.name) for f in fields(StageLLMParams)}
    stages = dict(app.stages)
    # CLI/environment settings also outrank file stage overrides.
    priority_params = {
        name: value for name, value in params.items()
        if explicit.get(name) is not None or os.environ.get(prefix + name.upper(), "").strip()
    }
    for name, stage_params in stages.items():
        stages[name] = replace(stage_params, **priority_params)
    extra_body = explicit.get("extra_body", table.extra_body)
    validate_extra_body(extra_body, f"{role}.extra_body")
    return LLMConfig(
        base_url=url, api_key=key, model=model,
        timeout=pick("timeout", 90 if role == "tier2" else 60),
        user_agent=pick("user_agent", INDEX_USER_AGENT if is_index else "yt2bili-proto/1.0"),
        supports_temperature=pick("supports_temperature", _model_supports_temperature(model)),
        enable_thinking_false=pick("enable_thinking_false", is_index),
        extra_body=dict(extra_body), stage_overrides=stages, **params,
    )


def resolve_llm_config(
    base_url: str | None = None, api_key: str | None = None, model: str | None = None,
    *, timeout: float | None = None, app_config: AppConfig | None = None,
) -> LLMConfig:
    if app_config is None:
        # Preserve legacy direct-call handling of blank strings.
        base_url = base_url.strip() or None if base_url is not None else None
        api_key = api_key.strip() or None if api_key is not None else None
        model = model.strip() or None if model is not None else None
    return _resolve_role("tier1", app_config, dict(base_url=base_url, api_key=api_key, model=model, timeout=timeout))


def resolve_tier2_config(
    *, tier2_base_url: str | None = None, tier2_api_key: str | None = None,
    tier2_model: str | None = None, fallback_base_url: str | None = None,
    fallback_api_key: str | None = None, timeout: float | None = None,
    app_config: AppConfig | None = None, enabled: bool | None = None,
) -> LLMConfig | None:
    if app_config is None:
        tier2_base_url = tier2_base_url.strip() or None if tier2_base_url is not None else None
        tier2_api_key = tier2_api_key.strip() or None if tier2_api_key is not None else None
        tier2_model = tier2_model.strip() or None if tier2_model is not None else None
    elif fallback_base_url is None:
        tier1 = resolve_llm_config(app_config=app_config)
        fallback_base_url = tier1.base_url
        if fallback_api_key is None:
            fallback_api_key = tier1.api_key
    return _resolve_role(
        "tier2", app_config, dict(base_url=tier2_base_url, api_key=tier2_api_key, model=tier2_model, timeout=timeout, enabled=enabled),
        inherited_url=fallback_base_url, inherited_key=fallback_api_key,
    )


def resolve_fallback_config(
    *, base_url: str | None = None, api_key: str | None = None, model: str | None = None,
    app_config: AppConfig | None = None,
) -> LLMConfig:
    return _resolve_role("fallback", app_config, dict(base_url=base_url, api_key=api_key, model=model))


def resolve_app_llm_configs(
    app_config: AppConfig, overrides: dict[str, dict[str, Any]] | None = None,
) -> tuple[LLMConfig, LLMConfig | None, LLMConfig]:
    """Resolve CLI overrides over environment and TOML, then Tier-2 inheritance."""
    explicit = overrides or {}
    tier1 = _resolve_role("tier1", app_config, explicit.get("tier1", {}))
    tier2 = _resolve_role(
        "tier2", app_config, explicit.get("tier2", {}),
        inherited_url=tier1.base_url, inherited_key=tier1.api_key,
    )
    fallback = _resolve_role("fallback", app_config, explicit.get("fallback", {}))
    return tier1, tier2, fallback


def resolve_stage_params(cfg: LLMConfig, stage: str, cue_count: int = 1) -> StageLLMParams:
    canonical = STAGE_ALIASES.get(stage, stage)
    defaults = STAGE_DEFAULTS.get(canonical, StageLLMParams(max_tokens=2400, temperature=0.1, retries=3))
    if canonical == "translate_block" and not _is_index_endpoint(cfg.base_url):
        defaults = replace(defaults, max_batch_size=24)
    if canonical in ("translate_block", "reflect_polish") and cue_count == 1:
        defaults = replace(defaults, retries=3)
    values = asdict(defaults)
    for source in (cfg, cfg.stage_overrides.get(canonical, StageLLMParams())):
        for name in values:
            value = getattr(source, name)
            if value is not None:
                values[name] = value
    return StageLLMParams(**values)


def stage_call_kwargs(cfg: LLMConfig, stage: str, cue_count: int = 1) -> dict[str, Any]:
    params = resolve_stage_params(cfg, stage, cue_count)
    budget = params.max_tokens
    if params.max_tokens_per_cue is not None:
        budget = max(budget, cue_count * params.max_tokens_per_cue + (params.max_tokens_offset or 0))
    if params.max_tokens_cap is not None:
        budget = min(budget, params.max_tokens_cap)
    return dict(max_tokens=budget, temperature=params.temperature, retries=params.retries)


def sanitize_llm_config_for_report(cfg: LLMConfig) -> dict[str, Any]:
    """Allowlist metadata. Drop credentials, URL userinfo/query, and request extras."""
    parts = urlsplit(cfg.base_url)
    host = parts.hostname or ""
    if ":" in host:
        host = f"[{host}]"
    if parts.port is not None:
        host += f":{parts.port}"
    safe_url = urlunsplit((parts.scheme, host, parts.path, "", ""))
    if cfg.api_key:
        safe_url = safe_url.replace(cfg.api_key, "[redacted]")
    return {
        "model": cfg.model.replace(cfg.api_key, "[redacted]") if cfg.api_key else cfg.model,
        "base_url": safe_url,
        "timeout": cfg.timeout,
        "supports_temperature": cfg.supports_temperature,
        "enable_thinking_false": cfg.enable_thinking_false,
        **{f.name: getattr(cfg, f.name) for f in fields(StageLLMParams)},
        "stages": {name: asdict(params) for name, params in cfg.stage_overrides.items()},
    }


def sanitize_llm_error(message: str, cfg: LLMConfig) -> str:
    """Redact credentials echoed by providers before errors reach logs/reports."""
    parts = urlsplit(cfg.base_url)
    for secret in (cfg.api_key, parts.username, parts.password, parts.query, parts.fragment):
        if secret:
            message = message.replace(secret, "[redacted]")
    return re.sub(r"(?i)authorization[^\r\n]*", "[redacted header]", message)
