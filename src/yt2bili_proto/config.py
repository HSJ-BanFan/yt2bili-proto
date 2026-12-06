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


THINKING_LEVELS = ("auto", "off", "on", "minimal", "low", "medium", "high", "xhigh", "max")
THINKING_PROTOCOLS = ("auto", "openai_effort", "openrouter", "chat_template", "deepseek_thinking", "none")
_PROTOCOL_SUPPORTED_LEVELS: dict[str, tuple[str, ...]] = {
    "openai_effort": ("off", "minimal", "low", "medium", "high", "xhigh", "max"),
    "openrouter": ("off", "on", "minimal", "low", "medium", "high", "xhigh", "max"),
    "chat_template": ("off", "on"),
    "deepseek_thinking": ("off", "on"),
    "none": (),
    "unknown": (),
}
_ROLE_STAGES: dict[str, tuple[str, ...]] = {
    "tier1": ("glossary", "glossary_pass0_global", "enrich_glossary", "translate_block",
              "translate_fallback_single", "reflect_polish", "tier1_term_repair"),
    "tier2": ("glossary_pass0_global", "batch_surgical_rewrite", "batch_group_rewrite", "semantic_review"),
    "fallback": ("timing_fallback",),
}
_EXTRA_BODY_THINKING_KEYS = {"reasoning_effort", "reasoning", "thinking"}


class ConfigError(ValueError):
    """Invalid application configuration."""


class LLMRequestRejectedError(RuntimeError):
    """Provider request parameters were rejected; do not silently fall back."""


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
    thinking_level: str | None = None
    max_concurrency: int | None = None
    timeout: float | None = None


@dataclass(frozen=True)
class RoleConfig(StageLLMParams):
    base_url: str | None = None
    model: str | None = None
    api_key_env: str | None = None
    supports_temperature: bool | None = None
    enable_thinking_false: bool | None = None
    thinking_protocol: str | None = None
    user_agent: str | None = None
    enabled: bool | None = None
    extra_body: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SourceCaptionConfig:
    sidecar: str | None = None
    provenance: str = "auto"
    enabled: bool = True

    def __post_init__(self):
        if self.sidecar is not None and (not isinstance(self.sidecar, str) or not self.sidecar.strip()):
            raise ConfigError("source_caption.sidecar must be a nonempty path")
        if self.provenance not in ("manual", "auto"):
            raise ConfigError("source_caption.provenance must be manual or auto")
        if type(self.enabled) is not bool:
            raise ConfigError("source_caption.enabled must be boolean")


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
    profile: dict[str, Any] = field(default_factory=dict)
    channels: dict[str, Any] = field(default_factory=dict)
    default_channel: str | None = None
    production: dict[str, dict[str, Any]] = field(default_factory=dict)
    project_root: Path | None = field(default=None, compare=False)
    source_caption: SourceCaptionConfig = field(default_factory=SourceCaptionConfig)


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
    thinking_level: str | None = None
    thinking_protocol: str = "auto"
    enable_thinking_false_explicit: bool = False
    max_concurrency: int | None = None

    def __repr__(self) -> str:
        return f"LLMConfig({sanitize_llm_config_for_report(self)!r})"


# Preserve stage behavior, including v0.5.1 Tier-2 reasoning headroom and adaptive budgets.
STAGE_DEFAULTS = {
    "glossary": StageLLMParams(max_tokens=1400, temperature=0.1, retries=3),
    "glossary_pass0_global": StageLLMParams(max_tokens=2600, temperature=0.1, retries=2),
    "tier1_term_repair": StageLLMParams(
        max_tokens=480, max_tokens_per_cue=180, temperature=0.1, retries=1, timeout=18.0,
    ),
    "enrich_glossary": StageLLMParams(max_tokens=1600, temperature=0.1, retries=2),
    "translate_block": StageLLMParams(
        max_tokens=1600, max_tokens_per_cue=170, max_tokens_offset=360,
        max_tokens_cap=6144, temperature=0.15, retries=2, max_batch_size=6,
    ),
    "translate_fallback_single": StageLLMParams(max_tokens=256, temperature=0.1, retries=3),
    "reflect_polish": StageLLMParams(max_tokens=1800, temperature=0.15, retries=2, max_batch_size=8),
    "batch_surgical_rewrite": StageLLMParams(
        max_tokens=8192, max_tokens_per_cue=600, max_tokens_cap=16384,
        temperature=0.15, retries=2, max_batch_size=10,
    ),
    "batch_group_rewrite": StageLLMParams(
        max_tokens=8192, max_tokens_per_cue=600, max_tokens_cap=16384,
        temperature=0.15, retries=2, max_cues_per_batch=12, max_concurrency=2,
    ),
    "timing_fallback": StageLLMParams(max_tokens=220, temperature=0.15, retries=3),
    "semantic_review": StageLLMParams(max_tokens=4096, max_tokens_per_cue=600,
        max_tokens_cap=16384, temperature=0.1, retries=1, max_batch_size=6),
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
    "max_tokens", "max_tokens_per_cue", "max_tokens_cap", "retries", "max_batch_size", "max_cues_per_batch", "max_concurrency",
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
    elif name == "thinking_level":
        valid = isinstance(value, str) and value in THINKING_LEVELS
    elif name == "thinking_protocol":
        valid = isinstance(value, str) and value in THINKING_PROTOCOLS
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
    """Load a hermetic explicit file, or overlay local discovery on project TOML."""
    env_path = os.environ.get("YT2BILI_CONFIG", "").strip()
    required = config_path is not None or bool(env_path)
    paths = ([Path(config_path if config_path is not None else env_path)] if required
             else [Path("yt2bili.toml"), Path("yt2bili.local.toml")])
    merged: dict[str, Any] = {}
    audio_values = asdict(AudioMixConfig())
    audio_fields: set[str] = set()
    has_audio = False
    app = AppConfig()
    for path in paths:
        try:
            with path.open("rb") as stream:
                raw = tomllib.load(stream)
        except FileNotFoundError:
            if required:
                raise FileNotFoundError(f"LLM configuration file not found: {path}") from None
            continue
        except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
            raise ConfigError(f"Invalid TOML in {path}: {exc}") from exc
        # Validate each source before overlaying: a local override cannot hide an
        # invalid lower-layer value or a forbidden credential field.
        _app_config_from_raw(raw, path)
        merged = _merge_config_tables(merged, raw)
        app = _app_config_from_raw(merged, path)
        if "audio" in raw:
            has_audio = True
            layer = _app_audio_table(raw["audio"])
            audio_fields.update(layer)
            _apply_audio_layer(audio_values, layer)
    if has_audio:
        app = replace(app, audio=AudioMixConfig(**audio_values), _audio_fields=frozenset(audio_fields))
    return app


def _merge_config_tables(lower: dict[str, Any], upper: dict[str, Any]) -> dict[str, Any]:
    merged = dict(lower)
    for key, value in upper.items():
        previous = merged.get(key)
        merged[key] = (_merge_config_tables(previous, value)
                       if isinstance(previous, dict) and isinstance(value, dict) else value)
    return merged


def _app_audio_table(raw: Any) -> dict[str, Any]:
    table = dict(_table(raw, _AUDIO_FIELDS | {"audio_consistency"}, "audio"))
    consistency = table.pop("audio_consistency", "global")
    if consistency not in ("global", "chunk", "per-chunk"):
        raise ConfigError("audio.audio_consistency: expected global, chunk, or per-chunk")
    if table.get("bgm_mode") == "dub-only":
        table["bgm_mode"] = "none"
    return _audio_table(table, "audio")


@dataclass(frozen=True)
class RuntimeConfig:
    """Resolved account-independent production settings and optional Channel."""

    style_profile: Any
    channel: Any
    audio: AudioMixConfig
    audio_consistency: str
    tone_active: bool = False
    profile_explicit: bool = False


def resolve_runtime_config(app: AppConfig | None = None, *, profile: str | None = None,
                           channel: str | None = None, overrides: dict[str, dict[str, Any]] | None = None,
                           audio_overrides: dict[str, Any] | None = None) -> RuntimeConfig:
    """CLI > ENV > local TOML > project TOML > Channel policy > Style Profile.

    Channel controls publishing policy only; it cannot change production aesthetics.
    No cookie reference is opened during resolution.
    """
    from .profiles import ProfileConfigError, resolve_style_profile

    app = app or AppConfig()
    overrides = overrides or {}
    profile_ref = profile or os.environ.get("YT2BILI_PROFILE", "").strip() or app.profile.get("path") or app.profile.get("name")
    style = resolve_style_profile(profile_ref or "tech_walkthrough", project_root=app.project_root)
    selected = channel or os.environ.get("YT2BILI_CHANNEL", "").strip() or app.default_channel
    if selected is not None and selected not in app.channels:
        raise ConfigError(f"Channel not found: {selected}")
    selected_channel = app.channels.get(selected)
    updated = {}
    try:
        for section in ("tts", "sync", "subtitle", "tone", "cover", "publish"):
            attr = "publish_defaults" if section == "publish" else section
            original = getattr(style, attr)
            values = asdict(original)
            values.update(app.production.get(section, {}))
            for item in fields(original):
                raw = os.environ.get(f"YT2BILI_{section.upper()}_{item.name.upper()}")
                if raw is None:
                    continue
                default = getattr(original, item.name)
                if type(default) is bool:
                    if raw.lower() not in ("true", "false", "1", "0"):
                        raise ConfigError(f"{section}.{item.name}: expected boolean environment value")
                    value = raw.lower() in ("true", "1")
                elif type(default) is int:
                    value = int(raw)
                elif type(default) is float:
                    value = float(raw)
                elif isinstance(default, (tuple, list, dict)):
                    import json
                    value = json.loads(raw)
                else:
                    value = raw
                values[item.name] = value
            values.update({k: v for k, v in overrides.get(section, {}).items() if v is not None})
            updated[attr] = type(original)(**values)
        style = replace(style, **updated)
    except (ProfileConfigError, TypeError, ValueError) as exc:
        raise ConfigError(str(exc)) from exc
    # v0.5.x used automatic BGM detection without an explicit Style Profile.
    # Preserve that default while named Style Profiles use their declared routing.
    profile_audio = style.audio if profile_ref else replace(style.audio, bgm_mode="auto")
    audio = resolve_audio_mix_config(app_config=app, profile_audio=profile_audio, **(audio_overrides or {}))
    consistency = app.production.get("audio", {}).get("audio_consistency", style.audio.audio_consistency)
    consistency = os.environ.get("YT2BILI_AUDIO_CONSISTENCY", consistency)
    consistency = overrides.get("audio", {}).get("audio_consistency", consistency)
    if consistency not in ("global", "chunk", "per-chunk"):
        raise ConfigError("audio_consistency: expected global or per-chunk")
    return RuntimeConfig(style, selected_channel, audio, "per-chunk" if consistency == "chunk" else consistency,
                         bool(profile_ref) or "tone" in app.production or bool(overrides.get("tone"))
                         or any(name.startswith("YT2BILI_TONE_") for name in os.environ), bool(profile_ref))


def _app_config_from_raw(raw: dict[str, Any], path: Path) -> AppConfig:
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
        _table(raw, {"llm", "audio", "profile", "channels", "default_channel", "tts", "sync",
                     "subtitle", "tone", "cover", "publish", "source_caption"}, "config")
        caption = SourceCaptionConfig(**_table(raw.get("source_caption", {}),
            {f.name for f in fields(SourceCaptionConfig)}, "source_caption"))
        from .profiles import (ChannelConfig, ChannelsConfig, ProfileConfigError,
                               TTSProfileConfig, SyncProfileConfig, SubtitleProfileConfig,
                               ToneCardConfig, CoverProfileConfig, PublishDefaultsConfig)
        profile = _table(raw.get("profile", {}), {"name", "path"}, "profile")
        if len(profile) > 1 or any(not isinstance(v, str) or not v.strip() for v in profile.values()):
            raise ConfigError("profile: specify one nonempty name or path")
        channels = {}
        channel_tables = raw.get("channels", {})
        if not isinstance(channel_tables, dict):
            raise ConfigError("channels must be a table")
        try:
            for name, values in channel_tables.items():
                table = _table(values, {f.name for f in fields(ChannelConfig)} - {"name"}, f"channels.{name}")
                channels[name] = ChannelConfig(name=name, **table)
            ChannelsConfig(channels, raw.get("default_channel"))
            production = {}
            for name, cls in (("tts", TTSProfileConfig), ("sync", SyncProfileConfig),
                              ("subtitle", SubtitleProfileConfig), ("tone", ToneCardConfig),
                              ("cover", CoverProfileConfig), ("publish", PublishDefaultsConfig)):
                if name in raw:
                    table = _table(raw[name], {f.name for f in fields(cls)}, name)
                    cls(**table)
                    production[name] = table
        except ProfileConfigError as exc:
            raise ConfigError(str(exc)) from exc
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
            allowed = {key for key, val in asdict(STAGE_DEFAULTS[canonical]).items() if val is not None} | {"thinking_level"}
            # A cap or offset can be added to any adaptive token budget.
            if "max_tokens_per_cue" in allowed:
                allowed |= {"max_tokens_cap", "max_tokens_offset"}
            stages[canonical] = StageLLMParams(**_table(values, allowed, f"llm.stages.{name}"))
        audio_raw = _app_audio_table(raw["audio"]) if "audio" in raw else None
        if "audio" in raw and "audio_consistency" in raw["audio"]:
            production["audio"] = {"audio_consistency": raw["audio"]["audio_consistency"]}
        audio_values = asdict(AudioMixConfig())
        if audio_raw is not None:
            _apply_audio_layer(audio_values, audio_raw)
        return AppConfig(
            **roles, stages=stages,
            audio=AudioMixConfig(**audio_values) if audio_raw is not None else None,
            _audio_fields=frozenset(audio_raw) if audio_raw is not None else None,
            profile=profile, channels=channels, default_channel=raw.get("default_channel"),
            production=production, project_root=path.resolve().parent,
            source_caption=caption,
        )
    except ConfigError as exc:
        raise ConfigError(f"{path}: {exc}") from exc


def resolve_audio_mix_config(
    *, app_config: AppConfig | None = None, profile_audio: Any = None, **overrides: Any,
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
    if profile_audio is not None:
        values.update(asdict(profile_audio.to_audio_mix_config()))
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


def detect_thinking_protocol(base_url: str, configured_protocol: str | None = "auto") -> str:
    """Resolve the thinking wire protocol conservatively from explicit override or known hosts only.

    Never guesses a gateway's wire protocol from model names. Unrecognized hosts resolve to "unknown".
    """
    proto = (configured_protocol or "auto").strip()
    if proto != "auto":
        if proto not in THINKING_PROTOCOLS:
            raise ConfigError(f"Invalid thinking_protocol: {proto!r}")
        return proto
    host = (urlsplit(base_url or "").hostname or "").lower()
    if host == "index-translate.bilibili.com":
        return "chat_template"
    if host in ("api.openai.com", "generativelanguage.googleapis.com"):
        return "openai_effort"
    if host == "openrouter.ai" or host.endswith(".openrouter.ai"):
        return "openrouter"
    if host == "api.deepseek.com":
        return "deepseek_thinking"
    return "unknown"


def _extra_body_thinking_conflicts(extra_body: dict[str, Any]) -> list[str]:
    """Return any thinking-related keys present in extra_body."""
    found: list[str] = []
    for key, val in (extra_body or {}).items():
        low = key.lower()
        if low in _EXTRA_BODY_THINKING_KEYS:
            found.append(key)
        elif low == "chat_template_kwargs" and isinstance(val, dict):
            if any(isinstance(k, str) and k.lower() == "enable_thinking" for k in val):
                found.append(f"{key}.enable_thinking")
        elif low == "google" and isinstance(val, dict):
            if any(isinstance(k, str) and k.lower() == "thinking_config" for k in val):
                found.append(f"{key}.thinking_config")
    return found


def _validate_known_model_thinking_level(model: str, protocol: str, level: str) -> None:
    """Reject documented model-level restrictions without claiming exhaustive model coverage."""
    base = (model or "").strip().lower().rsplit("/", 1)[-1]
    if not base:
        return
    if protocol in ("openai_effort", "openrouter"):
        if level == "off" and re.match(r"^(?:o1|o3|o4)(?:[-.]|$)", base):
            raise ConfigError(
                f"model {model!r} requires reasoning and does not support thinking_level='off'"
            )
        if re.match(r"^gpt-5-pro(?:[-.]|$)", base) and level != "high":
            raise ConfigError(
                f"model {model!r} only supports thinking_level='high' (got {level!r})"
            )
    if protocol in ("deepseek_thinking", "openrouter", "openai_effort"):
        if level == "off" and re.match(r"^(?:deepseek-r1|deepseek-reasoner)(?:[-.]|$)", base):
            raise ConfigError(
                f"model {model!r} requires reasoning and does not support thinking_level='off'"
            )


def resolve_thinking_payload(cfg: LLMConfig, stage: str = "translate") -> dict[str, Any]:
    """Return the provider wire payload fields for thinking settings, or raise ConfigError on conflict/unsupported level."""
    _validate_field("thinking_protocol", cfg.thinking_protocol, "thinking_protocol")
    if cfg.thinking_level is not None:
        _validate_field("thinking_level", cfg.thinking_level, "thinking_level")
    canonical_stage = STAGE_ALIASES.get(stage, stage)
    direct_stage = cfg.stage_overrides.get(canonical_stage)
    if direct_stage is not None and direct_stage.thinking_level is not None:
        _validate_field("thinking_level", direct_stage.thinking_level, f"{canonical_stage}.thinking_level")
    stage_params = resolve_stage_params(cfg, stage)
    level = stage_params.thinking_level
    if level is not None:
        _validate_field("thinking_level", level, f"{canonical_stage}.thinking_level")

    protocol = detect_thinking_protocol(cfg.base_url, cfg.thinking_protocol)

    if cfg.thinking_protocol == "none" and cfg.enable_thinking_false_explicit and cfg.enable_thinking_false:
        raise ConfigError("enable_thinking_false=true conflicts with thinking_protocol='none'")

    if cfg.enable_thinking_false_explicit and (cfg.thinking_level is not None or (direct_stage is not None and direct_stage.thinking_level is not None)):
        raise ConfigError(
            f"enable_thinking_false conflicts with explicit thinking_level={level!r}; "
            "remove enable_thinking_false and configure thinking_level alone"
        )

    if level is not None and level != "auto":
        conflicts = _extra_body_thinking_conflicts(cfg.extra_body)
        if conflicts:
            raise ConfigError(
                f"extra_body thinking parameter(s) ({', '.join(conflicts)}) conflict with "
                f"explicit thinking_level={level!r}; configure only one"
            )
        if protocol == "unknown":
            raise ConfigError(
                f"Cannot apply thinking_level={level!r} because endpoint thinking protocol is 'unknown'. "
                "Set thinking_protocol explicitly (openai_effort, openrouter, chat_template, deepseek_thinking) "
                "or pass provider-specific parameters via extra_body."
            )
        if protocol == "none":
            raise ConfigError(f"Cannot apply thinking_level={level!r} when thinking_protocol='none'")
        supported = _PROTOCOL_SUPPORTED_LEVELS[protocol]
        if level not in supported:
            raise ConfigError(
                f"thinking_level={level!r} is not supported by thinking_protocol={protocol!r}; "
                f"supported levels: {', '.join(supported)}"
            )
        _validate_known_model_thinking_level(cfg.model, protocol, level)
        if protocol == "openai_effort":
            return {"reasoning_effort": "none" if level == "off" else level}
        if protocol == "openrouter":
            if level == "off":
                return {"reasoning": {"enabled": False}}
            if level == "on":
                return {"reasoning": {"enabled": True}}
            return {"reasoning": {"effort": level}}
        if protocol == "chat_template":
            return {"chat_template_kwargs": {"enable_thinking": level == "on"}}
        if protocol == "deepseek_thinking":
            return {"thinking": {"type": "enabled" if level == "on" else "disabled"}}

    # level is None or "auto": preserve legacy Index behavior cleanly.
    if cfg.thinking_protocol != "none" and cfg.enable_thinking_false and _is_index_endpoint(cfg.base_url):
        if any(k.lower() == "chat_template_kwargs" for k in (cfg.extra_body or {})):
            raise ConfigError(
                "extra_body.chat_template_kwargs conflicts with enable_thinking_false=true on Index endpoint; "
                "set enable_thinking_false=false or thinking_protocol='none' to manage chat_template_kwargs via extra_body"
            )
        return {"chat_template_kwargs": {"enable_thinking": False}}
    return {}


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
    inherited_protocol: str | None = None,
    filter_role_stages: bool = False,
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
    used_inherited_url = False
    if role == "tier2":
        if not pick("enabled", True) or not model:
            return None
        if not url:
            url = inherited_url or ""
            used_inherited_url = bool(url)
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
    params = {f.name: pick(f.name) for f in fields(StageLLMParams) if f.name != "timeout"}
    role_stages = _ROLE_STAGES[role]
    if filter_role_stages:
        stages = {name: stage_params for name, stage_params in app.stages.items() if name in role_stages}
    else:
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
    enable_thinking_false_explicit = (
        explicit.get("enable_thinking_false") is not None
        or bool(os.environ.get(prefix + "ENABLE_THINKING_FALSE", "").strip())
        or table.enable_thinking_false is not None
    )
    default_protocol = (inherited_protocol or "auto") if (role == "tier2" and used_inherited_url) else "auto"
    thinking_protocol = pick("thinking_protocol", default_protocol)
    cfg = LLMConfig(
        base_url=url, api_key=key, model=model,
        timeout=pick("timeout", 90 if role == "tier2" else 60),
        user_agent=pick("user_agent", INDEX_USER_AGENT if is_index else "yt2bili-proto/1.0"),
        supports_temperature=pick("supports_temperature", _model_supports_temperature(model)),
        enable_thinking_false=pick("enable_thinking_false", is_index),
        extra_body=dict(extra_body), stage_overrides=stages,
        thinking_protocol=thinking_protocol,
        enable_thinking_false_explicit=enable_thinking_false_explicit,
        **params,
    )
    # Fail fast on unsupported thinking levels, unknown endpoints, or parameter conflicts.
    resolve_thinking_payload(cfg, "__role__")
    for stage_name in _ROLE_STAGES[role]:
        resolve_thinking_payload(cfg, stage_name)
    return cfg


def resolve_llm_config(
    base_url: str | None = None, api_key: str | None = None, model: str | None = None,
    *, timeout: float | None = None, app_config: AppConfig | None = None,
) -> LLMConfig:
    if app_config is None:
        # Preserve legacy direct-call handling of blank strings.
        base_url = base_url.strip() or None if base_url is not None else None
        api_key = api_key.strip() or None if api_key is not None else None
        model = model.strip() or None if model is not None else None
    cfg = _resolve_role("tier1", app_config, dict(base_url=base_url, api_key=api_key, model=model, timeout=timeout))
    if cfg is None:
        raise RuntimeError("tier1 role unexpectedly resolved to None")
    return cfg


def resolve_tier2_config(
    *, tier2_base_url: str | None = None, tier2_api_key: str | None = None,
    tier2_model: str | None = None, fallback_base_url: str | None = None,
    fallback_api_key: str | None = None, timeout: float | None = None,
    app_config: AppConfig | None = None, enabled: bool | None = None,
) -> LLMConfig | None:
    inherited_protocol: str | None = None
    if app_config is None:
        tier2_base_url = tier2_base_url.strip() or None if tier2_base_url is not None else None
        tier2_api_key = tier2_api_key.strip() or None if tier2_api_key is not None else None
        tier2_model = tier2_model.strip() or None if tier2_model is not None else None
    elif fallback_base_url is None:
        tier1 = resolve_llm_config(app_config=app_config)
        fallback_base_url = tier1.base_url
        if fallback_api_key is None:
            fallback_api_key = tier1.api_key
        inherited_protocol = tier1.thinking_protocol
    return _resolve_role(
        "tier2", app_config, dict(base_url=tier2_base_url, api_key=tier2_api_key, model=tier2_model, timeout=timeout, enabled=enabled),
        inherited_url=fallback_base_url, inherited_key=fallback_api_key,
        inherited_protocol=inherited_protocol,
    )


def resolve_fallback_config(
    *, base_url: str | None = None, api_key: str | None = None, model: str | None = None,
    app_config: AppConfig | None = None,
) -> LLMConfig:
    cfg = _resolve_role("fallback", app_config, dict(base_url=base_url, api_key=api_key, model=model))
    if cfg is None:
        raise RuntimeError("fallback role unexpectedly resolved to None")
    return cfg


def resolve_app_llm_configs(
    app_config: AppConfig, overrides: dict[str, dict[str, Any]] | None = None,
) -> tuple[LLMConfig, LLMConfig | None, LLMConfig]:
    """Resolve CLI overrides over environment and TOML, then Tier-2 inheritance."""
    explicit = overrides or {}
    tier1 = _resolve_role("tier1", app_config, explicit.get("tier1", {}), filter_role_stages=True)
    if tier1 is None:
        raise RuntimeError("tier1 role unexpectedly resolved to None")
    tier2 = _resolve_role(
        "tier2", app_config, explicit.get("tier2", {}),
        inherited_url=tier1.base_url, inherited_key=tier1.api_key,
        inherited_protocol=tier1.thinking_protocol,
        filter_role_stages=True,
    )
    fallback = _resolve_role("fallback", app_config, explicit.get("fallback", {}), filter_role_stages=True)
    if fallback is None:
        raise RuntimeError("fallback role unexpectedly resolved to None")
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
            if name == "timeout" and source is cfg and values[name] is not None:
                continue
            if value is not None:
                values[name] = value
    if values["timeout"] is not None:
        _validate_field("timeout", values["timeout"], f"{canonical}.timeout")
    return StageLLMParams(**values)


def stage_call_kwargs(cfg: LLMConfig, stage: str, cue_count: int = 1) -> dict[str, Any]:
    params = resolve_stage_params(cfg, stage, cue_count)
    budget = params.max_tokens
    if params.max_tokens_per_cue is not None:
        budget = max(budget, cue_count * params.max_tokens_per_cue + (params.max_tokens_offset or 0))
    if params.max_tokens_cap is not None:
        budget = min(budget, params.max_tokens_cap)
    return dict(max_tokens=budget, temperature=params.temperature, retries=params.retries, timeout=params.timeout)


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
        "thinking_protocol": cfg.thinking_protocol,
        "resolved_thinking_protocol": detect_thinking_protocol(cfg.base_url, cfg.thinking_protocol),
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
