"""Account-independent Style Profiles and orthogonal Channel policy.

TOML tables use the same field names as the dataclasses. Omitted sections use
the existing tech walkthrough defaults. Built-ins are embedded as well as
published as editable TOML, so resolving them never depends on a checkout.
"""

from __future__ import annotations

import math
import re
import tomllib
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path, PureWindowsPath
from typing import Any

from .config import AUDIO_PRESETS, AudioMixConfig, ConfigError


class ProfileConfigError(ValueError):
    """Invalid Style Profile or Channel configuration."""


def _string(value: Any, location: str, *, empty: bool = False) -> None:
    if not isinstance(value, str) or (not empty and not value.strip()):
        raise ProfileConfigError(f"{location}: expected {'a string' if empty else 'a nonempty string'}")


def _choice(value: Any, choices: tuple[str, ...], location: str) -> None:
    if not isinstance(value, str) or value not in choices:
        raise ProfileConfigError(f"{location}: expected one of {', '.join(choices)}")


def _number(value: Any, low: float, high: float, location: str, *, integer: bool = False) -> None:
    valid = type(value) is int if integer else type(value) in (int, float)
    if not valid or not low <= value <= high:
        raise ProfileConfigError(f"{location}: expected {'an integer' if integer else 'a finite number'} in [{low}, {high}]")


def _boolean(value: Any, location: str) -> None:
    if type(value) is not bool:
        raise ProfileConfigError(f"{location}: expected a boolean")


def _strings(value: Any, location: str) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise ProfileConfigError(f"{location}: expected an array of strings")
    for item in value:
        _string(item, location)
    return tuple(value)


def _table(value: Any, allowed: set[str], location: str) -> dict[str, Any]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ProfileConfigError(f"{location}: expected a TOML table with string keys")
    unknown = value.keys() - allowed
    if unknown:
        raise ProfileConfigError(f"{location}: unknown fields/sections: {', '.join(sorted(unknown))}")
    return value


def _mapping(value: Any, location: str, *, integer: bool = False) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ProfileConfigError(f"{location}: expected a table")
    for key, item in value.items():
        _string(key, location)
        if integer:
            _number(item, 1, 2**31 - 1, f"{location}.{key}", integer=True)
        else:
            _string(item, f"{location}.{key}")
    return dict(value)


def _json_copy(value: Any, location: str) -> Any:
    if isinstance(value, dict):
        for key in value:
            _string(key, location)
        return {key: _json_copy(item, f"{location}.{key}") for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_copy(item, location) for item in value]
    if value is None or type(value) in (str, int, bool):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    raise ProfileConfigError(f"{location}: expected finite JSON-compatible data")


@dataclass(frozen=True)
class TTSProfileConfig:
    provider: str = "edge"
    voice: str = "tech"
    rate: str = "+0%"
    voice_sps: float = 4.55
    speaker_voices: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _string(self.provider, "tts.provider")
        _string(self.voice, "tts.voice")
        if not isinstance(self.rate, str) or not re.fullmatch(r"[+-]\d+%", self.rate):
            raise ProfileConfigError("tts.rate: expected a signed integer percentage, e.g. +6%")
        _number(int(self.rate[:-1]), -99, 100, "tts.rate")
        _number(self.voice_sps, 0.1, 30, "tts.voice_sps")
        object.__setattr__(self, "speaker_voices", _mapping(self.speaker_voices, "tts.speaker_voices"))


@dataclass(frozen=True)
class SyncProfileConfig:
    min_fill_ratio: float = 0.85
    comfort_tempo: float = 1.08
    min_tempo: float = 0.88
    max_tempo: float = 1.18
    max_slide_ms: int = 350
    pause_preserve_ms: int = 450
    timing_rewrite_enabled: bool = False
    rewrite_call_budget: int = 2
    rewrite_budget_seconds: float = 30.0

    def __post_init__(self) -> None:
        _number(self.min_fill_ratio, 0.01, 1, "sync.min_fill_ratio")
        _number(self.min_tempo, 0.5, 1, "sync.min_tempo")
        _number(self.comfort_tempo, 1, 2, "sync.comfort_tempo")
        _number(self.max_tempo, 1, 2, "sync.max_tempo")
        if not self.min_tempo <= self.comfort_tempo <= self.max_tempo:
            raise ProfileConfigError("sync: expected min_tempo <= comfort_tempo <= max_tempo")
        _number(self.max_slide_ms, 0, 5000, "sync.max_slide_ms", integer=True)
        _number(self.pause_preserve_ms, 0, 5000, "sync.pause_preserve_ms", integer=True)
        if not isinstance(self.timing_rewrite_enabled, bool):
            raise ProfileConfigError("sync.timing_rewrite_enabled must be boolean")
        _number(self.rewrite_call_budget, 0, 100, "sync.rewrite_call_budget", integer=True)
        _number(self.rewrite_budget_seconds, 0, 3600, "sync.rewrite_budget_seconds")


@dataclass(frozen=True)
class AudioProfileConfig:
    preset: str = "wilderness"
    bgm_mode: str = "duck-original"
    audio_consistency: str = "global"
    dub_weight: float | None = None
    orig_weight: float | None = None
    bgm_weight: float | None = None
    duck_threshold: float | None = None
    duck_ratio: float | None = None
    duck_attack_ms: float | None = None
    duck_release_ms: float | None = None
    duck_knee: float | None = None
    orig_vocal_cut_db: float | None = None
    target_lufs: float | None = None

    def __post_init__(self) -> None:
        _choice(self.preset, ("wilderness", "balanced", "subtle", "clean", "custom"), "audio.preset")
        _choice(self.bgm_mode, ("auto", "duck-original", "separate-cpu", "dub-only"), "audio.bgm_mode")
        _choice(self.audio_consistency, ("global", "chunk"), "audio.audio_consistency")
        self.to_audio_mix_config()

    def to_audio_mix_config(self) -> AudioMixConfig:
        """Apply the preset then explicit overrides, independent of environment.

        The legacy mixer calls dub-only routing 'none'. Phase 1B can use this
        adapter until it adopts the public Style Profile spelling.
        """
        values = asdict(AudioMixConfig())
        values.update(AUDIO_PRESETS[self.preset])
        values.update({key: item for key, item in asdict(self).items()
                       if key != "audio_consistency" and item is not None})
        if self.bgm_mode == "dub-only":
            values["bgm_mode"] = "none"
        try:
            return AudioMixConfig(**values)
        except ConfigError as exc:
            raise ProfileConfigError(str(exc)) from exc


@dataclass(frozen=True)
class SubtitleProfileConfig:
    mode: str = "zh_single"
    font_family: str = "Microsoft YaHei"
    zh_fontsize: int = 58
    en_fontsize: int = 31
    max_zh_width: float = 18.5
    max_en_width: float = 62.0
    sub_box: bool = False
    outline: float = 4.2
    shadow: float = 2.0
    margin_v: int = 52
    enable_term_notes: bool = True
    note_anchor: str = "top_left"
    note_margin_r: int = 540
    reading_cps: float = 0.0
    max_hold_ms: int = 800

    def __post_init__(self) -> None:
        _choice(self.mode, ("zh_single", "bilingual", "both", "none"), "subtitle.mode")
        _string(self.font_family, "subtitle.font_family")
        for name in ("zh_fontsize", "en_fontsize"):
            _number(getattr(self, name), 8, 200, f"subtitle.{name}", integer=True)
        for name in ("max_zh_width", "max_en_width"):
            _number(getattr(self, name), 1, 120, f"subtitle.{name}")
        for name in ("outline", "shadow"):
            _number(getattr(self, name), 0, 20, f"subtitle.{name}")
        for name in ("margin_v", "note_margin_r"):
            _number(getattr(self, name), 0, 1920, f"subtitle.{name}", integer=True)
        for name in ("sub_box", "enable_term_notes"):
            _boolean(getattr(self, name), f"subtitle.{name}")
        _choice(self.note_anchor, ("top_left", "top_right", "off"), "subtitle.note_anchor")
        _number(self.reading_cps, 0, 60, "subtitle.reading_cps")
        if 0 < self.reading_cps < 1:
            raise ProfileConfigError("subtitle.reading_cps must be 0 or at least 1")
        _number(self.max_hold_ms, 0, 800, "subtitle.max_hold_ms", integer=True)


@dataclass(frozen=True)
class ToneCardConfig:
    domain_hint: str = "软件工程与技术教程"
    persona: str = "清晰、自然的中文技术讲解者"
    glossary_mode: str = "keep_domain_terms"
    acronym_keep: tuple[str, ...] = ("AI", "API", "CLI", "PR", "DDD", "ADR")
    disfluency_policy: str = "dissolve"
    rules: tuple[str, ...] = ()
    few_shot_examples: tuple[dict[str, str], ...] = ()

    def __post_init__(self) -> None:
        _string(self.domain_hint, "tone.domain_hint", empty=True)
        _string(self.persona, "tone.persona")
        _choice(self.glossary_mode, ("keep_domain_terms", "localize_all", "bilingual_strict"), "tone.glossary_mode")
        _choice(self.disfluency_policy, ("dissolve", "preserve_rhythm"), "tone.disfluency_policy")
        for name in ("acronym_keep", "rules"):
            object.__setattr__(self, name, _strings(getattr(self, name), f"tone.{name}"))
        if not isinstance(self.few_shot_examples, (list, tuple)):
            raise ProfileConfigError("tone.few_shot_examples: expected an array of string tables")
        examples = []
        for example in self.few_shot_examples:
            if not example:
                raise ProfileConfigError("tone.few_shot_examples: examples cannot be empty")
            examples.append(_mapping(example, "tone.few_shot_examples"))
        object.__setattr__(self, "few_shot_examples", tuple(examples))


@dataclass(frozen=True)
class CoverProfileConfig:
    backend: str = "html_playwright"
    template: str = "tech_walkthrough"
    badge_text: str = "中文配音"
    safe_center_4_3: bool = True
    keyframe_strategy: str = "representative"

    def __post_init__(self) -> None:
        _choice(self.backend, ("html_playwright", "pillow_template", "vlm_rank", "external_gen"), "cover.backend")
        _string(self.template, "cover.template")
        _string(self.badge_text, "cover.badge_text", empty=True)
        _boolean(self.safe_center_4_3, "cover.safe_center_4_3")
        _string(self.keyframe_strategy, "cover.keyframe_strategy")


@dataclass(frozen=True)
class PublishDefaultsConfig:
    title_prefix: str = ""
    title_angles: tuple[str, ...] = ("核心问题", "操作收益", "关键概念")
    desc_structure: str = "summary_source_chapters"
    dynamic_hook_style: str = "question"
    default_tid: int = 231
    default_human_type2: int = 1011
    chapter_strategy: str = "native10_plus_pinned_full"

    def __post_init__(self) -> None:
        _string(self.title_prefix, "publish_defaults.title_prefix", empty=True)
        object.__setattr__(self, "title_angles", _strings(self.title_angles, "publish_defaults.title_angles"))
        for name in ("desc_structure", "dynamic_hook_style"):
            _string(getattr(self, name), f"publish_defaults.{name}")
        for name in ("default_tid", "default_human_type2"):
            _number(getattr(self, name), 1, 2**31 - 1, f"publish_defaults.{name}", integer=True)
        _choice(self.chapter_strategy, ("native10_plus_pinned_full", "native_only", "none"), "publish_defaults.chapter_strategy")


_SECTIONS = {
    "tts": TTSProfileConfig, "sync": SyncProfileConfig, "audio": AudioProfileConfig,
    "subtitle": SubtitleProfileConfig, "tone": ToneCardConfig,
    "cover": CoverProfileConfig, "publish_defaults": PublishDefaultsConfig,
}


@dataclass(frozen=True)
class StyleProfile:
    name: str
    version: str = "1.0"
    description: str = ""
    glossary_packs: tuple[str, ...] = ("base",)
    tts: TTSProfileConfig = field(default_factory=TTSProfileConfig)
    sync: SyncProfileConfig = field(default_factory=SyncProfileConfig)
    audio: AudioProfileConfig = field(default_factory=AudioProfileConfig)
    subtitle: SubtitleProfileConfig = field(default_factory=SubtitleProfileConfig)
    tone: ToneCardConfig = field(default_factory=ToneCardConfig)
    cover: CoverProfileConfig = field(default_factory=CoverProfileConfig)
    publish_defaults: PublishDefaultsConfig = field(default_factory=PublishDefaultsConfig)
    source_path: str | None = None

    def __post_init__(self) -> None:
        _string(self.name, "profile.name")
        _string(self.version, "profile.version")
        _string(self.description, "profile.description", empty=True)
        packs = _strings(self.glossary_packs, "profile.glossary_packs")
        for pack in packs:
            if any(ch in pack for ch in ("\n", "\r", "\0", ";", "=")) or "://" in pack:
                raise ProfileConfigError("profile.glossary_packs: expected pack names or local TOML paths")
        object.__setattr__(self, "glossary_packs", packs)
        if self.source_path is not None:
            _string(self.source_path, "profile.source_path")
        for name, cls in _SECTIONS.items():
            if not isinstance(getattr(self, name), cls):
                raise ProfileConfigError(f"profile.{name}: expected {cls.__name__}")


_SECRET_KEYS = {
    "sessdata", "bilijct", "dedeuserid", "cookie", "cookies", "cookiesraw",
    "cookieheader", "cookievalue", "authorization", "apikey", "password",
    "token", "accesstoken", "refreshtoken", "secret",
}
_SECRET_VALUE = re.compile(
    r"(?i)\b(?:SESSDATA|bili_jct|DedeUserID)\b|"
    r"\b(?:cookies?|cookies_raw|authorization|api_key|password|token|access_token|refresh_token|secret)\s*[\"']?\s*[:=]"
)


def _reject_secrets(value: Any, location: str) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ProfileConfigError(f"{location}: expected string keys")
            if re.sub(r"[^a-z0-9]", "", key.lower()) in _SECRET_KEYS:
                raise ProfileConfigError(f"{location}: plaintext credentials are forbidden; use cookie_file")
            _reject_secrets(key, location)
            _reject_secrets(item, location)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _reject_secrets(item, location)
    elif isinstance(value, str) and _SECRET_VALUE.search(value):
        raise ProfileConfigError(f"{location}: plaintext credentials are forbidden; use cookie_file")


@dataclass(frozen=True, repr=False)
class ChannelConfig:
    name: str
    platform: str = "bilibili"
    cookie_file: str | None = None
    copyright: int = 2
    allowed_tids: tuple[int, ...] = ()
    human_type2_map: dict[str, int] = field(default_factory=dict)
    collection_rules: tuple[dict[str, Any], ...] = ()
    visibility_gate: str = "two_step_private"
    attribution_footer: str = ""

    def __post_init__(self) -> None:
        _reject_secrets(asdict(self), "channel")
        _string(self.name, "channel.name")
        _string(self.platform, "channel.platform")
        if self.cookie_file is not None:
            _string(self.cookie_file, "channel.cookie_file")
            if any(char in self.cookie_file for char in ("=", ";", "\n", "\r", "\0")) or "://" in self.cookie_file:
                raise ProfileConfigError("channel.cookie_file: expected a local path reference, not credentials or a URL")
        if type(self.copyright) is not int or self.copyright not in (1, 2):
            raise ProfileConfigError("channel.copyright: expected 1 or 2")
        if not isinstance(self.allowed_tids, (list, tuple)):
            raise ProfileConfigError("channel.allowed_tids: expected an array of positive integers")
        for tid in self.allowed_tids:
            _number(tid, 1, 2**31 - 1, "channel.allowed_tids", integer=True)
        object.__setattr__(self, "allowed_tids", tuple(self.allowed_tids))
        object.__setattr__(self, "human_type2_map", _mapping(self.human_type2_map, "channel.human_type2_map", integer=True))
        if not isinstance(self.collection_rules, (list, tuple)) or any(not isinstance(rule, dict) for rule in self.collection_rules):
            raise ProfileConfigError("channel.collection_rules: expected an array of tables")
        object.__setattr__(self, "collection_rules", tuple(_json_copy(rule, "channel.collection_rules") for rule in self.collection_rules))
        _choice(self.visibility_gate, ("two_step_private", "explicit_public"), "channel.visibility_gate")
        _string(self.attribution_footer, "channel.attribution_footer", empty=True)

    def __repr__(self) -> str:
        return f"ChannelConfig({sanitize_channel_for_report(self)!r})"


@dataclass(frozen=True)
class ChannelsConfig:
    channels: dict[str, ChannelConfig] = field(default_factory=dict)
    default_channel: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.channels, dict):
            raise ProfileConfigError("channels: expected a table")
        for name, channel in self.channels.items():
            _string(name, "channels")
            if not isinstance(channel, ChannelConfig) or channel.name != name:
                raise ProfileConfigError("channels: each table name must match its ChannelConfig.name")
        object.__setattr__(self, "channels", dict(self.channels))
        if self.default_channel is not None:
            _string(self.default_channel, "default_channel")
            if self.default_channel not in self.channels:
                raise ProfileConfigError("default_channel: must name a configured Channel")


def sanitize_channel_for_report(channel: ChannelConfig) -> dict[str, Any]:
    """Return JSON-safe policy, masking references and paths on either OS.

    Never reads cookie_file. Nested routing data is also sanitized. Revalidate
    mutable tables before reporting so later edits cannot introduce secrets.
    """
    channel = ChannelConfig(**asdict(channel))

    def sanitize(value: Any) -> Any:
        if isinstance(value, dict):
            return {sanitize(key): ("[redacted]" if key == "cookie_file" and item is not None else sanitize(item))
                    for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [sanitize(item) for item in value]
        if isinstance(value, str):
            if (Path(value).is_absolute() or PureWindowsPath(value).is_absolute()
                    or re.search(r"(?:^|\s|[\"'=(:])(?:[A-Za-z]:[\\/]|\\\\|/(?!/)|~[\\/])", value)):
                return "[redacted local path]"
            if re.search(r"\w+://[^\s/]*@", value):
                return "[redacted credential URL]"
        return value

    report = sanitize(asdict(channel))
    report["cookie_file"] = "[redacted]" if channel.cookie_file is not None else None
    return report


def _read_toml(path: str | Path) -> dict[str, Any]:
    try:
        with Path(path).expanduser().open("rb") as stream:
            return tomllib.load(stream)
    except (OSError, tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        raise ProfileConfigError(f"Cannot load TOML configuration: {type(exc).__name__}") from exc


def _style_from_dict(raw: dict[str, Any], *, source_path: str | None = None) -> StyleProfile:
    raw = _table(raw, {"name", "version", "description", "glossary_packs"} | _SECTIONS.keys(), "profile")
    if "name" not in raw:
        raise ProfileConfigError("profile.name: required field is missing")
    tone_raw = raw.get("tone", {})
    glossary_packs_val = raw.get("glossary_packs")
    if isinstance(tone_raw, dict) and "glossary_packs" in tone_raw:
        if "glossary_packs" in raw:
            raise ProfileConfigError("profile.glossary_packs: specify at top level or under [tone], not both")
        tone_raw = dict(tone_raw)
        glossary_packs_val = tone_raw.pop("glossary_packs")
    raw_sections = {**raw, **({"tone": tone_raw} if "tone" in raw else {})}
    sections = {name: cls(**_table(raw_sections.get(name, {}), {item.name for item in fields(cls)}, name))
                for name, cls in _SECTIONS.items()}
    top_kwargs = {key: raw[key] for key in ("name", "version", "description") if key in raw}
    if glossary_packs_val is not None:
        top_kwargs["glossary_packs"] = glossary_packs_val
    return StyleProfile(**top_kwargs, **sections, source_path=source_path)


def load_style_profile(path: str | Path) -> StyleProfile:
    """Load one explicit TOML file, rejecting unknown keys at every section."""
    return _style_from_dict(_read_toml(path), source_path=str(Path(path).expanduser().resolve()))


def load_channels_config(path: str | Path) -> ChannelsConfig:
    """Load a standalone [channels.<name>] file without implicit overlays."""
    raw = _read_toml(path)
    _reject_secrets(raw, "channels config")
    _table(raw, {"channels", "default_channel"}, "channels config")
    tables = raw.get("channels", {})
    if not isinstance(tables, dict):
        raise ProfileConfigError("channels: expected a TOML table")
    channels = {}
    for name, values in tables.items():
        table = _table(values, {item.name for item in fields(ChannelConfig)}, f"channels.{name}")
        if "name" in table and table["name"] != name:
            raise ProfileConfigError(f"channels.{name}.name: must match its table name")
        channels[name] = ChannelConfig(**{**table, "name": name})
    return ChannelsConfig(channels=channels, default_channel=raw.get("default_channel"))


def _profile_dirs(project_root: Path | None, user_config_dir: Path | None) -> tuple[Path, Path]:
    return ((Path(project_root) if project_root is not None else Path.cwd()) / "profiles",
            (Path(user_config_dir).expanduser() if user_config_dir is not None
             else Path.home() / ".config" / "yt2bili") / "profiles")


def resolve_style_profile(
    profile_ref: str, *, project_root: Path | None = None, user_config_dir: Path | None = None,
) -> StyleProfile:
    """Resolve explicit path > project > user > embedded built-in.

    user_config_dir denotes the yt2bili configuration directory, not its
    profiles child. Explicit relative paths use project_root when supplied.
    An invalid or missing higher-priority file never falls through silently.
    """
    _string(profile_ref, "profile_ref")
    if profile_ref.lower().endswith(".toml") or "/" in profile_ref or "\\" in profile_ref:
        path = Path(profile_ref).expanduser()
        if not path.is_absolute() and project_root is not None:
            path = Path(project_root) / path
        return load_style_profile(path)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", profile_ref):
        raise ProfileConfigError("profile_ref: expected a profile name or explicit TOML path")
    for directory in _profile_dirs(project_root, user_config_dir):
        path = directory / f"{profile_ref}.toml"
        if path.exists():
            return load_style_profile(path)
    if profile_ref in _BUILTIN_PROFILE_DATA:
        return _style_from_dict(_BUILTIN_PROFILE_DATA[profile_ref])
    raise ProfileConfigError(f"Style Profile not found: {profile_ref}")


def list_available_profiles(
    *, project_root: Path | None = None, user_config_dir: Path | None = None,
) -> list[str]:
    """List unique file stems and built-in names in deterministic order."""
    names = set(_BUILTIN_PROFILE_DATA)
    for directory in _profile_dirs(project_root, user_config_dir):
        names.update(path.stem for path in directory.glob("*.toml") if path.is_file())
    return sorted(names)


# Minimal overrides over the dataclass defaults. Tests keep these embedded
# wheel defaults identical to the editable profiles/*.toml distribution.
_BUILTIN_PROFILE_DATA: dict[str, dict[str, Any]] = {
    "tech_walkthrough": {
        "name": "tech_walkthrough", "version": "1.0",
        "description": "清晰自然的技术演示、代码实战与软件工程讲解。",
        "glossary_packs": ["base", "ai_coding"],
        "tone": {"rules": ["代码、文件名与领域实体保持准确。", "用自然口语解释操作目的，不添原文没有的结论。"],
                 "few_shot_examples": [{"en": "Let's walk through this API.", "zh": "咱们来看这个 API 怎么用。"}]},
    },
    "gaming_commentary": {
        "name": "gaming_commentary", "version": "1.0",
        "description": "面向游戏资讯、新游实机解析与独立游戏开发日志的解说风格。",
        "glossary_packs": ["base", "gamedev_godot", "gaming_acg"],
        "tts": {"provider": "edge", "voice": "lively", "rate": "+4%", "voice_sps": 4.75},
        "sync": {"min_fill_ratio": 0.85, "comfort_tempo": 1.10, "min_tempo": 0.90, "max_tempo": 1.22,
                 "max_slide_ms": 300, "pause_preserve_ms": 320},
        "audio": {"preset": "balanced", "bgm_mode": "duck-original", "audio_consistency": "global"},
        "subtitle": {"mode": "zh_single", "font_family": "Microsoft YaHei", "zh_fontsize": 58, "en_fontsize": 31,
                     "max_zh_width": 17.5, "max_en_width": 60.0, "enable_term_notes": True,
                     "note_anchor": "top_left", "note_margin_r": 540},
        "tone": {"domain_hint": "游戏开发、新游解析与独立游戏实机演示",
                 "persona": "懂机制、表达利落自然的中文游戏与开发解说者",
                 "glossary_mode": "keep_domain_terms",
                 "acronym_keep": ["FPS", "NPC", "UI", "PVE", "PVP", "RPG", "DLC", "GG"],
                 "disfluency_policy": "dissolve",
                 "rules": ["引擎节点、代码类名与硬核机制名保持准确。", "游戏行话按中文玩家自然习惯表达，不生硬直译。", "保留帧率、数值与版本信息，不凭空夸大效果。"],
                 "few_shot_examples": [{"en": "We wired a custom shader onto the TileMapLayer.", "zh": "我们给 TileMapLayer 挂上了一套自定义着色器。"}]},
        "cover": {"backend": "html_playwright", "template": "keyframe_gradient_banner", "badge_text": "中配精译",
                  "safe_center_4_3": True, "keyframe_strategy": "peak_action"},
        "publish_defaults": {"default_tid": 17, "default_human_type2": 1011,
                             "title_angles": ["核心玩法机制", "开发巧思", "实机亮点"],
                             "dynamic_hook_style": "curiosity", "chapter_strategy": "native10_plus_pinned_full"},
    },
    "science_explainer": {
        "name": "science_explainer", "version": "1.0", "description": "以清晰因果关系和准确概念为主的科普讲解。",
        "glossary_packs": ["base"],
        "tts": {"voice": "news", "voice_sps": 4.3},
        "sync": {"min_fill_ratio": 0.82, "comfort_tempo": 1.06, "min_tempo": 0.9, "max_tempo": 1.16},
        "audio": {"preset": "balanced", "bgm_mode": "separate-cpu"},
        "tone": {"domain_hint": "科学知识与科普", "persona": "准确、耐心的中文科普讲解者", "glossary_mode": "localize_all",
                 "acronym_keep": ["DNA", "RNA", "NASA"], "rules": ["先说现象再解释因果。", "数字、单位和科学不确定性必须保留。"],
                 "few_shot_examples": [{"en": "This is a hypothesis, not a proven fact.", "zh": "这还是一种假说，尚未得到证实。"}]},
        "cover": {"template": "science_diagram", "badge_text": "科普中文配音"},
        "publish_defaults": {"default_tid": 201, "title_angles": ["科学问题", "直观解释"], "dynamic_hook_style": "curiosity"},
    },
    "podcast_interview": {
        "name": "podcast_interview", "version": "1.0", "description": "保留对谈节奏与说话者差异的播客访谈。",
        "glossary_packs": ["base"],
        "tts": {"voice": "tech", "voice_sps": 4.2, "speaker_voices": {"host": "tech", "guest": "female"}},
        "sync": {"min_fill_ratio": 0.75, "comfort_tempo": 1.04, "min_tempo": 0.9, "max_tempo": 1.12, "pause_preserve_ms": 700},
        "audio": {"preset": "subtle", "bgm_mode": "duck-original"},
        "subtitle": {"mode": "bilingual", "zh_fontsize": 54, "sub_box": True, "outline": 10, "shadow": 0,
                     "margin_v": 88, "enable_term_notes": False, "note_anchor": "off"},
        "tone": {"domain_hint": "播客、访谈与人物对谈", "persona": "尊重说话者语气的中文访谈译者", "glossary_mode": "bilingual_strict",
                 "acronym_keep": ["AI", "CEO"], "disfluency_policy": "preserve_rhythm", "rules": ["保持说话者观点与态度的差异。", "保留有意义的迟疑，不重复无意义的口头填充。"],
                 "few_shot_examples": [{"en": "I think... it changed how I work.", "zh": "我觉得……它改变了我的工作方式。"}]},
        "cover": {"template": "quote_portrait_split", "keyframe_strategy": "speaker_portraits"},
        "publish_defaults": {"title_angles": ["核心观点", "人物故事"], "dynamic_hook_style": "quote"},
    },
    "vlog_lifestyle": {
        "name": "vlog_lifestyle", "version": "1.0", "description": "轻松亲近、字幕低干扰的生活记录。",
        "glossary_packs": ["base"],
        "tts": {"voice": "female", "voice_sps": 4.5},
        "audio": {"preset": "balanced", "bgm_mode": "auto"},
        "subtitle": {"zh_fontsize": 50, "outline": 3, "shadow": 1, "enable_term_notes": False, "note_anchor": "off"},
        "tone": {"domain_hint": "日常生活、旅行与个人记录", "persona": "轻松亲近、像朋友聊天的中文讲述者", "glossary_mode": "localize_all",
                 "acronym_keep": [], "rules": ["用简短自然的生活口语。", "保留个人感受，不夸大情绪。"],
                 "few_shot_examples": [{"en": "We found a little cafe around the corner.", "zh": "拐个弯，我们发现了一家小咖啡馆。"}]},
        "cover": {"template": "minimal_editorial", "badge_text": "生活记录", "keyframe_strategy": "scenic"},
        "publish_defaults": {"default_tid": 21, "title_angles": ["生活瞬间", "旅行体验"], "dynamic_hook_style": "personal"},
    },
    "fast_entertainment": {
        "name": "fast_entertainment", "version": "1.0", "description": "节奏明快、短句有力的娱乐视频。",
        "glossary_packs": ["base"],
        "tts": {"voice": "lively", "rate": "+6%", "voice_sps": 4.9},
        "sync": {"min_fill_ratio": 0.88, "min_tempo": 0.92, "comfort_tempo": 1.12, "max_tempo": 1.25,
                 "max_slide_ms": 250, "pause_preserve_ms": 250},
        "audio": {"preset": "balanced", "bgm_mode": "duck-original"},
        "subtitle": {"zh_fontsize": 62, "max_zh_width": 15.0, "outline": 5, "enable_term_notes": False, "note_anchor": "off"},
        "tone": {"domain_hint": "娱乐、游戏与快节奏趣味内容", "persona": "有活力、短句有力的中文娱乐解说者", "glossary_mode": "localize_all",
                 "acronym_keep": ["FPS", "GG"], "rules": ["笑点和转折要利落。", "不要为制造热闹添加事实或无依据的感叹。"],
                 "few_shot_examples": [{"en": "Wait, did that actually work?", "zh": "等等，这居然成功了？"}]},
        "cover": {"template": "bold_reaction", "badge_text": "精彩速看", "keyframe_strategy": "peak_action"},
        "publish_defaults": {"default_tid": 17, "title_angles": ["意外结果", "精彩瞬间"], "dynamic_hook_style": "surprise", "chapter_strategy": "none"},
    },
}
