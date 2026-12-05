"""Composable TOML Glossary Packs with hermetic-aware 5-layer precedence merging."""

from __future__ import annotations

import json
import re
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from .schema import (
    _clamp_term_note,
    _clean_glossary_value,
    _infer_term_strictness,
    _norm_term_key,
    ensure_glossary_schema,
)


class GlossaryPackError(ValueError):
    """Invalid or missing Glossary Pack configuration."""


@dataclass(frozen=True)
class GlossaryPackEntry:
    source: str
    target: str
    policy: str
    strictness: str
    note: str = ""
    aliases: tuple[str, ...] = ()
    zh_aliases: tuple[str, ...] = ()
    kind: str = ""


@dataclass(frozen=True)
class GlossaryPack:
    name: str
    version: str = "1.0"
    description: str = ""
    entries: tuple[GlossaryPackEntry, ...] = ()
    source_path: str | None = None


_BUILTIN_GLOSSARIES_DIR = Path(__file__).resolve().parents[3] / "glossaries"
_ALLOWED_TOP_KEYS = frozenset({"name", "version", "description", "keep", "keep_named", "keep_with_note", "translate"})
_ALLOWED_KEEP_NOTE_KEYS = frozenset({"target", "note", "aliases", "kind"})
_ALLOWED_TRANSLATE_KEYS = frozenset({"target", "strictness", "aliases", "zh_aliases", "kind"})
_BASE_KEEP = (
    "AI", "API", "CLI", "PR", "DDD", "ADR", "SQL", "CSS", "HTML", "JSON", "YAML", "TOML",
    "HTTP", "HTTPS", "SDK", "IDE", "GPU", "CPU", "LLM", "MCP", "TTS", "ASR", "CI", "CD", "AFK",
    "YouTube", "Bilibili", "GitHub", "GitLab", "Discord", "Twitter", "Slack", "Notion", "Figma",
    "Linear", "Claude", "OpenAI", "ChatGPT", "Gemini", "Codex", "Cursor", "Copilot", "Anthropic",
    "Google", "Microsoft", "Apple", "Amazon", "NVIDIA", "Vercel", "React", "Python", "TypeScript",
    "JavaScript", "Rust", "Docker", "Linux", "Windows", "macOS",
)


def _expect_str(val: Any, field_name: str, *, allow_empty: bool = False) -> str:
    if not isinstance(val, str) or (not allow_empty and not val.strip()):
        raise GlossaryPackError(f"{field_name}: expected a {'string' if allow_empty else 'non-empty string'}")
    return val if allow_empty else val.strip()


def _expect_str_list(val: Any, field_name: str) -> tuple[str, ...]:
    if not isinstance(val, (list, tuple)):
        raise GlossaryPackError(f"{field_name}: expected a list of non-empty strings")
    out: list[str] = []
    for idx, item in enumerate(val):
        s = _expect_str(item, f"{field_name}[{idx}]")
        if s not in out:
            out.append(s)
    return tuple(out)


def _parse_pack_dict(raw: dict[str, Any], *, source_path: str | None = None) -> GlossaryPack:
    if not isinstance(raw, dict):
        raise GlossaryPackError("glossary pack: expected a TOML table")
    unknown = sorted(set(raw) - _ALLOWED_TOP_KEYS)
    if unknown:
        raise GlossaryPackError(f"glossary pack: unknown fields/sections: {', '.join(unknown)}")
    if "name" not in raw:
        raise GlossaryPackError("glossary pack.name: required field is missing")

    name = _expect_str(raw["name"], "pack.name")
    version = _expect_str(raw.get("version", "1.0"), "pack.version")
    description = _expect_str(raw.get("description", ""), "pack.description", allow_empty=True)

    entries: list[GlossaryPackEntry] = []
    seen_keys: set[str] = set()

    def _register(entry: GlossaryPackEntry, section: str) -> None:
        key = _norm_term_key(entry.source)
        if not key:
            raise GlossaryPackError(f"{section}: empty term source")
        if key in seen_keys:
            raise GlossaryPackError(f"{section}.{entry.source}: duplicate term in pack {name!r}")
        seen_keys.add(key)
        entries.append(entry)

    # 1. keep_with_note
    raw_kwn = raw.get("keep_with_note", {})
    if not isinstance(raw_kwn, dict):
        raise GlossaryPackError("pack.keep_with_note: expected a TOML table")
    for raw_src, spec in raw_kwn.items():
        src = _expect_str(raw_src, "pack.keep_with_note.<source>")
        if isinstance(spec, str):
            note = _clamp_term_note(_expect_str(spec, f"pack.keep_with_note.{src}.note"))
            tgt = src
            aliases: tuple[str, ...] = ()
            kind = ""
        elif isinstance(spec, dict):
            extra = sorted(set(spec) - _ALLOWED_KEEP_NOTE_KEYS)
            if extra:
                raise GlossaryPackError(f"pack.keep_with_note.{src}: unknown fields: {', '.join(extra)}")
            if "note" not in spec:
                raise GlossaryPackError(f"pack.keep_with_note.{src}.note: required field is missing")
            note = _clamp_term_note(_expect_str(spec["note"], f"pack.keep_with_note.{src}.note"))
            tgt = _expect_str(spec.get("target", src), f"pack.keep_with_note.{src}.target")
            aliases = _expect_str_list(spec.get("aliases", ()), f"pack.keep_with_note.{src}.aliases")
            kind = _expect_str(spec.get("kind", ""), f"pack.keep_with_note.{src}.kind", allow_empty=True)
        else:
            raise GlossaryPackError(f"pack.keep_with_note.{src}: expected string or inline table")
        if not note:
            raise GlossaryPackError(f"pack.keep_with_note.{src}.note: must not be empty")
        _register(
            GlossaryPackEntry(
                source=src,
                target=tgt,
                policy="keep_with_note",
                strictness="hard",
                note=note,
                aliases=tuple(a for a in aliases if _norm_term_key(a) != _norm_term_key(src)),
                kind=kind,
            ),
            "keep_with_note",
        )

    # 2. keep
    raw_keep = raw.get("keep", [])
    keep_terms = _expect_str_list(raw_keep, "pack.keep")
    for src in keep_terms:
        _register(
            GlossaryPackEntry(
                source=src,
                target=src,
                policy="keep",
                strictness="hard",
                note="",
            ),
            "keep",
        )

    # 3. translate
    raw_named = raw.get("keep_named", {})
    if not isinstance(raw_named, dict):
        raise GlossaryPackError("pack.keep_named: expected a TOML table")
    for raw_src, spec in raw_named.items():
        src = _expect_str(raw_src, "pack.keep_named.<source>")
        if not isinstance(spec, dict) or set(spec) - {"aliases"}:
            raise GlossaryPackError(f"pack.keep_named.{src}: expected aliases table")
        aliases = _expect_str_list(spec.get("aliases", ()), f"pack.keep_named.{src}.aliases")
        _register(GlossaryPackEntry(src, src, "keep", "hard", aliases=aliases), "keep_named")

    raw_trans = raw.get("translate", {})
    if not isinstance(raw_trans, dict):
        raise GlossaryPackError("pack.translate: expected a TOML table")
    for raw_src, spec in raw_trans.items():
        src = _expect_str(raw_src, "pack.translate.<source>")
        if isinstance(spec, str):
            tgt = _clean_glossary_value(_expect_str(spec, f"pack.translate.{src}"))
            strictness = _infer_term_strictness(src, "translate")
            aliases = ()
            zh_aliases: tuple[str, ...] = ()
            kind = ""
        elif isinstance(spec, dict):
            extra = sorted(set(spec) - _ALLOWED_TRANSLATE_KEYS)
            if extra:
                raise GlossaryPackError(f"pack.translate.{src}: unknown fields: {', '.join(extra)}")
            if "target" not in spec:
                raise GlossaryPackError(f"pack.translate.{src}.target: required field is missing")
            tgt = _clean_glossary_value(_expect_str(spec["target"], f"pack.translate.{src}.target"))
            raw_strict = spec.get("strictness")
            if raw_strict is not None:
                s_val = _expect_str(raw_strict, f"pack.translate.{src}.strictness").lower()
                if s_val not in ("hard", "soft"):
                    raise GlossaryPackError(f"pack.translate.{src}.strictness: must be 'hard' or 'soft'")
                strictness = s_val
            else:
                strictness = _infer_term_strictness(src, "translate")
            aliases = _expect_str_list(spec.get("aliases", ()), f"pack.translate.{src}.aliases")
            zh_aliases = _expect_str_list(spec.get("zh_aliases", ()), f"pack.translate.{src}.zh_aliases")
            kind = _expect_str(spec.get("kind", ""), f"pack.translate.{src}.kind", allow_empty=True)
        else:
            raise GlossaryPackError(f"pack.translate.{src}: expected string or inline table")
        if not tgt:
            raise GlossaryPackError(f"pack.translate.{src}.target: cleaned target must not be empty")
        _register(
            GlossaryPackEntry(
                source=src,
                target=tgt,
                policy="translate",
                strictness=strictness,
                note="",
                aliases=tuple(a for a in aliases if _norm_term_key(a) != _norm_term_key(src)),
                zh_aliases=zh_aliases,
                kind=kind,
            ),
            "translate",
        )

    return GlossaryPack(
        name=name,
        version=version,
        description=description,
        entries=tuple(entries),
        source_path=source_path,
    )


def load_glossary_pack(path: str | Path) -> GlossaryPack:
    """Load and validate one TOML Glossary Pack file."""
    target = Path(path).expanduser()
    try:
        with target.open("rb") as fh:
            raw = tomllib.load(fh)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise GlossaryPackError(f"Cannot load Glossary Pack {target}: {type(exc).__name__}: {exc}") from exc
    return _parse_pack_dict(raw, source_path=str(target.resolve()))


def _pack_dirs(project_root: Path | None, user_config_dir: Path | None) -> tuple[Path, Path]:
    proj = (Path(project_root) if project_root is not None else Path.cwd()) / "glossaries"
    user = (
        Path(user_config_dir).expanduser()
        if user_config_dir is not None
        else Path.home() / ".config" / "yt2bili"
    ) / "glossaries"
    return proj, user


def resolve_glossary_pack(
    pack_ref: str,
    *,
    project_root: Path | None = None,
    user_config_dir: Path | None = None,
) -> GlossaryPack:
    """Resolve explicit path > project glossaries/ > user glossaries/ > repo built-in glossaries/."""
    _expect_str(pack_ref, "pack_ref")
    if pack_ref.lower().endswith(".toml") or "/" in pack_ref or "\\" in pack_ref:
        path = Path(pack_ref).expanduser()
        if not path.is_absolute() and project_root is not None:
            path = Path(project_root) / path
        return load_glossary_pack(path)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", pack_ref):
        raise GlossaryPackError("pack_ref: expected a pack name or explicit TOML path")
    for directory in (*_pack_dirs(project_root, user_config_dir), _BUILTIN_GLOSSARIES_DIR):
        candidate = directory / f"{pack_ref}.toml"
        if candidate.exists():
            return load_glossary_pack(candidate)
    if pack_ref == "ai_coding":
        return _parse_pack_dict({
            "name": "ai_coding",
            "keep_named": {
                "Claude Code": {"aliases": ["clawed code"]},
                "VS Code": {"aliases": ["Visual Studio Code"]},
            },
            "translate": {
                "code": {"target": "代码", "strictness": "hard"},
                "code comments": {"target": "代码注释", "strictness": "hard"},
                "review comments": {"target": "评审意见", "strictness": "hard"},
            },
        })
    if pack_ref == "base":
        return _parse_pack_dict({"name": "base", "keep": _BASE_KEEP})
    raise GlossaryPackError(f"Glossary Pack not found: {pack_ref}")


def list_available_glossary_packs(
    *,
    project_root: Path | None = None,
    user_config_dir: Path | None = None,
    include_local: bool = False,
) -> list[str]:
    """List unique available Glossary Pack names in deterministic order."""
    names: set[str] = set()
    for directory in (_BUILTIN_GLOSSARIES_DIR, *_pack_dirs(project_root, user_config_dir)):
        if directory.is_dir():
            for path in directory.glob("*.toml"):
                if path.is_file() and (include_local or path.stem != "local"):
                    names.add(path.stem)
    return sorted(names)


@lru_cache(maxsize=1)
def _load_builtin_base_pack() -> GlossaryPack:
    base_path = _BUILTIN_GLOSSARIES_DIR / "base.toml"
    if base_path.is_file():
        return load_glossary_pack(base_path)
    return _parse_pack_dict({"name": "base", "keep": _BASE_KEEP})


@lru_cache(maxsize=1)
def base_keep_acronyms() -> frozenset[str]:
    """Concise uppercase acronyms (2-5 chars) from the built-in base Glossary Pack."""
    pack = _load_builtin_base_pack()
    return frozenset(
        ent.source
        for ent in pack.entries
        if ent.policy in ("keep", "keep_with_note") and re.fullmatch(r"[A-Z]{2,5}", ent.source)
    )


@lru_cache(maxsize=1)
def base_keep_terms() -> frozenset[str]:
    """Normalized keep terms (acronyms, platforms, products, languages) from the built-in base pack."""
    pack = _load_builtin_base_pack()
    return frozenset(
        _norm_term_key(ent.source)
        for ent in pack.entries
        if ent.policy in ("keep", "keep_with_note")
    )


def _is_manual_job_entry(ent: dict[str, Any]) -> bool:
    """Identify confirmed human/manual entries on a Job Glossary (highest merge precedence)."""
    if str(ent.get("status") or "confirmed") != "confirmed":
        return False
    origin = str(ent.get("origin") or "").strip().lower()
    if origin in ("manual", "human") or bool(ent.get("human_locked") or ent.get("manual_override")):
        return True
    if bool(ent.get("pack_locked", False)):
        return False
    if origin == "llm" or origin.startswith("pack:"):
        return False
    first_chunk = str(ent.get("first_chunk") or "").strip().lower()
    if first_chunk in ("pass0", "initial", "pack") or first_chunk.startswith("chunk_"):
        return False
    return True


def compose_glossary_packs(
    packs: Sequence[str] = ("base",),
    *,
    extra_packs: Sequence[str] = (),
    project_root: Path | None = None,
    user_config_dir: Path | None = None,
    hermetic: bool = False,
    include_base: bool = True,
) -> tuple[list[tuple[str, GlossaryPackEntry]], list[str]]:
    """Resolve and layer packs in strict bottom-up order:
    base.toml -> Profile domain packs -> CLI extra_packs -> local.toml (when not hermetic).
    """
    ordered_refs: list[str] = []
    has_base_ref = any(r == "base" for r in (*packs, *extra_packs))
    if include_base or has_base_ref:
        ordered_refs.append("base")
    for ref in packs:
        if ref not in ("base", "local") and ref not in ordered_refs:
            ordered_refs.append(ref)
    for ref in extra_packs:
        if ref == "base":
            continue
        if ref in ordered_refs:
            # Explicit CLI extra_pack moves to higher precedence than Profile pack
            ordered_refs.remove(ref)
        ordered_refs.append(ref)

    merged_by_key: dict[str, tuple[str, GlossaryPackEntry]] = {}
    key_order: list[str] = []
    applied_packs: list[str] = []

    def _apply_pack(pack: GlossaryPack) -> None:
        if pack.name not in applied_packs:
            applied_packs.append(pack.name)
        for ent in pack.entries:
            k = _norm_term_key(ent.source)
            if k not in merged_by_key:
                key_order.append(k)
            merged_by_key[k] = (pack.name, ent)

    for ref in ordered_refs:
        pack = resolve_glossary_pack(ref, project_root=project_root, user_config_dir=user_config_dir)
        _apply_pack(pack)

    if not hermetic and "local" not in ordered_refs:
        local_path = (Path(project_root) if project_root is not None else Path.cwd()) / "glossaries" / "local.toml"
        if local_path.is_file():
            local_pack = load_glossary_pack(local_path)
            _apply_pack(local_pack)

    return [(merged_by_key[k][0], merged_by_key[k][1]) for k in key_order], applied_packs


def seed_glossary_from_packs(
    glossary_data: dict[str, Any] | None,
    packs: Sequence[str] = ("base",),
    *,
    extra_packs: Sequence[str] = (),
    project_root: Path | None = None,
    user_config_dir: Path | None = None,
    hermetic: bool = False,
    include_base: bool = True,
    source_text: str | None = None,
) -> dict[str, Any]:
    """Merge Glossary Packs into a Job Glossary honoring 5-layer precedence:
    Confirmed Job manual entries > local.toml (non-hermetic) > extra CLI/Profile domain packs
    > base.toml > Pass-0 / chunk LLM newly discovered entries.
    """
    gd = ensure_glossary_schema(glossary_data if isinstance(glossary_data, dict) else {})
    layered_entries, applied_packs = compose_glossary_packs(
        packs,
        extra_packs=extra_packs,
        project_root=project_root,
        user_config_dir=user_config_dir,
        hermetic=hermetic,
        include_base=include_base,
    )

    glossary = gd["glossary"]
    term_entries = gd["term_entries"]

    existing_flat_by_norm = {_norm_term_key(k): k for k in list(glossary)}
    existing_ent_by_norm = {_norm_term_key(k): k for k in list(term_entries)}

    changed = False
    for pack_name, p_ent in layered_entries:
        if source_text is not None:
            from .matcher import _compile_phrase_matcher

            if not any(_compile_phrase_matcher(form).search(source_text) for form in (p_ent.source, *p_ent.aliases)):
                continue
        k_norm = _norm_term_key(p_ent.source)
        cur_ent_key = existing_ent_by_norm.get(k_norm)
        if cur_ent_key is not None:
            cur_ent = term_entries.get(cur_ent_key)
            if isinstance(cur_ent, dict) and _is_manual_job_entry(cur_ent):
                # Layer 1 (confirmed manual Job entry) wins over all packs including local.toml
                cur_ent.setdefault("origin", "manual")
                continue
            if cur_ent_key != p_ent.source:
                term_entries.pop(cur_ent_key, None)

        cur_flat_key = existing_flat_by_norm.get(k_norm)
        if cur_flat_key is not None and cur_flat_key != p_ent.source:
            glossary.pop(cur_flat_key, None)

        new_ent: dict[str, Any] = {
            "source": p_ent.source,
            "target": p_ent.target,
            "policy": p_ent.policy,
            "strictness": p_ent.strictness,
            "note": p_ent.note,
            "aliases": list(p_ent.aliases),
            "status": "confirmed",
            "first_chunk": "pack",
            "origin": f"pack:{pack_name}",
            "pack_locked": True,
        }
        if p_ent.zh_aliases:
            new_ent["zh_aliases"] = list(p_ent.zh_aliases)
        if p_ent.kind:
            new_ent["kind"] = p_ent.kind

        if term_entries.get(p_ent.source) != new_ent or glossary.get(p_ent.source) != p_ent.target:
            changed = True
        term_entries[p_ent.source] = new_ent
        glossary[p_ent.source] = p_ent.target
        existing_ent_by_norm[k_norm] = p_ent.source
        existing_flat_by_norm[k_norm] = p_ent.source

    gd["glossary_packs"] = applied_packs
    if changed:
        ensure_glossary_schema(gd)
    return gd


def glossary_source_text(meta: dict[str, Any], cues: Sequence[dict[str, Any]]) -> str:
    """Activation evidence excludes job paths and configuration field names."""
    content = {key: meta.get(key) for key in ("title", "uploader", "description", "chapters", "tags")}
    return "\n".join([json.dumps(content, ensure_ascii=False), *(str(c.get("text_en") or "") for c in cues)])
