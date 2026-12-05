"""Explicit Job-to-Glossary-Pack diffing, conflict detection, and atomic TOML promotion."""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ..utils import read_json
from .packs import (
    GlossaryPack,
    GlossaryPackEntry,
    GlossaryPackError,
    _BUILTIN_GLOSSARIES_DIR,
    base_keep_acronyms,
    base_keep_terms,
    load_glossary_pack,
)
from .schema import (
    _clamp_term_note,
    _clean_glossary_value,
    _infer_term_policy,
    _infer_term_strictness,
    _iter_glossary_entries,
    _norm_term_key,
    ensure_glossary_schema,
)


@dataclass(frozen=True)
class PromotionItem:
    source: str
    target: str
    policy: str
    strictness: str
    note: str = ""
    aliases: tuple[str, ...] = ()
    zh_aliases: tuple[str, ...] = ()
    kind: str = ""


@dataclass(frozen=True)
class PromotionConflict:
    source: str
    job_target: str
    job_policy: str
    job_strictness: str
    job_note: str
    pack_target: str
    pack_policy: str
    pack_name: str
    reason: str
    job_aliases: tuple[str, ...] = ()
    job_zh_aliases: tuple[str, ...] = ()
    job_kind: str = ""


@dataclass(frozen=True)
class PromotionPlan:
    target_pack: str
    target_path: str
    additions: tuple[PromotionItem, ...] = ()
    conflicts: tuple[PromotionConflict, ...] = ()
    unchanged: tuple[str, ...] = ()
    skipped_unconfirmed: tuple[str, ...] = ()

    @property
    def has_changes(self) -> bool:
        return bool(self.additions)

    @property
    def has_conflicts(self) -> bool:
        return bool(self.conflicts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_pack": self.target_pack,
            "target_path": self.target_path,
            "additions": [asdict(item) for item in self.additions],
            "conflicts": [asdict(conflict) for conflict in self.conflicts],
            "unchanged": list(self.unchanged),
            "skipped_unconfirmed": list(self.skipped_unconfirmed),
            "summary": {
                "added_count": len(self.additions),
                "conflict_count": len(self.conflicts),
                "unchanged_count": len(self.unchanged),
                "skipped_unconfirmed_count": len(self.skipped_unconfirmed),
            },
        }

    def format_diff(self) -> str:
        lines = [f"Glossary Promotion Plan -> {self.target_pack} ({self.target_path})"]
        if not self.additions and not self.conflicts:
            lines.append("  (no new entries or conflicts)")
        for item in self.additions:
            if item.policy == "keep_with_note":
                lines.append(f"  + [{item.policy}] {item.source} -> {item.target} (note: {item.note})")
            elif item.policy == "keep":
                lines.append(f"  + [keep] {item.source}")
            else:
                lines.append(f"  + [translate/{item.strictness}] {item.source} -> {item.target}")
        for conf in self.conflicts:
            lines.append(
                f"  ! [conflict vs {conf.pack_name}: {conf.reason}] {conf.source}: "
                f"job={conf.job_target!r} ({conf.job_policy}) != pack={conf.pack_target!r} ({conf.pack_policy})"
            )
        if self.unchanged:
            lines.append(f"  = {len(self.unchanged)} unchanged term(s) already in pack/base")
        if self.skipped_unconfirmed:
            lines.append(f"  ~ {len(self.skipped_unconfirmed)} unconfirmed term(s) skipped")
        return "\n".join(lines)


def _load_job_glossary(glossary_or_path: dict[str, Any] | str | Path) -> dict[str, Any]:
    if isinstance(glossary_or_path, dict):
        return ensure_glossary_schema(dict(glossary_or_path))
    p = Path(glossary_or_path).expanduser()
    if p.is_dir():
        p = p / "glossary.json"
    if not p.is_file():
        raise GlossaryPackError(f"Job glossary not found: {p}")
    return ensure_glossary_schema(read_json(p))


def _resolve_target_pack_and_path(
    target_pack: str | Path,
    *,
    project_root: Path | None = None,
) -> tuple[GlossaryPack, Path]:
    if isinstance(target_pack, Path):
        ref = str(target_pack)
    else:
        ref = str(target_pack or "").strip()
    if not ref:
        raise GlossaryPackError("target_pack: expected a pack name or TOML file path")

    base_root = Path(project_root) if project_root is not None else Path.cwd()
    if ref.lower().endswith(".toml") or "/" in ref or "\\" in ref:
        path = Path(ref).expanduser()
        if not path.is_absolute():
            path = (base_root / path).resolve()
        else:
            path = path.resolve()
        if path.exists():
            return load_glossary_pack(path), path
        return GlossaryPack(name=path.stem), path

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", ref):
        raise GlossaryPackError(f"Invalid Glossary Pack name: {ref!r}")

    proj_candidate = (base_root / "glossaries" / f"{ref}.toml").resolve()
    if proj_candidate.exists():
        return load_glossary_pack(proj_candidate), proj_candidate
    builtin_candidate = (_BUILTIN_GLOSSARIES_DIR / f"{ref}.toml").resolve()
    if builtin_candidate.exists() and project_root is None:
        return load_glossary_pack(builtin_candidate), builtin_candidate
    return GlossaryPack(name=ref), proj_candidate


def _is_untouched_pack_entry(ent: dict[str, Any]) -> bool:
    """Return True when a Job entry is an untouched seed from a mounted Glossary Pack."""
    if bool(ent.get("human_locked") or ent.get("manual_override")):
        return False
    origin = str(ent.get("origin") or "").strip().lower()
    if origin in ("manual", "human"):
        return False
    return bool(ent.get("pack_locked")) or origin.startswith("pack:")


def plan_glossary_promotion(
    glossary_or_path: dict[str, Any] | str | Path,
    target_pack: str | Path,
    *,
    terms: Sequence[str] | None = None,
    project_root: Path | None = None,
    include_base_filter: bool = True,
) -> PromotionPlan:
    """Compute a dry-run diff & conflict report between a Job Glossary and a target Glossary Pack."""
    gd = _load_job_glossary(glossary_or_path)
    pack_obj, pack_path = _resolve_target_pack_and_path(target_pack, project_root=project_root)

    target_by_norm: dict[str, GlossaryPackEntry] = {
        _norm_term_key(ent.source): ent for ent in pack_obj.entries
    }
    for ent in pack_obj.entries:
        for alias in ent.aliases:
            target_by_norm.setdefault(_norm_term_key(alias), ent)

    base_by_norm: dict[str, GlossaryPackEntry] = {}
    if include_base_filter and pack_obj.name != "base":
        base_toml = _BUILTIN_GLOSSARIES_DIR / "base.toml"
        if base_toml.is_file():
            base_pack = load_glossary_pack(base_toml)
            for ent in base_pack.entries:
                base_by_norm[_norm_term_key(ent.source)] = ent
                for alias in ent.aliases:
                    base_by_norm.setdefault(_norm_term_key(alias), ent)

    all_entries = _iter_glossary_entries(gd, include_proposed=True)
    filter_keys: set[str] | None = None
    if terms is not None:
        cleaned_terms = [_norm_term_key(t) for t in terms if str(t or "").strip()]
        filter_keys = set(cleaned_terms)
        available_keys: set[str] = set()
        for ent in all_entries:
            available_keys.add(_norm_term_key(ent["source"]))
            for alias in ent.get("aliases") or []:
                available_keys.add(_norm_term_key(alias))
        missing = [t for t in terms if _norm_term_key(t) and _norm_term_key(t) not in available_keys]
        if missing:
            raise GlossaryPackError(f"Requested term(s) not found in Job Glossary: {', '.join(missing)}")

    additions: list[PromotionItem] = []
    conflicts: list[PromotionConflict] = []
    unchanged: list[str] = []
    skipped_unconfirmed: list[str] = []

    for ent in sorted(all_entries, key=lambda e: _norm_term_key(e["source"])):
        src = str(ent["source"]).strip()
        src_norm = _norm_term_key(src)
        alias_norms = {_norm_term_key(a) for a in (ent.get("aliases") or []) if str(a).strip()}
        if filter_keys is not None and src_norm not in filter_keys and not (alias_norms & filter_keys):
            continue

        if filter_keys is None and _is_untouched_pack_entry(ent):
            if src_norm in target_by_norm:
                existing = target_by_norm[src_norm]
                tgt_chk = _clean_glossary_value(str(ent["target"]))
                note_chk = _clamp_term_note(str(ent.get("note") or ""))
                pol_chk = str(ent.get("policy") or _infer_term_policy(src, tgt_chk, note_chk))
                if pol_chk == "keep_with_note" and not note_chk:
                    pol_chk = "keep"
                if (
                    _norm_term_key(tgt_chk) == _norm_term_key(existing.target)
                    and pol_chk == existing.policy
                    and ((not note_chk) or note_chk == existing.note)
                ):
                    unchanged.append(src)
            continue

        if str(ent.get("status") or "confirmed") != "confirmed":
            skipped_unconfirmed.append(src)
            continue

        tgt = _clean_glossary_value(str(ent["target"]))
        note = _clamp_term_note(str(ent.get("note") or ""))
        pol = str(ent.get("policy") or _infer_term_policy(src, tgt, note))
        if pol == "keep_with_note" and not note:
            pol = "keep"
        strict = _infer_term_strictness(src, pol, ent.get("strictness"))
        aliases = tuple(str(a).strip() for a in (ent.get("aliases") or []) if str(a).strip())
        zh_aliases = tuple(str(a).strip() for a in (ent.get("zh_aliases") or []) if str(a).strip())
        kind = str(ent.get("kind") or "")

        if src_norm in target_by_norm:
            existing = target_by_norm[src_norm]
            same_target = _norm_term_key(tgt) == _norm_term_key(existing.target)
            same_policy = pol == existing.policy
            same_note = (not note) or (note == existing.note)
            if same_target and same_policy and same_note:
                unchanged.append(src)
            else:
                reason = "target_mismatch" if not same_target else ("policy_mismatch" if not same_policy else "note_mismatch")
                conflicts.append(
                    PromotionConflict(
                        source=src,
                        job_target=tgt,
                        job_policy=pol,
                        job_strictness=strict,
                        job_note=note,
                        pack_target=existing.target,
                        pack_policy=existing.policy,
                        pack_name=pack_obj.name,
                        reason=reason,
                        job_aliases=aliases,
                        job_zh_aliases=zh_aliases,
                        job_kind=kind,
                    )
                )
            continue

        if src_norm in base_by_norm:
            base_ent = base_by_norm[src_norm]
            if _norm_term_key(tgt) == _norm_term_key(base_ent.target) and pol == base_ent.policy:
                unchanged.append(src)
            else:
                conflicts.append(
                    PromotionConflict(
                        source=src,
                        job_target=tgt,
                        job_policy=pol,
                        job_strictness=strict,
                        job_note=note,
                        pack_target=base_ent.target,
                        pack_policy=base_ent.policy,
                        pack_name="base",
                        reason="base_pack_conflict",
                        job_aliases=aliases,
                        job_zh_aliases=zh_aliases,
                        job_kind=kind,
                    )
                )
            continue

        additions.append(
            PromotionItem(
                source=src,
                target=tgt,
                policy=pol,
                strictness=strict,
                note=note if pol == "keep_with_note" else "",
                aliases=aliases,
                zh_aliases=zh_aliases,
                kind=kind,
            )
        )

    return PromotionPlan(
        target_pack=pack_obj.name,
        target_path=str(pack_path),
        additions=tuple(additions),
        conflicts=tuple(conflicts),
        unchanged=tuple(unchanged),
        skipped_unconfirmed=tuple(skipped_unconfirmed),
    )


def _toml_str(value: str) -> str:
    return json.dumps(str(value), ensure_ascii=False)


def _toml_key(key: str) -> str:
    if re.fullmatch(r"[A-Za-z0-9_-]+", key):
        return key
    return _toml_str(key)


def _serialize_glossary_pack_toml(pack: GlossaryPack) -> str:
    lines: list[str] = [
        f"name = {_toml_str(pack.name)}",
        f"version = {_toml_str(pack.version)}",
    ]
    if pack.description:
        lines.append(f"description = {_toml_str(pack.description)}")

    kwn_entries = [e for e in pack.entries if e.policy == "keep_with_note"]
    keep_entries = [e for e in pack.entries if e.policy == "keep" and not e.aliases]
    named_entries = [e for e in pack.entries if e.policy == "keep" and e.aliases]
    trans_entries = [e for e in pack.entries if e.policy == "translate"]

    if keep_entries:
        lines.append("")
        lines.append("keep = [")
        for ent in keep_entries:
            lines.append(f"  {_toml_str(ent.source)},")
        lines.append("]")

    if named_entries:
        lines.extend(["", "[keep_named]"])
        for ent in named_entries:
            arr = ", ".join(_toml_str(a) for a in ent.aliases)
            lines.append(f"{_toml_key(ent.source)} = {{ aliases = [{arr}] }}")

    if kwn_entries:
        lines.append("")
        lines.append("[keep_with_note]")
        for ent in kwn_entries:
            fields_parts: list[str] = []
            if ent.target != ent.source:
                fields_parts.append(f"target = {_toml_str(ent.target)}")
            fields_parts.append(f"note = {_toml_str(ent.note)}")
            if ent.aliases:
                arr = ", ".join(_toml_str(a) for a in ent.aliases)
                fields_parts.append(f"aliases = [{arr}]")
            if ent.kind:
                fields_parts.append(f"kind = {_toml_str(ent.kind)}")
            lines.append(f"{_toml_key(ent.source)} = {{ {', '.join(fields_parts)} }}")

    if trans_entries:
        lines.append("")
        lines.append("[translate]")
        for ent in trans_entries:
            fields_parts = [
                f"target = {_toml_str(ent.target)}",
                f"strictness = {_toml_str(ent.strictness)}",
            ]
            if ent.aliases:
                arr = ", ".join(_toml_str(a) for a in ent.aliases)
                fields_parts.append(f"aliases = [{arr}]")
            if ent.zh_aliases:
                arr = ", ".join(_toml_str(a) for a in ent.zh_aliases)
                fields_parts.append(f"zh_aliases = [{arr}]")
            if ent.kind:
                fields_parts.append(f"kind = {_toml_str(ent.kind)}")
            lines.append(f"{_toml_key(ent.source)} = {{ {', '.join(fields_parts)} }}")

    return "\n".join(lines) + "\n"


def apply_glossary_promotion(
    plan: PromotionPlan,
    *,
    allow_conflicts: bool = False,
) -> Path:
    """Atomically write promoted glossary entries into the target TOML Glossary Pack."""
    if plan.conflicts and not allow_conflicts:
        conflict_terms = ", ".join(c.source for c in plan.conflicts)
        raise GlossaryPackError(
            f"Cannot promote glossary with {len(plan.conflicts)} conflict(s) ({conflict_terms}); "
            "resolve conflicts or pass allow_conflicts=True"
        )

    target_path = Path(plan.target_path)
    if target_path.exists():
        existing = load_glossary_pack(target_path)
    else:
        existing = GlossaryPack(
            name=plan.target_pack,
            version="1.0",
            description="",
        )

    entries_by_norm: dict[str, GlossaryPackEntry] = {}
    order: list[str] = []
    for ent in existing.entries:
        k = _norm_term_key(ent.source)
        entries_by_norm[k] = ent
        order.append(k)

    for item in plan.additions:
        k = _norm_term_key(item.source)
        if k not in entries_by_norm:
            order.append(k)
        entries_by_norm[k] = GlossaryPackEntry(
            source=item.source,
            target=item.target,
            policy=item.policy,
            strictness=item.strictness,
            note=item.note,
            aliases=item.aliases,
            zh_aliases=item.zh_aliases,
            kind=item.kind,
        )

    if allow_conflicts:
        for conf in plan.conflicts:
            k = _norm_term_key(conf.source)
            if k not in entries_by_norm:
                order.append(k)
            note = conf.job_note if conf.job_policy == "keep_with_note" else ""
            if conf.job_policy == "keep_with_note" and not note:
                pol = "keep"
            else:
                pol = conf.job_policy
            entries_by_norm[k] = GlossaryPackEntry(
                source=conf.source,
                target=conf.job_target,
                policy=pol,
                strictness=conf.job_strictness,
                note=note,
                aliases=conf.job_aliases,
                zh_aliases=conf.job_zh_aliases,
                kind=conf.job_kind,
            )

    updated_pack = GlossaryPack(
        name=existing.name,
        version=existing.version,
        description=existing.description,
        entries=tuple(entries_by_norm[k] for k in order),
        source_path=str(target_path),
    )
    rendered_toml = _serialize_glossary_pack_toml(updated_pack)

    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target_path.stem}_", suffix=".toml.tmp", dir=str(target_path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(rendered_toml)
            fh.flush()
            os.fsync(fh.fileno())
        # Round-trip validate before replacing target file
        load_glossary_pack(tmp_path)
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise

    if updated_pack.name == "base":
        base_keep_acronyms.cache_clear()
        base_keep_terms.cache_clear()
    return target_path
