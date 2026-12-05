"""Glossary schema v2 normalization, fingerprinting, freeze range checks, and conflict tracking."""

from __future__ import annotations

import copy
import re
import unicodedata
from copy import deepcopy
from typing import Any

from ..utils import sha256_obj

GLOSSARY_SCHEMA_V = 2

GENERIC_CONCEPT_TARGETS: dict[str, str] = {
    "concept": "概念",
    "data model": "数据模型",
    "context": "上下文",
    "clean context": "干净的上下文",
    "sub agent": "子助手",
}


def _clean_glossary_value(val: str) -> str:
    """Strip parenthetical translator notes or 'A/B' alternatives so TTS never reads notes aloud."""
    v = str(val).strip()
    v = re.sub(r"[（(][^）)]*[）)]", "", v).strip()
    if "/" in v and not re.match(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$", v):
        v = v.split("/", 1)[0].strip()
    v = v.strip("“”\"'")
    return v


def _clamp_term_note(note: str, max_chars: int = 32) -> str:
    """Clean and clamp a visual ASS term note without leaving dangling brackets or punctuation."""
    s = re.sub(r"\s+", " ", str(note or "").strip())
    if not s:
        return ""
    if len(s) > max_chars:
        s = s[:max_chars]
        for op, cl in (("（", "）"), ("(", ")")):
            if s.count(op) > s.count(cl):
                idx = s.rfind(op)
                if idx >= 4:
                    s = s[:idx]
        s = s.rstrip("，、,。.;；:：-—(（ ")
    return s


def _strip_edge_punct(tok: str) -> str:
    return tok.strip(".,;:!?'\"`()[]{}“”‘’")


def _norm_term_key(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(text or "")).strip()).casefold()


def _infer_term_policy(source: str, target: str, note: str = "") -> str:
    from .packs import base_keep_terms

    src_norm = _norm_term_key(source)
    tgt_norm = _norm_term_key(target)
    if tgt_norm == src_norm or (target.isascii() and not re.search(r"[一-鿿]", target)):
        if re.fullmatch(r"[A-Z]{2,5}", source.strip()) or src_norm in base_keep_terms():
            return "keep_with_note" if note.strip() else "keep"
        return "keep_with_note" if note.strip() else "keep"
    return "translate"


def _infer_term_strictness(source: str, policy: str, explicit: str | None = None) -> str:
    """Resolve term gate strictness ('hard' or 'soft') with safe backward-compatible defaults."""
    pol = str(policy or "translate").strip().lower()
    if pol in ("keep_with_note", "keep"):
        return "hard"
    if explicit is not None:
        exp_norm = str(explicit).strip().lower()
        if exp_norm in ("hard", "soft"):
            return exp_norm
    words = [w for w in str(source or "").strip().split() if w]
    if len(words) >= 2:
        return "hard"
    return "soft"


def filter_atomic_glossary(raw_glossary: dict[str, Any] | None) -> dict[str, str]:
    """Post-filter glossary entries to strictly atomic terms (<=4 words) and concise acronyms."""
    from .packs import base_keep_acronyms

    cleaned: dict[str, str] = {}
    if not isinstance(raw_glossary, dict):
        return cleaned

    keep_acronyms = base_keep_acronyms()
    for k, v in raw_glossary.items():
        kk = re.sub(r"\s+", " ", str(k).strip().strip("“”\"'"))
        vv = _clean_glossary_value(str(v))
        if not kk or not vv:
            continue

        words = [w for w in kk.split(" ") if w]
        if len(words) > 4 or len(kk) > 48:
            continue
        if any(ch in kk for ch in ("?", "!", "？", "！", "。", "|")):
            continue
        if re.match(r"^\d+[:.]\d+", kk):
            continue

        if vv in ("保留原文", "保留英文", "不翻译", "原样保留", "直接保留"):
            vv = kk

        if re.fullmatch(r"[A-Z]{2,5}", kk):
            if kk in keep_acronyms:
                vv = kk
            elif vv.isascii() and len(vv) > len(kk) + 1:
                vv = kk

        generic_target = GENERIC_CONCEPT_TARGETS.get(_norm_term_key(kk))
        if generic_target and _norm_term_key(vv) == _norm_term_key(kk):
            vv = generic_target
        cleaned[kk] = vv
    return cleaned


def ensure_glossary_schema(glossary_data: dict[str, Any] | None) -> dict[str, Any]:
    """Upgrade a glossary dict in place to schema v2 while preserving full backward compatibility."""
    if not isinstance(glossary_data, dict):
        glossary_data = {}
    glossary = glossary_data.get("glossary")
    if not isinstance(glossary, dict):
        glossary = {}
        glossary_data["glossary"] = glossary

    term_entries = glossary_data.get("term_entries")
    if not isinstance(term_entries, dict):
        term_entries = {}
        glossary_data["term_entries"] = term_entries

    existing_entry_keys = {_norm_term_key(k): k for k in term_entries}
    for k, v in list(glossary.items()):
        kk = str(k).strip()
        vv = str(v).strip()
        if not kk or not vv:
            continue
        kn = _norm_term_key(kk)
        if kn not in existing_entry_keys:
            pol = _infer_term_policy(kk, vv)
            term_entries[kk] = {
                "source": kk,
                "target": vv,
                "policy": pol,
                "strictness": _infer_term_strictness(kk, pol),
                "note": "",
                "aliases": [],
                "status": "confirmed",
                "first_chunk": "",
            }
            existing_entry_keys[kn] = kk
        else:
            ent = term_entries[existing_entry_keys[kn]]
            if isinstance(ent, dict):
                ent.setdefault("source", existing_entry_keys[kn])
                ent.setdefault("target", vv)
                ent.setdefault("policy", _infer_term_policy(kk, vv, str(ent.get("note") or "")))
                ent["strictness"] = _infer_term_strictness(
                    str(ent.get("source") or kk),
                    str(ent.get("policy") or "translate"),
                    ent.get("strictness"),
                )
                ent.setdefault("note", "")
                ent.setdefault("aliases", [])
                ent.setdefault("status", "confirmed")
                ent.setdefault("first_chunk", "")

    flat_lower = {_norm_term_key(k): k for k in glossary}
    for k, ent in list(term_entries.items()):
        if not isinstance(ent, dict):
            continue
        src = str(ent.get("source") or k)
        tgt = str(ent.get("target") or "").strip()
        pol = str(ent.get("policy") or _infer_term_policy(src, tgt, str(ent.get("note") or "")))
        ent["policy"] = pol
        ent["strictness"] = _infer_term_strictness(src, pol, ent.get("strictness"))
        status = str(ent.get("status") or "confirmed")
        if status == "confirmed" and tgt:
            kn = _norm_term_key(k)
            if kn not in flat_lower:
                glossary[k] = tgt
                flat_lower[kn] = k

    if not isinstance(glossary_data.get("term_conflicts"), list):
        glossary_data["term_conflicts"] = []
    glossary_data.setdefault("scope", "chunk_local")
    glossary_data["frozen"] = bool(glossary_data.get("frozen", False))
    glossary_data["schema_version"] = GLOSSARY_SCHEMA_V
    glossary_data["revision"] = max(1, int(glossary_data.get("revision") or 1))
    return glossary_data


def compute_glossary_fingerprint(glossary_data: dict[str, Any] | None) -> str:
    """Compute a deterministic SHA-256 fingerprint over canonical glossary, term_entries, scope, and freeze state."""
    if not isinstance(glossary_data, dict):
        return sha256_obj({"empty": True})[:16]
    gd = ensure_glossary_schema(copy.deepcopy(glossary_data))
    entries_payload = {
        str(k): {
            "source": str(ent.get("source") or k),
            "target": str(ent.get("target") or ""),
            "policy": str(ent.get("policy") or "translate"),
            "strictness": str(ent.get("strictness") or "soft"),
            "note": str(ent.get("note") or ""),
            "aliases": sorted(str(a).strip() for a in (ent.get("aliases") or []) if str(a).strip()),
            "status": str(ent.get("status") or "confirmed"),
        }
        for k, ent in sorted((gd.get("term_entries") or {}).items(), key=lambda kv: str(kv[0]))
        if isinstance(ent, dict)
    }
    raw_fr = gd.get("frozen_range")
    frozen_range_norm: dict[str, Any] | None = None
    if isinstance(raw_fr, dict):
        frozen_range_norm = {
            "from_chunk": raw_fr.get("from_chunk"),
            "to_chunk": raw_fr.get("to_chunk"),
            "chunk_ids": [str(x) for x in (raw_fr.get("chunk_ids") or [])],
        }
    payload = {
        "glossary": {str(k): str(v) for k, v in sorted((gd.get("glossary") or {}).items(), key=lambda kv: str(kv[0]))},
        "term_entries": entries_payload,
        "scope": str(gd.get("scope") or "chunk_local"),
        "frozen": bool(gd.get("frozen", False)),
        "frozen_range": frozen_range_norm,
        "build_identity": gd.get("build_identity"),
    }
    return sha256_obj(payload)[:16]


def is_glossary_frozen_for_range(
    glossary_data: dict[str, Any] | None,
    target_chunks: list[dict[str, Any]] | None = None,
    *,
    build_identity: str | None = None,
) -> bool:
    """Verify a frozen range against the caller's current build input identity."""
    if not isinstance(glossary_data, dict) or not bool(glossary_data.get("frozen")):
        return False
    if str(glossary_data.get("scope") or "") != "global_pass0":
        return False
    if not isinstance(glossary_data.get("build_identity"), str) or not glossary_data["build_identity"]:
        return False
    if build_identity is None or glossary_data["build_identity"] != build_identity:
        return False
    if not target_chunks:
        return True
    frozen_range = glossary_data.get("frozen_range")
    if not isinstance(frozen_range, dict):
        return True
    chunk_ids = frozen_range.get("chunk_ids")
    if isinstance(chunk_ids, list) and chunk_ids:
        covered = {str(x) for x in chunk_ids}
        needed = {str(ch.get("chunk_id") or "") for ch in target_chunks if ch.get("chunk_id")}
        if needed and needed.issubset(covered):
            return True
        return False
    if "from_chunk" in frozen_range and "to_chunk" in frozen_range:
        try:
            f_lo = int(frozen_range["from_chunk"])
            f_hi = int(frozen_range["to_chunk"])
            indices = [int(ch.get("chunk_index", 0)) for ch in target_chunks]
            return bool(indices) and min(indices) >= f_lo and max(indices) <= f_hi
        except (TypeError, ValueError):
            return False
    return True


def compute_pass0_build_identity(
    chunk_pairs: list[tuple[str, list[dict[str, Any]]]], *, target_chunks: list[dict[str, Any]],
    meta: dict[str, Any], model_identity: dict[str, Any], tone: Any,
    glossary_data: dict[str, Any], recall_version: int, prompt_version: int,
    max_candidates: int, batch_size: int, from_chunk: int | None, to_chunk: int | None,
) -> str:
    """Hash build inputs; persist no transcript, credentials or machine paths."""
    return sha256_obj({
        "chunks": target_chunks, "range": [from_chunk, to_chunk],
        "asr": [[cid, [{key: cue.get(key) for key in
                        ("id", "sentence_id", "text_en", "start_ms", "end_ms")} for cue in cues]]
                for cid, cues in chunk_pairs],
        "meta": meta, "model": model_identity, "tone": tone,
        "packs": glossary_data.get("glossary_packs", []),
        "seeds": glossary_data.get("term_entries", {}),
        "recall_version": recall_version, "prompt_version": prompt_version,
        "max_candidates": max_candidates, "batch_size": batch_size,
    })


def _record_term_conflict(
    glossary_data: dict[str, Any],
    *,
    source: str,
    canonical_target: str,
    conflicting_target: str,
    chunk_id: str = "",
    stage: str = "living_glossary",
) -> None:
    conflicts = glossary_data.setdefault("term_conflicts", [])
    if not isinstance(conflicts, list):
        conflicts = []
        glossary_data["term_conflicts"] = conflicts
    sig = (_norm_term_key(source), _norm_term_key(conflicting_target), chunk_id)
    for c in conflicts:
        if isinstance(c, dict):
            c_sig = (
                _norm_term_key(str(c.get("source") or "")),
                _norm_term_key(str(c.get("conflicting_target") or "")),
                str(c.get("chunk_id") or ""),
            )
            if c_sig == sig:
                return
    conflicts.append(
        {
            "source": source,
            "canonical_target": canonical_target,
            "conflicting_target": conflicting_target,
            "chunk_id": chunk_id,
            "stage": stage,
            "status": "conflict",
        }
    )


def _iter_glossary_entries(
    glossary_or_data: dict[str, Any] | None,
    *,
    include_proposed: bool = False,
) -> list[dict[str, Any]]:
    if not isinstance(glossary_or_data, dict):
        return []
    if "term_entries" in glossary_or_data or "glossary" in glossary_or_data:
        gd = ensure_glossary_schema(deepcopy(glossary_or_data))
        entries = []
        for k, ent in (gd.get("term_entries") or {}).items():
            if not isinstance(ent, dict):
                continue
            status = str(ent.get("status") or "confirmed")
            if not include_proposed and status != "confirmed":
                continue
            tgt = str(ent.get("target") or "").strip()
            if not tgt:
                continue
            src = str(ent.get("source") or k)
            pol = str(ent.get("policy") or _infer_term_policy(src, tgt, str(ent.get("note") or "")))
            entries.append(
                {
                    "source": src,
                    "target": tgt,
                    "policy": pol,
                    "strictness": _infer_term_strictness(src, pol, ent.get("strictness")),
                    "note": str(ent.get("note") or "").strip(),
                    "aliases": [str(a).strip() for a in (ent.get("aliases") or []) if str(a).strip()],
                    "status": status,
                    "first_chunk": str(ent.get("first_chunk") or ""),
                    "kind": str(ent.get("kind") or ""),
                    "zh_aliases": [str(a) for a in (ent.get("zh_aliases") or []) if isinstance(a, str)],
                    "origin": str(ent.get("origin") or ""),
                    "pack_locked": bool(ent.get("pack_locked", False)),
                }
            )
        return entries

    out: list[dict[str, Any]] = []
    for k, v in glossary_or_data.items():
        if not isinstance(k, str) or not isinstance(v, str):
            continue
        kk = k.strip()
        vv = v.strip()
        if kk and vv:
            pol = _infer_term_policy(kk, vv)
            out.append(
                {
                    "source": kk,
                    "target": vv,
                    "policy": pol,
                    "strictness": _infer_term_strictness(kk, pol),
                    "note": "",
                    "aliases": [],
                    "status": "confirmed",
                    "first_chunk": "",
                }
            )
    return out


def _format_glossary_lines(glossary_or_data: dict[str, Any] | None) -> str:
    entries = _iter_glossary_entries(glossary_or_data, include_proposed=False)
    if not entries:
        return "（无额外术语表，专有名词和代码标识符保留英文）"
    lines: list[str] = []
    for ent in entries:
        src = ent["source"]
        tgt = ent["target"]
        policy = ent.get("policy", "translate")
        note = ent.get("note", "")
        if policy == "keep_with_note":
            hint = (
                f" [保留英文，绝不翻成中文且绝不加括号解释；画面译注将另行展示：{note}]"
                if note
                else " [保留英文，绝不翻成中文且绝不加括号解释]"
            )
            lines.append(f"- {src} -> {tgt}{hint}")
        elif policy == "keep":
            lines.append(f"- {src} -> {tgt} [保留英文]")
        else:
            lines.append(f"- {src} -> {tgt}")
    return "\n".join(lines)
