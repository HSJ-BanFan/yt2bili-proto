"""Economic tiered OpenAI-compatible translation pipeline: atomic glossary, duration-budgeted Tier-1, batched Tier-2 escalation, and Homura-9B fallback."""

from __future__ import annotations

import copy
import json
import math
import re
import time
import unicodedata
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict, dataclass, field, fields, replace
from difflib import SequenceMatcher
from pathlib import Path
from threading import Event
from typing import Any

from .profiles import ToneCardConfig
from . import tone_prompts

from .utils import count_spoken_syllables, extract_numbers_and_codes, read_json, sha256_obj, write_json

from .config import (
    ENV_LLM_API_KEY, ENV_LLM_BASE_URL, ENV_LLM_MODEL,
    ENV_TIER2_API_KEY, ENV_TIER2_BASE_URL, ENV_TIER2_MODEL,
    HOMURA_MODEL, INDEX_API_URL, INDEX_CALL_DEFAULTS, INDEX_USER_AGENT, TRANSLATE_MODEL,
    ConfigError, LLMConfig, LLMRequestRejectedError, StageLLMParams,
    _is_index_endpoint, _model_supports_temperature, _normalize_chat_url,
    resolve_fallback_config, resolve_llm_config, resolve_thinking_payload, resolve_tier2_config,
    resolve_stage_params, sanitize_llm_config_for_report, sanitize_llm_error, stage_call_kwargs,
    validate_extra_body,
)

_THOUGHT_TAG_RE = re.compile(r"<(?:thought|think)>.*?</(?:thought|think)>", re.DOTALL | re.IGNORECASE)

_CN_DIGIT_MAP = {
    "0": "零",
    "1": "一",
    "2": "二两",
    "3": "三",
    "4": "四",
    "5": "五",
    "6": "六",
    "7": "七",
    "8": "八",
    "9": "九",
}

_KEEP_CONCISE_ACRONYMS = {
    "PR",
    "AI",
    "API",
    "CLI",
    "DDD",
    "UI",
    "UX",
    "URL",
    "SQL",
    "CSS",
    "HTML",
    "JSON",
    "YAML",
    "HTTP",
    "HTTPS",
    "SDK",
    "IDE",
    "GPU",
    "CPU",
    "LLM",
    "MCP",
    "TTS",
    "ASR",
    "CI",
    "CD",
    "QA",
    "OS",
    "DB",
    "FPS",
    "ADR",
    "AFK",
}

# Approximate default Edge-TTS Chinese spoken rate (syllables/sec at +0%)
VOICE_SPEECH_RATE_SPS: dict[str, float] = {
    "zh-CN-YunxiNeural": 4.55,
    "zh-CN-YunyangNeural": 4.50,
    "zh-CN-YunjianNeural": 4.70,
    "zh-CN-XiaoxiaoNeural": 4.45,
}


@dataclass
class LLMCallTracker:
    """Lightweight call & latency ledger for measuring and controlling LLM economy."""

    calls: list[dict[str, Any]] = field(default_factory=list)

    def record(
        self,
        *,
        tier: str,
        stage: str,
        model: str,
        cue_count: int,
        latency_s: float,
        prompt_chars: int,
        response_chars: int,
        ok: bool,
    ) -> None:
        self.calls.append(
            {
                "tier": tier,
                "stage": stage,
                "model": model,
                "cue_count": cue_count,
                "latency_s": round(latency_s, 2),
                "prompt_chars": prompt_chars,
                "response_chars": response_chars,
                "ok": ok,
            }
        )

    def summary(self) -> dict[str, Any]:
        by_tier: dict[str, int] = {}
        by_stage: dict[str, int] = {}
        by_model: dict[str, int] = {}
        for c in self.calls:
            by_tier[c["tier"]] = by_tier.get(c["tier"], 0) + 1
            by_stage[c["stage"]] = by_stage.get(c["stage"], 0) + 1
            by_model[c["model"]] = by_model.get(c["model"], 0) + 1
        return {
            "total_calls": len(self.calls),
            "by_tier": by_tier,
            "by_stage": by_stage,
            "by_model": by_model,
            "total_latency_s": round(sum(c["latency_s"] for c in self.calls), 2),
            "total_prompt_chars": sum(c["prompt_chars"] for c in self.calls),
            "total_response_chars": sum(c["response_chars"] for c in self.calls),
            "calls": self.calls,
        }


def _strip_thought_tags(text: str) -> str:
    """Defensively strip leaked <thought>...</thought> or <think>...</think> blocks (e.g. Gemma-4 / R1)."""
    if not text:
        return ""
    cleaned = _THOUGHT_TAG_RE.sub("", text)
    # Also strip unclosed trailing <thought> block if truncated
    cleaned = re.sub(r"<(?:thought|think)>.*$", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    return cleaned.strip()


class LLMOutputTruncatedError(RuntimeError):
    """Raised when the provider finishes with finish_reason='length' before completing the response."""


_CONTEXT_LENGTH_ERROR_MARKERS = (
    "context length",
    "maximum context",
    "too many tokens",
    "prompt is too long",
    "input is too long",
    "token limit",
)


def _is_context_length_error(detail: str) -> bool:
    low = detail.lower()
    return any(marker in low for marker in _CONTEXT_LENGTH_ERROR_MARKERS)


def _llm_cache_settings(cfg: LLMConfig) -> dict[str, str]:
    safe = sanitize_llm_config_for_report(cfg)
    # Scheduling does not change inference inputs or invalidate accepted text.
    safe.pop("max_concurrency", None)
    for params in safe["stages"].values():
        params.pop("max_concurrency", None)
    safe["stages"] = {name: params for name, params in safe["stages"].items()
                      if any(value is not None for value in params.values())}
    configured = (
        safe["stages"] or cfg.extra_body
        or any(getattr(cfg, f.name) is not None for f in fields(StageLLMParams) if f.name != "max_concurrency")
        or cfg.base_url != safe["base_url"]
        or cfg.supports_temperature != _model_supports_temperature(cfg.model)
        or cfg.enable_thinking_false != _is_index_endpoint(cfg.base_url)
        or cfg.thinking_protocol != "auto"
    )
    if configured:
        # Persist only a hash of inference settings, never request extras or keys.
        return {"llm_settings": sha256_obj({"config": safe, "base_url": cfg.base_url, "extra_body": cfg.extra_body})}
    return {}


def _call_llm_api(
    prompt: str,
    *,
    llm_config: LLMConfig | None = None,
    model_override: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    retries: int | None = None,
    retry_on_timeout: bool = True,
    tracker: LLMCallTracker | None = None,
    tier: str = "tier1",
    stage: str = "translate",
    cue_count: int = 1,
    system_prompt: str | None = None,
) -> str:
    cfg = llm_config or resolve_llm_config()
    endpoint = _normalize_chat_url(cfg.base_url)
    model_name = model_override or cfg.model
    allow_temp = cfg.supports_temperature
    if model_override is not None:
        allow_temp = allow_temp and _model_supports_temperature(model_name)
    params = stage_call_kwargs(cfg, stage, cue_count)
    temperature = temperature if temperature is not None else params["temperature"]
    max_tokens = max_tokens if max_tokens is not None else params["max_tokens"]
    retries = retries if retries is not None else params["retries"]
    validate_extra_body(cfg.extra_body)
    thinking_payload = resolve_thinking_payload(cfg, stage)

    payload: dict[str, Any] = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
    }
    payload.update(cfg.extra_body)
    if system_prompt is not None:
        payload["messages"].insert(0, {"role": "system", "content": system_prompt})
    if allow_temp:
        payload["temperature"] = temperature
    payload.update(thinking_payload)

    headers = {
        "Content-Type": "application/json",
        "User-Agent": cfg.user_agent or "yt2bili-proto/1.0",
    }
    if cfg.api_key:
        headers["Authorization"] = f"Bearer {cfg.api_key}"

    last_err: Exception | None = None
    non_recoverable_http = False
    t0 = time.time()
    for attempt in range(retries):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        try:
            req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=cfg.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                choice = data["choices"][0]
                finish_reason = str(choice.get("finish_reason") or "").strip().lower()
                raw_content = ((choice.get("message") or {}).get("content") or "").strip()
                if finish_reason == "length":
                    trunc_err = LLMOutputTruncatedError(
                        sanitize_llm_error(
                            f"LLM response truncated (finish_reason=length, stage={stage}, "
                            f"max_tokens={max_tokens}, content_chars={len(raw_content)})",
                            cfg,
                        )
                    )
                    if tracker is not None:
                        tracker.record(
                            tier=tier,
                            stage=stage,
                            model=sanitize_llm_error(model_name, cfg),
                            cue_count=cue_count,
                            latency_s=time.time() - t0,
                            prompt_chars=len(prompt),
                            response_chars=len(raw_content),
                            ok=False,
                        )
                    raise trunc_err
                content = _strip_thought_tags(raw_content)
                if tracker is not None:
                    tracker.record(
                        tier=tier,
                        stage=stage,
                        model=sanitize_llm_error(model_name, cfg),
                        cue_count=cue_count,
                        latency_s=time.time() - t0,
                        prompt_chars=len(prompt),
                        response_chars=len(content),
                        ok=True,
                    )
                return content
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:350]
            except Exception:
                pass
            # Self-heal if an unknown reasoning model rejects `temperature` with HTTP 400
            if exc.code == 400 and "temperature" in detail.lower() and "temperature" in payload:
                payload.pop("temperature", None)
                continue
            last_err = RuntimeError(f"HTTP {exc.code}: {detail}" if detail else str(exc))
            if exc.code in (400, 422):
                non_recoverable_http = not _is_context_length_error(detail)
                break
            if exc.code in (408, 504) and not retry_on_timeout:
                break
            if attempt < retries - 1:
                time.sleep(1.5 * (attempt + 1))
        except TimeoutError as exc:
            last_err = exc
            if not retry_on_timeout:
                break
            if attempt < retries - 1:
                time.sleep(1.5 * (attempt + 1))
        except (urllib.error.URLError, KeyError, IndexError, json.JSONDecodeError) as exc:
            last_err = exc
            if isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, TimeoutError) and not retry_on_timeout:
                break
            if attempt < retries - 1:
                time.sleep(1.5 * (attempt + 1))

    if tracker is not None:
        tracker.record(
            tier=tier,
            stage=stage,
            model=sanitize_llm_error(model_name, cfg),
            cue_count=cue_count,
            latency_s=time.time() - t0,
            prompt_chars=len(prompt),
            response_chars=0,
            ok=False,
        )
    safe_endpoint = sanitize_llm_config_for_report(cfg)["base_url"]
    message = f"LLM API call failed ({model_name} @ {safe_endpoint}): {last_err}"
    safe_message = sanitize_llm_error(message, cfg)
    if non_recoverable_http:
        raise LLMRequestRejectedError(safe_message) from None
    raise RuntimeError(safe_message) from None


def _call_index_api(
    model: str,
    prompt: str,
    *,
    temperature: float = INDEX_CALL_DEFAULTS.temperature,
    max_tokens: int = INDEX_CALL_DEFAULTS.max_tokens,
    retries: int = INDEX_CALL_DEFAULTS.retries,
    timeout: float = LLMConfig.timeout,
    tracker: LLMCallTracker | None = None,
    stage: str = "homura",
    cue_count: int = 1,
) -> str:
    """Direct call to Bilibili free Index endpoint (used for free Homura-9B fallback)."""
    cfg = LLMConfig(
        base_url=INDEX_API_URL,
        api_key="",
        model=model,
        user_agent=INDEX_USER_AGENT,
        enable_thinking_false=True,
        supports_temperature=True,
        timeout=timeout,
    )
    return _call_llm_api(
        prompt,
        llm_config=cfg,
        temperature=temperature,
        max_tokens=max_tokens,
        retries=retries,
        tracker=tracker,
        tier="tier2-free",
        stage=stage,
        cue_count=cue_count,
    )


def _parse_json_lenient(raw: str) -> Any:
    text = _strip_thought_tags(raw).strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        for open_c, close_c in (("{", "}"), ("[", "]")):
            i = text.find(open_c)
            j = text.rfind(close_c)
            if i != -1 and j > i:
                try:
                    return json.loads(text[i : j + 1])
                except json.JSONDecodeError:
                    pass
        raise


def _clean_glossary_value(val: str) -> str:
    """Strip parenthetical translator notes or 'A/B' alternatives so TTS never reads notes aloud."""
    v = str(val).strip()
    v = re.sub(r"[（(][^）)]*[）)]", "", v).strip()
    if "/" in v and not re.match(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$", v):
        v = v.split("/", 1)[0].strip()
    v = v.strip("“”\"'")
    return v


def filter_atomic_glossary(raw_glossary: dict[str, Any] | None) -> dict[str, str]:
    """Post-filter glossary entries to strictly atomic terms (<=4 words) and concise acronyms."""
    cleaned: dict[str, str] = {}
    if not isinstance(raw_glossary, dict):
        return cleaned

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
            if kk in _KEEP_CONCISE_ACRONYMS:
                vv = kk
            elif vv.isascii() and len(vv) > len(kk) + 1:
                vv = kk

        # Only newly generated entries pass through this filter. Loaded jobs keep
        # their explicit English targets in ensure_glossary_schema.
        generic_target = GENERIC_CONCEPT_TARGETS.get(_norm_term_key(kk))
        if generic_target and _norm_term_key(vv) == _norm_term_key(kk):
            vv = generic_target
        cleaned[kk] = vv
    return cleaned


GLOSSARY_SCHEMA_V = 2

GENERIC_CONCEPT_TARGETS = {
    "concept": "概念",
    "data model": "数据模型",
    "context": "上下文",
    "clean context": "干净的上下文",
    "sub agent": "子助手",
}

_GENERIC_CONCEPT_RULE = """普通概念必须自然译成中文（concept→概念/构想，data model→数据模型，context→上下文），不能仅因技术语境就保留英文。只有明确的项目标识符、代码符号、CLI/斜杠命令、文件路径、品牌缩写和术语表明确锁定的 keep/keep_with_note 词保留英文；camelCase/snake_case/kebab-case、代码引用不可误译。"""

_ADJACENT_CUE_RULE = """相邻 cue 即使 gid 不同也要联合理解。未完成的 false start/犹豫（如 This is pretty um，下一条重说 This is pretty similar to what I was imagining here.）不能提前扩成完整中文判断而与下一条重复；只表达当前片段已说出的信息，完成的中文意图只说一次。禁止连续整句重复/近重复，禁止把修饰语悬挂在“全新的/的”处后接压缩名词；with a clean context 不可压成“净上下文子 AI 助手”，应自然说“上下文干净的新子助手”。正常中文从句允许跨 cue 自然衔接。"""

_LITERAL_SPAN_RE = re.compile(
    r"`[^`\n]+`|\"[^\"\n]+\"|(?<![A-Za-z0-9])'[^'\n]+'(?![A-Za-z0-9])"
    r"|(?<![A-Za-z0-9_])(?:/[A-Za-z0-9_./-]+|[A-Za-z]:[\\/][A-Za-z0-9_.\\/-]+|[A-Za-z0-9_.-]+[/\\][A-Za-z0-9_.\\/-]+)"
    r"|(?<![A-Za-z0-9_])(?:[A-Za-z][A-Za-z0-9_]*[_-][A-Za-z0-9_-]+|[a-z]+[A-Z][A-Za-z0-9_]*"
    r"|[A-Za-z][A-Za-z0-9_]*\.[A-Za-z0-9]+|[A-Za-z][A-Za-z0-9_]*\(\))(?![A-Za-z0-9_])"
)


def literal_text_spans(text: str) -> list[tuple[int, int]]:
    """Spans of literal code/paths/commands, excluded from prose term lint/alignment."""
    return [m.span() for m in _LITERAL_SPAN_RE.finditer(text)]


def check_untranslated_generic_concepts(
    zh_text: str, glossary_or_data: dict[str, Any] | None = None,
) -> list[str]:
    """Flag a small, explicit set of English concepts in Chinese prose, honoring keep terms."""
    text = unicodedata.normalize("NFKC", str(zh_text or ""))
    protected = literal_text_spans(text)
    for ent in _iter_glossary_entries(glossary_or_data):
        if ent["policy"] in ("keep", "keep_with_note") or ent.get("kind") == "identifier":
            for form in [ent["target"], ent["source"], *ent.get("aliases", [])]:
                protected.extend(m.span() for m in _compile_phrase_matcher(form).finditer(text))
    issues: list[str] = []
    claimed: list[tuple[int, int]] = []
    for source in sorted(GENERIC_CONCEPT_TARGETS, key=len, reverse=True):
        for match in _compile_phrase_matcher(source).finditer(text):
            a, b = match.span()
            if any(a < end and b > start for start, end in [*protected, *claimed]):
                continue
            claimed.append((a, b))
            issues.append(f"generic_english:{source}")
    return list(dict.fromkeys(issues))


_TERM_RECALL_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "when", "while", "where", "which",
    "who", "whom", "whose", "that", "this", "these", "those", "there", "here", "what", "how", "why",
    "is", "are", "was", "were", "be", "been", "being", "am", "do", "does", "did", "done", "doing",
    "have", "has", "had", "having", "will", "would", "shall", "should", "can", "could", "may",
    "might", "must", "to", "of", "in", "on", "at", "for", "with", "by", "from", "into", "onto",
    "out", "up", "down", "off", "over", "under", "about", "through", "between", "against", "without",
    "within", "across", "around", "along", "before", "after", "during", "until", "since", "as",
    "than", "so", "not", "no", "nor", "yes", "yeah", "yep", "nope", "ok", "okay", "alright", "well",
    "just", "very", "really", "actually", "basically", "literally", "pretty", "quite", "kind", "sort",
    "like", "also", "too", "even", "still", "already", "always", "never", "often", "usually", "maybe",
    "probably", "definitely", "certainly", "simply", "only", "much", "many", "more", "most", "less",
    "least", "some", "any", "each", "every", "all", "both", "few", "several", "other", "another",
    "same", "different", "such", "own", "new", "old", "good", "bad", "great", "nice", "big", "small",
    "little", "long", "short", "high", "low", "right", "left", "first", "second", "third", "last",
    "next", "previous", "current", "real", "true", "false", "sure", "clear", "simple", "easy", "hard",
    "i", "me", "my", "mine", "myself", "you", "your", "yours", "yourself", "we", "us", "our", "ours",
    "they", "them", "their", "theirs", "he", "him", "his", "she", "her", "hers", "it", "its", "itself",
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "get", "gets", "got", "getting", "make", "makes", "made", "making", "take", "takes", "took",
    "give", "gives", "gave", "go", "goes", "went", "going", "gonna", "wanna", "gotta", "come", "comes",
    "came", "see", "sees", "saw", "look", "looks", "looked", "want", "wants", "wanted", "need", "needs",
    "needed", "use", "uses", "used", "using", "try", "tries", "tried", "trying", "say", "says", "said",
    "saying", "tell", "tells", "told", "ask", "asks", "asked", "think", "thinks", "thought", "know",
    "knows", "knew", "feel", "feels", "felt", "mean", "means", "meant", "keep", "keeps", "kept",
    "let", "lets", "put", "puts", "set", "sets", "start", "starts", "started", "stop", "stops",
    "work", "works", "worked", "working", "call", "calls", "called", "calling", "show", "shows",
    "change", "changes", "changed", "move", "moves", "moved", "add", "adds", "added", "create",
    "build", "write", "read", "run", "running", "help", "helps", "find", "found", "talk", "talking",
    "thing", "things", "stuff", "way", "ways", "time", "times", "day", "part", "piece", "bit", "lot",
    "lots", "point", "case", "example", "question", "questions", "answer", "answers", "idea", "ideas",
    "something", "anything", "everything", "nothing", "someone", "anyone", "everyone", "now", "today",
    "back", "away", "again", "inside", "outside", "because", "though", "although", "however", "anyway",
    "basically", "actually", "almost", "enough", "around", "either", "neither", "whether",
    "don't", "doesn't", "didn't", "won't", "wouldn't", "can't", "couldn't", "shouldn't", "isn't",
    "aren't", "wasn't", "weren't", "haven't", "hasn't", "hadn't", "it's", "that's", "there's",
    "here's", "what's", "who's", "i'm", "you're", "we're", "they're", "i've", "you've", "we've",
    "they've", "i'll", "you'll", "we'll", "they'll", "i'd", "you'd", "we'd", "they'd", "let's",
    "video", "videos", "people", "person", "user", "users",
}

_KNOWN_PLAIN_KEEP_BRANDS = {
    "youtube", "github", "gitlab", "discord", "twitter", "slack", "notion", "figma", "linear",
    "claude", "openai", "chatgpt", "gemini", "codex", "cursor", "copilot", "anthropic", "google",
    "microsoft", "apple", "amazon", "nvidia", "vercel", "react", "python", "typescript", "javascript",
    "rust", "docker", "linux", "windows", "macos", "bilibili", "matt", "pocock",
}

_DEF_PATTERN_RE = re.compile(
    r"\b(?:new\s+term|the\s+term|term|called|call\s+(?:this|it|them)|defines?|definition\s+of|section\s+on|for\s+the\s+word)\s+"
    r"[\"'`“]?([A-Za-z][A-Za-z0-9_.\-]*(?:\s+[A-Za-z][A-Za-z0-9_.\-]*){0,2})[\"'`”]?",
    re.IGNORECASE,
)
_CODE_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:[A-Za-z][\w\-]*\.(?:md|json|ts|tsx|js|jsx|py|yaml|yml|toml|sql|sh|html|css|dev|io|ai)"
    r"|[a-z]+_[a-z0-9_]+|[a-z]+[A-Z][A-Za-z0-9]*|[A-Z]{2,5})(?![A-Za-z0-9_])"
)


def _clamp_term_note(note: str, max_chars: int = 32) -> str:
    """Clean and clamp a visual ASS term note without leaving dangling brackets or punctuation."""
    s = re.sub(r"\s+", " ", str(note or "").strip())
    if not s:
        return ""
    if len(s) > max_chars:
        s = s[:max_chars]
        # Drop any unclosed trailing parenthetical introduced by truncation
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


def _english_word_plural_regex(word: str) -> str:
    """Build a case-insensitive regex fragment matching singular/plural/possessive forms of an English word."""
    w = unicodedata.normalize("NFKC", word).strip()
    if not w:
        return ""
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9\-']*", w):
        return re.escape(w)
    low = w.lower()
    if len(low) <= 2 or low.endswith("'s"):
        return re.escape(w)
    if re.fullmatch(r"[A-Z]{2,5}", w):
        return rf"{re.escape(w)}s?"
    if low.endswith("ies") and len(low) > 4:
        stem = re.escape(w[:-3])
        return rf"(?:{stem}y|{stem}ies)(?:'s)?"
    if low.endswith("y") and len(low) > 3 and low[-2] not in "aeiou":
        stem = re.escape(w[:-1])
        return rf"(?:{stem}y|{stem}ies)(?:'s)?"
    if low.endswith(("s", "x", "z", "ch", "sh")):
        if low.endswith("s") and not low.endswith(("ss", "us", "is")) and len(low) > 4:
            # Handle plural key like "diagrams" matching "diagram" and "diagrams"
            sing = re.escape(w[:-1])
            return rf"{sing}s?(?:'s)?"
        return rf"{re.escape(w)}(?:es)?(?:'s)?"
    return rf"{re.escape(w)}s?(?:'s)?"


def _compile_phrase_matcher(phrase: str) -> re.Pattern[str]:
    """Compile a boundary-aware regex matching ``phrase`` with English inflection tolerance on its head word."""
    norm = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", phrase).strip())
    tokens = norm.split(" ")
    if not tokens:
        return re.compile(r"(?!)")
    parts: list[str] = []
    for i, tok in enumerate(tokens):
        if i == len(tokens) - 1:
            parts.append(_english_word_plural_regex(tok))
        else:
            parts.append(re.escape(tok))
    body = r"\s+".join(parts)
    starts_alnum = bool(re.match(r"^[A-Za-z0-9_]", norm))
    ends_alnum = bool(re.search(r"[A-Za-z0-9_]$", norm))
    prefix = r"(?<![A-Za-z0-9_])" if starts_alnum else ""
    suffix = r"(?![A-Za-z0-9_])" if ends_alnum else ""
    return re.compile(f"{prefix}{body}{suffix}", re.IGNORECASE)


def _infer_term_policy(source: str, target: str, note: str = "") -> str:
    src_norm = _norm_term_key(source)
    tgt_norm = _norm_term_key(target)
    if tgt_norm == src_norm or (target.isascii() and not re.search(r"[一-鿿]", target)):
        if re.fullmatch(r"[A-Z]{2,5}", source.strip()) or src_norm in _KNOWN_PLAIN_KEEP_BRANDS:
            return "keep_with_note" if note.strip() else "keep"
        return "keep_with_note" if note.strip() else "keep"
    return "translate"


def _infer_term_strictness(source: str, policy: str, explicit: str | None = None) -> str:
    """Resolve term gate strictness ('hard' or 'soft') with safe backward-compatible defaults.

    - ``keep_with_note`` and ``keep`` are always ``hard``.
    - Multi-word ``translate`` phrases (2+ words) default to ``hard``.
    - Single-word general ``translate`` terms default to ``soft`` unless explicitly marked ``hard``.
    """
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
    }
    return sha256_obj(payload)[:16]


def is_glossary_frozen_for_range(
    glossary_data: dict[str, Any] | None,
    target_chunks: list[dict[str, Any]] | None = None,
) -> bool:
    """Return True if glossary_data is globally frozen and covers target_chunks (if specified)."""
    if not isinstance(glossary_data, dict) or not bool(glossary_data.get("frozen")):
        return False
    if str(glossary_data.get("scope") or "") != "global_pass0":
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

    # Backfill term_entries for every flat glossary item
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

    # Sync confirmed term_entries back into flat glossary map and normalize strictness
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
                }
            )
        return entries

    # Flat {source: target} dict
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


def match_terms_in_text(
    text_en: str,
    glossary_or_data: dict[str, Any] | None,
    *,
    include_proposed: bool = False,
) -> list[dict[str, Any]]:
    """Shared deterministic source-term matcher (NFKC + casefold + word boundary + inflection + longest-phrase-first).

    Ensures longer composite terms (e.g. ``diagram snapshot``) claim their span before shorter
    sub-terms (e.g. ``diagram``) so downstream validators and ASS notes never double-count or conflict.
    """
    norm_text = unicodedata.normalize("NFKC", str(text_en or ""))
    if not norm_text.strip() or not glossary_or_data:
        return []

    entries = _iter_glossary_entries(glossary_or_data, include_proposed=include_proposed)
    if not entries:
        return []

    # Build (surface_form, entry) pairs sorted longest-phrase-first
    candidates: list[tuple[str, dict[str, Any]]] = []
    for ent in entries:
        forms = [ent["source"], *ent.get("aliases", [])]
        for form in dict.fromkeys(f for f in forms if f.strip()):
            candidates.append((form, ent))
    candidates.sort(key=lambda pair: (len(pair[0].split()), len(pair[0])), reverse=True)

    claimed_spans: list[tuple[int, int]] = []
    literal_spans = literal_text_spans(norm_text)

    def _overlaps(a: int, b: int) -> bool:
        for s, e in claimed_spans:
            if a < e and b > s:
                return True
        return False

    matched_by_key: dict[str, dict[str, Any]] = {}
    for surface, ent in candidates:
        pat = _compile_phrase_matcher(surface)
        for m in pat.finditer(norm_text):
            s, e = m.start(), m.end()
            if _overlaps(s, e):
                continue
            if ent["policy"] == "translate" and any(s < end and e > start for start, end in literal_spans):
                continue
            claimed_spans.append((s, e))
            key = _norm_term_key(ent["source"])
            if key not in matched_by_key:
                matched_by_key[key] = {
                    **ent,
                    "first_pos": s,
                    "matched_surface": m.group(0),
                    "spans": [(s, e)],
                }
            else:
                matched_by_key[key]["spans"].append((s, e))
                if s < matched_by_key[key]["first_pos"]:
                    matched_by_key[key]["first_pos"] = s

    results = sorted(matched_by_key.values(), key=lambda x: x["first_pos"])
    return results


def project_glossary_for_text(
    text_en: str,
    glossary_or_data: dict[str, Any] | None,
    *,
    include_proposed: bool = False,
) -> dict[str, Any]:
    """Project a full glossary down to only entries actually matched in ``text_en``."""
    domain = str(glossary_or_data.get("domain") or "") if isinstance(glossary_or_data, dict) else ""
    style = str(glossary_or_data.get("style") or "") if isinstance(glossary_or_data, dict) else ""
    matched = match_terms_in_text(text_en, glossary_or_data, include_proposed=include_proposed)
    if not matched:
        return {"domain": domain, "style": style, "glossary": {}, "term_entries": {}}
    term_entries: dict[str, dict[str, Any]] = {}
    flat: dict[str, str] = {}
    for ent in matched:
        src = ent["source"]
        flat[src] = ent["target"]
        term_entries[src] = {
            "source": src,
            "target": ent["target"],
            "policy": ent.get("policy", "translate"),
            "strictness": ent.get("strictness", _infer_term_strictness(src, ent.get("policy", "translate"))),
            "note": ent.get("note", ""),
            "aliases": list(ent.get("aliases") or []),
            "status": ent.get("status", "confirmed"),
            "first_chunk": ent.get("first_chunk", ""),
        }
    return {
        "domain": domain,
        "style": style,
        "glossary": flat,
        "term_entries": term_entries,
    }


def format_glossary_for_text(
    text_en: str,
    glossary_or_data: dict[str, Any] | None,
    *,
    include_proposed: bool = False,
) -> str:
    """Format scoped glossary instructions containing only terms matched in ``text_en``."""
    projected = project_glossary_for_text(text_en, glossary_or_data, include_proposed=include_proposed)
    return _format_glossary_lines(projected)


def _target_present_in_zh(target: str, zh_text: str) -> bool:
    """Check whether canonical ``target`` is faithfully present in Chinese text."""
    tgt = unicodedata.normalize("NFKC", str(target or "")).strip()
    zh = unicodedata.normalize("NFKC", str(zh_text or ""))
    if not tgt or not zh:
        return False
    if tgt.isascii() and not re.search(r"[一-鿿]", tgt):
        pat = _compile_phrase_matcher(tgt)
        return bool(pat.search(zh))
    return tgt in zh


def audit_group_terminology(
    group_en_list: list[str],
    group_zh_list: list[str],
    glossary_or_data: dict[str, Any] | None,
    *,
    ref_zh_list: list[str] | None = None,
) -> dict[str, Any]:
    """Tiered deterministic terminology audit for a sentence_id group.

    Returns ``{"ok": bool, "hard_issues": [...], "soft_warnings": [...], "soft_warning_details": [...]}``.
    - ``hard`` entries (``keep_with_note``, ``keep``, multi-word ``translate``, or explicitly hard entries)
      block via ``hard_issues`` on missing target or inline parenthetical gloss.
    - ``soft`` entries (single-word general ``translate``) emit non-blocking ``soft_warnings`` so
      natural POS shifts during timing rewrites are logged without causing overflow loops.
    """
    combined_en = " ".join(str(x or "") for x in group_en_list)
    combined_zh = " ".join(str(x or "") for x in group_zh_list)
    hard_issues: list[str] = list(check_untranslated_generic_concepts(combined_zh, glossary_or_data))
    soft_warnings: list[str] = []
    soft_warning_details: list[dict[str, Any]] = []

    if glossary_or_data:
        matched = match_terms_in_text(combined_en, glossary_or_data, include_proposed=False)
        for ent in matched:
            src = ent["source"]
            tgt = ent["target"]
            policy = ent.get("policy", "translate")
            strictness = str(ent.get("strictness") or _infer_term_strictness(src, policy))
            if not _target_present_in_zh(tgt, combined_zh):
                if strictness == "hard":
                    hard_issues.append(f"term_missing:{src}->{tgt}")
                else:
                    reason = f"term_soft_missing:{src}->{tgt}"
                    soft_warnings.append(reason)
                    soft_warning_details.append(
                        {
                            "source": src,
                            "target": tgt,
                            "policy": policy,
                            "strictness": strictness,
                            "reason": reason,
                        }
                    )
                continue
            if policy == "keep_with_note" and tgt.isascii():
                # Prevent inline parenthetical Chinese glosses in spoken text (notes belong only in ASS NOTE layer)
                inline_pat = re.compile(
                    rf"{re.escape(tgt)}s?\s*[（(][^）)]*[一-鿿][^）)]*[）)]",
                    re.IGNORECASE,
                )
                if inline_pat.search(combined_zh):
                    hard_issues.append(f"term_inline_gloss:{src}")

        # Import at validation time: publish projects the translator's legacy
        # schema, and all spoken/publish prose uses that same expression table.
        from .publish import align_publish_text, build_publish_expression_table

        alignment = align_publish_text(combined_zh, build_publish_expression_table(glossary_or_data), normalize=False)
        for issue in alignment["issues"]:
            if issue["type"] == "expression_drift":
                hard_issues.append(f"term_drift:{issue['source']}:{issue['surface']}->{issue['target']}")
            elif issue["type"] == "ambiguous_expression":
                hard_issues.append(f"term_ambiguous:{issue['surface']}")

    return {
        "ok": len(hard_issues) == 0,
        "hard_issues": hard_issues,
        "soft_warnings": soft_warnings,
        "soft_warning_details": soft_warning_details,
    }


def check_group_terminology(
    group_en_list: list[str],
    group_zh_list: list[str],
    glossary_or_data: dict[str, Any] | None,
    *,
    ref_zh_list: list[str] | None = None,
    soft_warnings_out: list[str] | None = None,
) -> tuple[bool, list[str]]:
    """Deterministic terminology enforcement gate for a sentence_id group.

    Verifies that every hard-strictness confirmed glossary term matched in ``group_en_list`` keeps
    its exact canonical ``target`` somewhere in ``group_zh_list``, and that ``keep_with_note`` terms
    do not leak inline parenthetical explanations into spoken TTS text. Soft-strictness misses are
    optionally appended to ``soft_warnings_out`` without blocking.
    """
    audit = audit_group_terminology(
        group_en_list,
        group_zh_list,
        glossary_or_data,
        ref_zh_list=ref_zh_list,
    )
    if soft_warnings_out is not None and audit["soft_warnings"]:
        soft_warnings_out.extend(audit["soft_warnings"])
    return bool(audit["ok"]), list(audit["hard_issues"])


_META_PREFIX_WORDS = {
    "term",
    "word",
    "concept",
    "phrase",
    "name",
    "type",
    "kind",
    "sort",
    "form",
    "part",
    "bit",
    "piece",
    "section",
    "called",
    "new",
    "old",
    "real",
    "actual",
    "main",
}


def _canonical_sing_word(tok: str) -> str:
    low = _strip_edge_punct(tok).lower()
    if low.endswith("'s") or low.endswith("’s"):
        low = low[:-2]
    if "." in low or "_" in low or "-" in low:
        return low
    if len(low) > 4 and low.endswith("ies"):
        return low[:-3] + "y"
    if len(low) > 4 and low.endswith("s") and not low.endswith(("ss", "us", "is")):
        return low[:-1]
    return low


def _canonical_phrase_key(phrase: str) -> str:
    """Singularize each English token in a phrase so 'thumbnails diagram' == 'thumbnail diagram'."""
    parts = [p for p in _norm_term_key(phrase).split() if p]
    if not parts:
        return ""
    return " ".join(_canonical_sing_word(p) for p in parts)


def _existing_glossary_keys(glossary_data: dict[str, Any] | None) -> set[str]:
    gd = ensure_glossary_schema(dict(glossary_data or {}))
    existing_keys: set[str] = set()
    for ent in _iter_glossary_entries(gd, include_proposed=True):
        existing_keys.add(_norm_term_key(ent["source"]))
        existing_keys.add(_canonical_phrase_key(ent["source"]))
        for a in ent.get("aliases") or []:
            existing_keys.add(_norm_term_key(a))
            existing_keys.add(_canonical_phrase_key(a))
        src_low = _norm_term_key(ent["source"])
        if src_low.endswith("s") and len(src_low) > 4:
            existing_keys.add(src_low[:-1])
        else:
            existing_keys.add(src_low + "s")
    return existing_keys


def _collect_cue_term_signals(
    cues: list[dict[str, Any]],
    existing_keys: set[str],
) -> dict[str, Any]:
    """Deterministically collect unigram, 2-3gram, definitional, and code/filename signals from cues."""
    unigram_counts: Counter[str] = Counter()
    unigram_display: dict[str, Counter[str]] = {}
    ngram_counts: Counter[str] = Counter()
    ngram_display: dict[str, Counter[str]] = {}
    def_hits: Counter[str] = Counter()
    code_hits: Counter[str] = Counter()
    examples_by_key: dict[str, list[str]] = {}

    def _add_example(key: str, sent: str) -> None:
        arr = examples_by_key.setdefault(key, [])
        clean_s = sent.strip()
        if clean_s and clean_s not in arr and len(arr) < 3:
            arr.append(clean_s[:160])

    token_re = re.compile(r"[A-Za-z][A-Za-z0-9_.\-']*")
    for cue in cues:
        txt = unicodedata.normalize("NFKC", str(cue.get("text_en") or ""))
        if not txt.strip():
            continue

        # 1) Code / filename / acronym tokens
        for m in _CODE_TOKEN_RE.finditer(txt):
            tok = m.group(0).strip(".")
            if len(tok) < 2 or tok.lower() in _TERM_RECALL_STOPWORDS:
                continue
            k = _norm_term_key(tok)
            if k in existing_keys:
                continue
            code_hits[k] += 1
            unigram_display.setdefault(k, Counter())[tok] += 1
            _add_example(k, txt)

        # 2) Definitional pattern hits ("new term X", "called X", "section on X")
        for m in _DEF_PATTERN_RE.finditer(txt):
            raw_phrase = re.sub(r"\s+", " ", m.group(1).strip(" .,:;\"'"))
            words = [w for w in raw_phrase.split() if w]
            while words and (words[0].lower() in _TERM_RECALL_STOPWORDS or words[0].lower() in _META_PREFIX_WORDS):
                words.pop(0)
            while words and words[-1].lower() in _TERM_RECALL_STOPWORDS:
                words.pop()
            if not words or len(words) > 3:
                continue
            phrase = " ".join(words)
            if len(phrase) < 3:
                continue
            pk = _canonical_phrase_key(phrase)
            if not pk or pk in existing_keys:
                continue
            def_hits[pk] += 1
            ngram_display.setdefault(pk, Counter())[phrase] += 1
            _add_example(pk, txt)

        # 3) Word tokens for unigrams + 2-3 grams (strip trailing sentence punctuation while preserving filenames like glossary.md)
        raw_toks = [_strip_edge_punct(m.group(0)) for m in token_re.finditer(txt)]
        clean_toks = [t for t in raw_toks if len(t) >= 2]
        for tok in clean_toks:
            low = tok.lower()
            if low in _TERM_RECALL_STOPWORDS or len(low) < 3:
                continue
            ck = _canonical_sing_word(low)
            if ck in _TERM_RECALL_STOPWORDS or ck in existing_keys:
                continue
            unigram_counts[ck] += 1
            disp = tok[:-1] if (tok.lower().endswith("s") and ck == tok.lower()[:-1]) else tok
            unigram_display.setdefault(ck, Counter())[disp] += 1
            _add_example(ck, txt)

        for n_len in (2, 3):
            for idx in range(0, len(clean_toks) - n_len + 1):
                span = clean_toks[idx : idx + n_len]
                lows = [t.lower() for t in span]
                if lows[0] in _TERM_RECALL_STOPWORDS or lows[0] in _META_PREFIX_WORDS or lows[-1] in _TERM_RECALL_STOPWORDS:
                    continue
                if n_len == 3 and lows[1] in _TERM_RECALL_STOPWORDS and lows[1] not in ("to", "of", "in"):
                    continue
                canon_parts = [_canonical_sing_word(w) for w in lows]
                pk = " ".join(canon_parts)
                if not pk or pk in existing_keys:
                    continue
                ngram_counts[pk] += 1
                disp_parts = [
                    w[:-2] if (w.lower().endswith("'s") or w.lower().endswith("’s"))
                    else (w[:-1] if (w.lower().endswith("s") and cp == w.lower()[:-1]) else w)
                    for w, cp in zip(span, canon_parts)
                ]
                ngram_display.setdefault(pk, Counter())[" ".join(disp_parts)] += 1
                _add_example(pk, txt)

    return {
        "unigram_counts": unigram_counts,
        "unigram_display": unigram_display,
        "ngram_counts": ngram_counts,
        "ngram_display": ngram_display,
        "def_hits": def_hits,
        "code_hits": code_hits,
        "examples_by_key": examples_by_key,
    }


def recall_chunk_term_candidates(
    cues: list[dict[str, Any]],
    glossary_data: dict[str, Any] | None = None,
    *,
    max_candidates: int = 18,
) -> list[dict[str, Any]]:
    """Stage 1: Local deterministic candidate term recall across ALL cues of a chunk before Block 1.

    Combines bursty unigrams/bigrams/trigrams, definitional discourse patterns (``called X``,
    ``new term X``), and code/filename/acronym tokens without any LLM calls.
    """
    if not cues:
        return []

    existing_keys = _existing_glossary_keys(glossary_data)
    sig = _collect_cue_term_signals(cues, existing_keys)
    unigram_counts: Counter[str] = sig["unigram_counts"]
    unigram_display: dict[str, Counter[str]] = sig["unigram_display"]
    ngram_counts: Counter[str] = sig["ngram_counts"]
    ngram_display: dict[str, Counter[str]] = sig["ngram_display"]
    def_hits: Counter[str] = sig["def_hits"]
    code_hits: Counter[str] = sig["code_hits"]
    examples_by_key: dict[str, list[str]] = sig["examples_by_key"]

    scored: list[dict[str, Any]] = []
    seen_out: set[str] = set()

    # Collect multi-word phrases first (freq >= 2 OR definitional hit)
    recalled_phrases: list[tuple[str, int]] = []
    for pk, cnt in ngram_counts.items():
        d_cnt = def_hits.get(pk, 0)
        if cnt >= 2 or d_cnt >= 1:
            recalled_phrases.append((pk, cnt))
    for pk, d_cnt in def_hits.items():
        if pk not in ngram_counts and " " in pk and d_cnt >= 1:
            recalled_phrases.append((pk, max(1, ngram_counts.get(pk, 0))))

    for pk, cnt in recalled_phrases:
        if pk in existing_keys or pk in seen_out:
            continue
        disp = ngram_display.get(pk, Counter()).most_common(1)[0][0] if pk in ngram_display else pk
        d_cnt = def_hits.get(pk, 0)
        signals = [f"freq={cnt}"]
        if d_cnt > 0:
            signals.append(f"definitional={d_cnt}")
        score = cnt * 2.4 + d_cnt * 4.5 + (0.8 if len(pk.split()) >= 2 else 0.0)
        scored.append(
            {
                "term": disp,
                "key": pk,
                "freq": int(cnt),
                "score": round(score, 2),
                "signals": signals,
                "examples": examples_by_key.get(pk, [])[:2],
            }
        )
        seen_out.add(pk)

    # Collect unigrams & code tokens (freq >= 3 OR definitional OR code/filename token)
    phrase_freq_by_word: Counter[str] = Counter()
    for pk, cnt in recalled_phrases:
        for w in pk.split():
            phrase_freq_by_word[w] += cnt

    all_uni_keys = set(unigram_counts.keys()) | set(code_hits.keys()) | {k for k in def_hits if " " not in k}
    for uk in all_uni_keys:
        if uk in existing_keys or uk in seen_out:
            continue
        cnt = unigram_counts.get(uk, 0)
        c_cnt = code_hits.get(uk, 0)
        d_cnt = def_hits.get(uk, 0)
        disp = unigram_display.get(uk, Counter()).most_common(1)[0][0] if uk in unigram_display else uk
        is_file_or_ident = bool("." in disp or "_" in disp or re.search(r"[a-z][A-Z]", disp))
        if not (cnt >= 3 or d_cnt >= 1 or (is_file_or_ident and c_cnt >= 1) or c_cnt >= 2):
            continue
        standalone_est = max(0, cnt - phrase_freq_by_word.get(uk, 0))
        if phrase_freq_by_word.get(uk, 0) >= 2 and standalone_est < 2 and d_cnt == 0 and not is_file_or_ident:
            continue
        signals = [f"freq={max(cnt, c_cnt)}"]
        if d_cnt > 0:
            signals.append(f"definitional={d_cnt}")
        if c_cnt > 0:
            signals.append(f"code_or_acronym={c_cnt}")
        score = max(cnt, c_cnt) * 1.5 + d_cnt * 4.5 + (3.0 if is_file_or_ident else 0.0)
        scored.append(
            {
                "term": disp,
                "key": uk,
                "freq": int(max(cnt, c_cnt)),
                "score": round(score, 2),
                "signals": signals,
                "examples": examples_by_key.get(uk, [])[:2],
            }
        )
        seen_out.add(uk)

    scored.sort(key=lambda x: (-x["score"], -x["freq"], x["term"]))
    return scored[:max_candidates]


def _normalize_chunks_cues_input(
    chunks_cues: (
        list[tuple[Any, list[dict[str, Any]]]]
        | dict[str, list[dict[str, Any]]]
        | list[list[dict[str, Any]]]
    ),
) -> list[tuple[str, list[dict[str, Any]]]]:
    if isinstance(chunks_cues, dict):
        return [(str(k), list(v or [])) for k, v in chunks_cues.items()]
    out: list[tuple[str, list[dict[str, Any]]]] = []
    for idx, item in enumerate(chunks_cues or []):
        if isinstance(item, tuple) and len(item) == 2:
            head, cues = item
            cid = str(head.get("chunk_id") if isinstance(head, dict) else head or f"chunk_{idx:03d}")
            out.append((cid, list(cues or [])))
        elif isinstance(item, dict) and "cues" in item:
            out.append((str(item.get("chunk_id") or f"chunk_{idx:03d}"), list(item.get("cues") or [])))
        elif isinstance(item, list):
            out.append((f"chunk_{idx:03d}", list(item)))
    return out


def recall_global_term_candidates(
    chunks_cues: (
        list[tuple[Any, list[dict[str, Any]]]]
        | dict[str, list[dict[str, Any]]]
        | list[list[dict[str, Any]]]
    ),
    glossary_data: dict[str, Any] | None = None,
    *,
    max_candidates: int = 48,
) -> list[dict[str, Any]]:
    """Pass-0 global deterministic candidate recall across all chunks' cues.

    Scores candidates by cross-chunk document frequency (``doc_freq``), total corpus frequency,
    per-chunk local burstiness (``max_chunk_freq``), definitional patterns, and code/filename tokens.
    """
    chunk_pairs = _normalize_chunks_cues_input(chunks_cues)
    if not chunk_pairs:
        return []

    existing_keys = _existing_glossary_keys(glossary_data)

    uni_total: Counter[str] = Counter()
    uni_df: Counter[str] = Counter()
    uni_burst: Counter[str] = Counter()
    uni_display: dict[str, Counter[str]] = {}

    ng_total: Counter[str] = Counter()
    ng_df: Counter[str] = Counter()
    ng_burst: Counter[str] = Counter()
    ng_display: dict[str, Counter[str]] = {}

    def_total: Counter[str] = Counter()
    code_total: Counter[str] = Counter()
    examples_by_key: dict[str, list[str]] = {}

    for _, cues in chunk_pairs:
        if not cues:
            continue
        sig = _collect_cue_term_signals(cues, existing_keys)
        for k, cnt in sig["unigram_counts"].items():
            uni_total[k] += cnt
            uni_df[k] += 1
            if cnt > uni_burst[k]:
                uni_burst[k] = cnt
        for k, disp_c in sig["unigram_display"].items():
            uni_display.setdefault(k, Counter()).update(disp_c)
        for k, cnt in sig["ngram_counts"].items():
            ng_total[k] += cnt
            ng_df[k] += 1
            if cnt > ng_burst[k]:
                ng_burst[k] = cnt
        for k, disp_c in sig["ngram_display"].items():
            ng_display.setdefault(k, Counter()).update(disp_c)
        for k, cnt in sig["def_hits"].items():
            def_total[k] += cnt
        for k, cnt in sig["code_hits"].items():
            code_total[k] += cnt
            if k not in sig["unigram_counts"]:
                uni_df[k] += 1
            if cnt > uni_burst[k]:
                uni_burst[k] = cnt
        for k, exs in sig["examples_by_key"].items():
            arr = examples_by_key.setdefault(k, [])
            for ex in exs:
                if ex not in arr and len(arr) < 3:
                    arr.append(ex)

    scored: list[dict[str, Any]] = []
    seen_out: set[str] = set()

    # 1) Multi-word phrases: recurring across >=2 chunks, locally bursty (>=2), or definitional
    recalled_phrases: list[tuple[str, int]] = []
    for pk, tot in ng_total.items():
        df = ng_df.get(pk, 0)
        d_cnt = def_total.get(pk, 0)
        if df >= 2 or tot >= 2 or d_cnt >= 1:
            recalled_phrases.append((pk, tot))
    for pk, d_cnt in def_total.items():
        if pk not in ng_total and " " in pk and d_cnt >= 1:
            recalled_phrases.append((pk, max(1, ng_total.get(pk, 0))))

    for pk, tot in recalled_phrases:
        if pk in existing_keys or pk in seen_out:
            continue
        disp = ng_display.get(pk, Counter()).most_common(1)[0][0] if pk in ng_display else pk
        df = max(1, ng_df.get(pk, 0))
        burst = max(1, ng_burst.get(pk, 0))
        d_cnt = def_total.get(pk, 0)
        signals = [f"freq={tot}", f"chunks={df}", f"burst={burst}"]
        if d_cnt > 0:
            signals.append(f"definitional={d_cnt}")
        score = tot * 1.8 + (df ** 1.4) * 3.5 + burst * 1.4 + d_cnt * 5.0 + 1.2
        scored.append(
            {
                "term": disp,
                "key": pk,
                "freq": int(tot),
                "doc_freq": int(df),
                "max_chunk_freq": int(burst),
                "score": round(score, 2),
                "signals": signals,
                "examples": examples_by_key.get(pk, [])[:2],
            }
        )
        seen_out.add(pk)

    # 2) Unigrams & code/filename/acronym tokens
    phrase_freq_by_word: Counter[str] = Counter()
    for pk, tot in recalled_phrases:
        for w in pk.split():
            phrase_freq_by_word[w] += tot

    all_uni_keys = set(uni_total.keys()) | set(code_total.keys()) | {k for k in def_total if " " not in k}
    for uk in all_uni_keys:
        if uk in existing_keys or uk in seen_out:
            continue
        tot = uni_total.get(uk, 0)
        c_cnt = code_total.get(uk, 0)
        d_cnt = def_total.get(uk, 0)
        df = max(1, uni_df.get(uk, 0))
        burst = max(1, uni_burst.get(uk, 0))
        disp = uni_display.get(uk, Counter()).most_common(1)[0][0] if uk in uni_display else uk
        is_file_or_ident = bool("." in disp or "_" in disp or re.search(r"[a-z][A-Z]", disp))
        if not (
            (is_file_or_ident and c_cnt >= 1)
            or d_cnt >= 1
            or c_cnt >= 2
            or df >= 2
            or burst >= 3
        ):
            continue
        standalone_est = max(0, tot - phrase_freq_by_word.get(uk, 0))
        if phrase_freq_by_word.get(uk, 0) >= 2 and standalone_est < 2 and d_cnt == 0 and not is_file_or_ident:
            continue
        eff_tot = max(tot, c_cnt)
        signals = [f"freq={eff_tot}", f"chunks={df}", f"burst={burst}"]
        if d_cnt > 0:
            signals.append(f"definitional={d_cnt}")
        if c_cnt > 0:
            signals.append(f"code_or_acronym={c_cnt}")
        score = eff_tot * 1.2 + (df ** 1.4) * 3.2 + burst * 1.2 + d_cnt * 5.0 + (3.5 if is_file_or_ident else 0.0)
        scored.append(
            {
                "term": disp,
                "key": uk,
                "freq": int(eff_tot),
                "doc_freq": int(df),
                "max_chunk_freq": int(burst),
                "score": round(score, 2),
                "signals": signals,
                "examples": examples_by_key.get(uk, [])[:2],
            }
        )
        seen_out.add(uk)

    scored.sort(key=lambda x: (-x["score"], -x["doc_freq"], -x["freq"], x["term"]))
    return scored[:max_candidates]


_GLOSSARY_CLASSIFY_RULES_PROMPT = f"""分类规则（严格遵守）：
{_GENERIC_CONCEPT_RULE}
1. **`keep_with_note`（A类：核心领域实体 / 代码概念 / 文件名 / 项目自定义专名）**：
   - 例如 `diagram`、`diagram snapshot`、`active diagram`、`glossary.md`、`restore to head`、`skills` 等在本视频中被当作核心领域模型、对象实体或代码符号讨论的词；
   - **`target` 必须保留英文原词**（配音和底部双语字幕直接说/写英文，不翻成中文）；
   - **`note` 给 1 句精炼中文画面译注（6~18 个汉字）**，仅用于屏幕角落 ASS 浮层视觉注释（绝不让配音朗读），讲清它在本视频语境里指什么（例如 `"本项目的可视化设计图对象"`、`"当前图表的不可变快照版本"`）；
   - `strictness` 必须为 `"hard"`；若上下文语义清晰则 `status="confirmed"`，否则 `status="proposed"`。
2. **`keep`（通用行业缩写 / 产品与人名品牌）**：
   - 例如 `AI`、`PR`、`API`、`CLI`、`YouTube`、`GitHub`、`Claude` 等观众早已熟知的英文缩写或品牌名；
   - `target` 保留英文，`note` 留空 `""`（避免在画面上刷屏解释常识缩写），`strictness` 为 `"hard"`。
3. **`translate`（B类：适合自然中文口语本土化的非代码普通概念词）**：
   - **最短核心词素原则（极其重要）**：必须优先采用 **2~3 字最短核心中文词素**，绝不锁死冗长四字名词化后缀，确保兼容中英文名词与动词转换（例如 `prototype` -> `"原型"` 而非 `"原型设计"`，这样“三个原型”与“搭个原型”都自然合规；`thumbnail` -> `"封面图"`；`clip` -> `"切片"`；`grilling session` -> `"深度盘问"`；`glossary` -> `"术语表"`）；
   - `target` 给唯一干净中文口语译法（禁止括号/斜杠），`note` 留空 `""`，`status="confirmed"`；
   - `strictness`：2个词及以上的固定短语（如 `grilling session`、`stacked diffs`、`plan mode`、`smart zone`）填 `"hard"`；单词普通概念词填 `"soft"`（仅极少不能被英文替代的核心术语名词如 `glossary` 可填 `"hard"`）。
4. **`ignore`（C类：普通日常动词/形容词/只出现一次的偶发泛化词/不值得锁定的词，如 `background`、`thing`、`kind`）**：直接忽略。"""


def _apply_term_classification_decisions(
    glossary_data: dict[str, Any],
    decisions: list[Any],
    *,
    chunk_id: str = "",
    stage: str = "pre_block_classify",
) -> tuple[list[dict[str, Any]], bool]:
    """Validate and apply 4-way classification decisions onto glossary_data without overwriting canonical entries."""
    ensure_glossary_schema(glossary_data)
    glossary = glossary_data["glossary"]
    term_entries = glossary_data["term_entries"]
    existing_lower = {_norm_term_key(k): k for k in glossary}
    existing_entry_lower = {_norm_term_key(k): k for k in term_entries}
    existing_canon_map = {_canonical_phrase_key(k): k for k in term_entries if _canonical_phrase_key(k)}
    for k, ent in term_entries.items():
        if isinstance(ent, dict):
            for a in ent.get("aliases") or []:
                ak = _canonical_phrase_key(str(a))
                if ak:
                    existing_canon_map.setdefault(ak, k)

    added_entries: list[dict[str, Any]] = []
    changed = False

    for dec in decisions:
        if not isinstance(dec, dict):
            continue
        action = str(dec.get("action") or "ignore").strip().lower()
        if action not in ("keep_with_note", "keep", "translate"):
            continue
        src = re.sub(r"\s+", " ", _strip_edge_punct(str(dec.get("source") or "")))
        if not src or len(src.split()) > 4 or len(src) > 48:
            continue
        src_words = src.split()
        if len(src_words) >= 2 and src_words[0].lower() in _META_PREFIX_WORDS:
            continue
        src_key = _norm_term_key(src)
        src_canon = _canonical_phrase_key(src)

        if action in ("keep_with_note", "keep"):
            tgt = _strip_edge_punct(_clean_glossary_value(str(dec.get("target") or src))) or src
            if re.search(r"[一-鿿]", tgt):
                tgt = src
        else:
            tgt = _clean_glossary_value(str(dec.get("target") or ""))
            if not tgt:
                continue

        kind = str(dec.get("kind") or "")
        explicit_strictness = dec.get("strictness")
        if src_key in GENERIC_CONCEPT_TARGETS and kind != "identifier":
            if action != "translate":
                explicit_strictness = None
            action = "translate"
            if not re.search(r"[一-鿿]", tgt):
                tgt = GENERIC_CONCEPT_TARGETS[src_key]

        note = _clamp_term_note(str(dec.get("note") or ""))
        if action != "keep_with_note":
            note = ""

        status = str(dec.get("status") or "confirmed").strip().lower()
        if status not in ("confirmed", "proposed"):
            status = "confirmed"

        strictness = _infer_term_strictness(src, action, explicit_strictness)

        aliases = [
            re.sub(r"\s+", " ", str(a).strip())
            for a in (dec.get("aliases") or [])
            if isinstance(a, str) and str(a).strip() and _norm_term_key(str(a)) != src_key
        ][:4]

        # Canonical plural/possessive dedup
        if src_key not in existing_lower and src_canon and src_canon in existing_canon_map:
            canon_k = existing_canon_map[src_canon]
            ent = term_entries.get(canon_k)
            if isinstance(ent, dict) and _norm_term_key(canon_k) != src_key:
                cur_aliases = list(ent.get("aliases") or [])
                if all(_norm_term_key(a) != src_key for a in cur_aliases) and len(cur_aliases) < 6:
                    cur_aliases.append(src)
                    ent["aliases"] = cur_aliases
                    changed = True
            continue

        # Never overwrite an already-confirmed glossary entry; log conflict if target differs
        if src_key in existing_lower:
            canon_k = existing_lower[src_key]
            canon_v = str(glossary[canon_k])
            if _norm_term_key(tgt) != _norm_term_key(canon_v):
                _record_term_conflict(
                    glossary_data,
                    source=canon_k,
                    canonical_target=canon_v,
                    conflicting_target=tgt,
                    chunk_id=chunk_id,
                    stage=stage,
                )
                changed = True
            elif action == "keep_with_note" and note:
                ent = term_entries.get(canon_k)
                if isinstance(ent, dict) and not ent.get("note") and _norm_term_key(canon_v) == src_key:
                    ent["policy"] = "keep_with_note"
                    ent["strictness"] = "hard"
                    ent["note"] = note
                    changed = True
            continue

        if src_key in existing_entry_lower:
            continue

        entry = {
            "source": src,
            "target": tgt,
            "policy": action,
            "strictness": strictness,
            "note": note,
            "aliases": aliases,
            "status": status,
            "first_chunk": chunk_id,
            **({"kind": kind} if kind else {}),
        }
        term_entries[src] = entry
        existing_entry_lower[src_key] = src
        if src_canon:
            existing_canon_map[src_canon] = src
        if status == "confirmed":
            glossary[src] = tgt
            existing_lower[src_key] = src
        added_entries.append(entry)
        changed = True

    return added_entries, changed


def build_global_pass0_glossary(
    chunks_cues: (
        list[tuple[Any, list[dict[str, Any]]]]
        | dict[str, list[dict[str, Any]]]
        | list[list[dict[str, Any]]]
    ),
    *,
    meta: dict[str, Any],
    glossary_path: Path | None = None,
    force: bool = False,
    llm_config: LLMConfig | None = None,
    tracker: LLMCallTracker | None = None,
    max_candidates: int = 48,
    batch_size: int = 24,
    from_chunk: int | None = None,
    to_chunk: int | None = None,
    tone: ToneCardConfig | None = None,
) -> dict[str, Any]:
    """Pass-0 Phase 2: Global statistical recall + 1-2 batched LLM 4-way classifications -> frozen glossary.json."""
    cfg = llm_config or resolve_llm_config()
    chunk_pairs = _normalize_chunks_cues_input(chunks_cues)
    target_chunk_objs: list[dict[str, Any]] = []
    if isinstance(chunks_cues, list):
        for item in chunks_cues:
            if isinstance(item, tuple) and isinstance(item[0], dict):
                target_chunk_objs.append(item[0])

    if glossary_path is not None and glossary_path.exists() and not force:
        loaded = ensure_glossary_schema(read_json(glossary_path))
        if is_glossary_frozen_for_range(loaded, target_chunk_objs or None):
            return loaded
        glossary_data = loaded
    else:
        glossary_data = ensure_glossary_schema(
            {
                "schema_version": GLOSSARY_SCHEMA_V,
                "revision": 1,
                "video_id": meta.get("video_id", ""),
                "model": cfg.model,
                "domain": "",
                "style": "",
                "scope": "global_pass0",
                "frozen": False,
                "glossary": {},
                "term_entries": {},
                "term_conflicts": [],
            }
        )

    candidates = recall_global_term_candidates(chunk_pairs, glossary_data, max_candidates=max_candidates)
    chapters_txt = " | ".join(c["title"] for c in (meta.get("chapters") or [])[:25])
    desc = (meta.get("description") or "")[:800]

    batches: list[list[dict[str, Any]]] = []
    eff_bs = max(1, int(batch_size))
    if candidates:
        for i in range(0, len(candidates), eff_bs):
            batches.append(candidates[i : i + eff_bs])
    batches = batches[:2]

    any_changed = False
    for b_idx, batch in enumerate(batches):
        existing_txt = _format_glossary_lines(glossary_data)
        cand_payload = [
            {
                "term": c["term"],
                "freq": c["freq"],
                "doc_freq": c.get("doc_freq", 1),
                "signals": c["signals"],
                "examples": c["examples"],
            }
            for c in batch
        ]
        meta_fields = (
            '  "domain": "所属领域（如软件工程/游戏实况/科普/访谈）",\n'
            '  "style": "一句话描述适合中文配音的口吻风格",\n'
            if b_idx == 0 and (not glossary_data.get("domain") or not glossary_data.get("style"))
            else ""
        )
        prompt = f"""你是专业中文科技/泛娱乐视频本地化术语总监。这是全片 Pass-0 全局术语蓝图构建（批次 {b_idx + 1}/{len(batches)}），请对全片范围跨段落召回的候选词做一次**四选一分类并冻结全片词典**，保证从第 0 分钟到最后一分钟术语完全一致。

视频标题：{meta.get('title', '')}
作者：{meta.get('uploader', '')}
章节：{chapters_txt}
简介：{desc}
已有术语表（绝不覆盖已有词条）：
{existing_txt}

{_GLOSSARY_CLASSIFY_RULES_PROMPT}

重要要求：本次共提供 {len(cand_payload)} 个候选词，`decisions` 数组必须覆盖下方全部 {len(cand_payload)} 个候选词（每项一个决策对象，`source` 对应候选词原文；不需要锁定的请显式填 `"action": "ignore"`，禁止遗漏或返回空数组）。

严格输出一个 JSON 对象，不要代码块或解释：
{{
{meta_fields}  "decisions": [
    {{
      "source": "候选英文原词",
      "action": "keep_with_note | keep | translate | ignore",
      "strictness": "hard | soft",
      "target": "最终配音/字幕用词（keep_with_note/keep 填英文，translate 填2-3字最短核心中文）",
      "note": "仅 keep_with_note 填写 6-18 字中文画面译注，其余留空",
      "aliases": ["可选同义/变体英文"],
      "status": "confirmed | proposed"
    }}
  ]
}}

全片候选词：
{json.dumps(cand_payload, ensure_ascii=False, indent=2)}"""

        try:
            raw = _call_llm_api(
                prompt,
                **({"system_prompt": tone_prompts.build_chunk_glossary_system_prompt(tone)} if tone else {}),
                llm_config=cfg,
                **stage_call_kwargs(cfg, "glossary_pass0_global", len(batch)),
                tracker=tracker,
                tier="tier1",
                stage="glossary_pass0_global",
                cue_count=len(batch),
            )
            parsed = _parse_json_lenient(raw)
        except (ConfigError, LLMRequestRejectedError):
            raise
        except Exception as exc:
            raise RuntimeError(
                f"Pass-0 global glossary classification failed on batch {b_idx + 1}/{len(batches)}: {exc}"
            ) from exc

        if isinstance(parsed, dict):
            decisions_raw = parsed.get("decisions")
            if not isinstance(decisions_raw, list) or len(decisions_raw) == 0:
                raise RuntimeError(
                    f"Pass-0 global glossary classification returned empty/missing 'decisions' list on batch {b_idx + 1}/{len(batches)}"
                )
            decisions = decisions_raw
        elif isinstance(parsed, list) and len(parsed) > 0:
            decisions = parsed
        else:
            raise RuntimeError(
                f"Pass-0 global glossary classification returned invalid/empty JSON payload on batch {b_idx + 1}/{len(batches)}"
            )

        valid_actions = {"keep_with_note", "keep", "translate", "ignore"}
        covered_keys: set[str] = set()
        for d_idx, dec in enumerate(decisions):
            if not isinstance(dec, dict):
                raise RuntimeError(
                    f"Pass-0 global glossary classification returned non-object decision[{d_idx}] on batch {b_idx + 1}/{len(batches)}"
                )
            src_raw = dec.get("source")
            src_clean = re.sub(r"\s+", " ", _strip_edge_punct(src_raw)).strip() if isinstance(src_raw, str) else ""
            if not src_clean:
                raise RuntimeError(
                    f"Pass-0 global glossary classification returned decision[{d_idx}] with missing/empty 'source' on batch {b_idx + 1}/{len(batches)}"
                )
            act_raw = dec.get("action")
            act = act_raw.strip().lower() if isinstance(act_raw, str) else ""
            if act not in valid_actions:
                raise RuntimeError(
                    f"Pass-0 global glossary classification returned invalid action {act_raw!r} for source {src_clean!r} on batch {b_idx + 1}/{len(batches)}"
                )
            if act == "translate" and not _clean_glossary_value(str(dec.get("target") or "")):
                raise RuntimeError(
                    f"Pass-0 global glossary classification returned empty 'target' for translate decision {src_clean!r} on batch {b_idx + 1}/{len(batches)}"
                )
            names_for_dec = [src_clean]
            if isinstance(dec.get("aliases"), list):
                names_for_dec.extend(str(a).strip() for a in dec["aliases"] if isinstance(a, str) and a.strip())
            for nm in names_for_dec:
                nk = _norm_term_key(nm)
                ck = _canonical_phrase_key(nm)
                if nk:
                    covered_keys.add(nk)
                    if nk.endswith("s") and len(nk) > 4:
                        covered_keys.add(nk[:-1])
                    else:
                        covered_keys.add(nk + "s")
                if ck:
                    covered_keys.add(ck)

        missing_cands = [
            str(c.get("term") or "")
            for c in batch
            if _norm_term_key(str(c.get("term") or "")) not in covered_keys
            and _canonical_phrase_key(str(c.get("term") or "")) not in covered_keys
        ]
        if missing_cands:
            raise RuntimeError(
                f"Pass-0 global glossary classification missing decisions on batch {b_idx + 1}/{len(batches)} for candidate(s): "
                f"{', '.join(missing_cands[:8])}"
            )

        if isinstance(parsed, dict):
            if not glossary_data.get("domain") and isinstance(parsed.get("domain"), str) and parsed["domain"].strip():
                glossary_data["domain"] = parsed["domain"].strip()
                any_changed = True
            if not glossary_data.get("style") and isinstance(parsed.get("style"), str) and parsed["style"].strip():
                glossary_data["style"] = parsed["style"].strip()
                any_changed = True

        added, chg = _apply_term_classification_decisions(
            glossary_data,
            decisions,
            chunk_id="pass0",
            stage="pass0_global",
        )
        if added or chg:
            any_changed = True

    if not glossary_data.get("domain"):
        glossary_data["domain"] = "通用内容"
    if not glossary_data.get("style"):
        glossary_data["style"] = "自然口语化中文解说"

    chunk_ids = [cid for cid, _ in chunk_pairs]
    chunk_indices = [int(ch.get("chunk_index", idx)) for idx, ch in enumerate(target_chunk_objs)] if target_chunk_objs else []
    eff_from = from_chunk if from_chunk is not None else (min(chunk_indices) if chunk_indices else 0)
    eff_to = to_chunk if to_chunk is not None else (max(chunk_indices) if chunk_indices else max(0, len(chunk_ids) - 1))

    glossary_data["video_id"] = meta.get("video_id", glossary_data.get("video_id", ""))
    glossary_data["model"] = cfg.model
    glossary_data["scope"] = "global_pass0"
    glossary_data["frozen"] = True
    glossary_data["frozen_range"] = {
        "from_chunk": int(eff_from),
        "to_chunk": int(eff_to),
        "chunk_ids": chunk_ids,
    }
    if any_changed:
        glossary_data["revision"] = int(glossary_data.get("revision") or 1) + 1
    else:
        glossary_data["revision"] = max(1, int(glossary_data.get("revision") or 1))
    ensure_glossary_schema(glossary_data)

    if glossary_path is not None:
        write_json(glossary_path, glossary_data)
    return glossary_data


def enrich_chunk_glossary_before_translate(
    cues: list[dict[str, Any]],
    *,
    meta: dict[str, Any],
    chunk: dict[str, Any],
    glossary_data: dict[str, Any],
    glossary_path: Path | None = None,
    llm_config: LLMConfig | None = None,
    tracker: LLMCallTracker | None = None,
    max_candidates: int = 16,
    tone: ToneCardConfig | None = None,
) -> list[dict[str, Any]]:
    """Stage 2: Pre-Block-1 LLM 4-way classification of locally recalled chunk term candidates.

    Runs ONCE per chunk before Block 1 translates when glossary is not globally frozen.
    """
    ensure_glossary_schema(glossary_data)
    if bool(glossary_data.get("frozen")):
        return []
    candidates = recall_chunk_term_candidates(cues, glossary_data, max_candidates=max_candidates)
    if not candidates:
        return []

    cfg = llm_config or resolve_llm_config()
    existing_txt = _format_glossary_lines(glossary_data)
    cand_payload = [
        {
            "term": c["term"],
            "freq": c["freq"],
            "signals": c["signals"],
            "examples": c["examples"],
        }
        for c in candidates
    ]

    prompt = f"""你是专业中文科技/泛娱乐视频本地化术语总监。以下是本批次英文转录中高频/定义性出现的候选词（附原句语境），请在第 1 块翻译开始前做一次**四选一分类**，防止后文出现“一会儿保留英文、一会儿翻成中文”的术语漂移。

视频标题：{meta.get('title', '')}
当前批次：{chunk.get('title', '')}
视频领域：{glossary_data.get('domain', '软件工程/技术')}
已有全片术语表（绝不覆盖已有词条）：
{existing_txt}

{_GLOSSARY_CLASSIFY_RULES_PROMPT}

严格输出一个 JSON 对象，不要代码块或解释：
{{
  "decisions": [
    {{
      "source": "候选英文原词",
      "action": "keep_with_note | keep | translate | ignore",
      "strictness": "hard | soft",
      "target": "最终配音/字幕用词（keep_with_note/keep 填英文，translate 填2-3字最短核心中文）",
      "note": "仅 keep_with_note 填写 6-18 字中文画面译注，其余留空",
      "aliases": ["可选同义/变体英文"],
      "status": "confirmed | proposed"
    }}
  ]
}}

待分类候选词：
{json.dumps(cand_payload, ensure_ascii=False, indent=2)}"""

    try:
        raw = _call_llm_api(
            prompt,
                **({"system_prompt": tone_prompts.build_chunk_glossary_system_prompt(tone)} if tone else {}),
            llm_config=cfg,
            **stage_call_kwargs(cfg, "enrich_glossary", len(candidates)),
            tracker=tracker,
            tier="tier1",
            stage="glossary_pre_block_classify",
            cue_count=len(candidates),
        )
        parsed = _parse_json_lenient(raw)
    except (ConfigError, LLMRequestRejectedError):
        raise
    except Exception:
        return []

    decisions = parsed.get("decisions") if isinstance(parsed, dict) else (parsed if isinstance(parsed, list) else [])
    if not isinstance(decisions, list):
        return []

    chunk_id = str(chunk.get("chunk_id") or "")
    added_entries, changed = _apply_term_classification_decisions(
        glossary_data,
        decisions,
        chunk_id=chunk_id,
        stage="pre_block_classify",
    )

    if changed:
        glossary_data["revision"] = int(glossary_data.get("revision") or 1) + 1
        if glossary_path is not None:
            write_json(glossary_path, glossary_data)

    return added_entries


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


def extract_or_load_glossary(
    meta: dict[str, Any],
    sample_cues: list[dict[str, Any]],
    glossary_path: Path,
    *,
    force: bool = False,
    llm_config: LLMConfig | None = None,
    tracker: LLMCallTracker | None = None,
    tone: ToneCardConfig | None = None,
) -> dict[str, Any]:
    """Build or load a video-wide shared atomic glossary (schema v2) so all batches stay consistent."""
    if glossary_path.exists() and not force:
        loaded = read_json(glossary_path)
        return ensure_glossary_schema(loaded)

    cfg = llm_config or resolve_llm_config()
    chapters_txt = " | ".join(c["title"] for c in (meta.get("chapters") or [])[:25])
    excerpt = "\n".join(c["text_en"] for c in sample_cues[:25])[:2200]
    desc = (meta.get("description") or "")[:1200]

    prompt = f"""你是专业视频中文化本地化总监。请根据以下英文视频的标题、章节、简介和语音转录片段，提炼出全片通用的中文配音风格和**原子级术语表**，避免直译闹笑话（例如把 grilling session 误译成“烧烤”）。

严格输出一个 JSON 对象，格式如下，不要输出任何额外解释或代码块标记：
{{
  "domain": "所属领域（如软件工程/游戏实况/科普/访谈）",
  "style": "一句话描述适合中文配音的口吻风格",
  "glossary": {{
    "英文原子术语": "唯一且干净的中文口语译法或直接保留英文"
  }},
  "term_notes": {{
    "需保留英文且需要画面译注的领域核心词": "6-18字中文画面译注（仅作视觉浮层，不朗读）"
  }}
}}

术语表强约束：
1. **只收录原子术语（1~3 个英文词）**：例如软件/游戏/科普领域的专有名词、缩写或易误译行话。
2. **严禁收录完整章节标题、完整句子或超过 4 个词的长短语**。
3. **只收录下方提供的标题、章节、简介或转录中真实出现的词**，绝不自行编造；若某个行话仅在后续章节标题出现且当前语境不足以确定含义，宁可保留英文或暂不收录，切勿凭空瞎猜。
4. 每个 `glossary` value 只能给 1 个最终用于配音朗读的译法，严禁括号注释、严禁斜杠备选。
5. **项目/代码/领域核心实体词默认保留英文**作为 `glossary` 的 value，并在 `term_notes` 中配一条简短中文画面译注；行业高频短缩写（如 `PR`、`AI`、`API`、`CLI`、`DDD`、`ADR`、`AFK`、`FPS`、`GPU` 等）直接保留英文且无需填 `term_notes`。
6. 挑出 8~18 个最核心、最容易误译的术语即可。
7. {_GENERIC_CONCEPT_RULE}

Title: {meta.get('title', '')}
Author: {meta.get('uploader', '')}
Chapters: {chapters_txt}
Description: {desc}
Transcript excerpt:
{excerpt}"""

    raw = _call_llm_api(
        prompt,
                **({"system_prompt": tone_prompts.build_pass0_glossary_system_prompt(tone)} if tone else {}),
        llm_config=cfg,
        **stage_call_kwargs(cfg, "glossary", len(sample_cues)),
        tracker=tracker,
        tier="tier1",
        stage="glossary",
        cue_count=len(sample_cues),
    )
    parsed = _parse_json_lenient(raw)
    raw_g = parsed.get("glossary") if isinstance(parsed, dict) else {}
    raw_notes = parsed.get("term_notes") if isinstance(parsed, dict) else {}
    cleaned = filter_atomic_glossary(raw_g)
    notes_norm: dict[str, str] = {}
    if isinstance(raw_notes, dict):
        for nk, nv in raw_notes.items():
            ns = _clamp_term_note(str(nv or ""))
            if nk and ns:
                notes_norm[_norm_term_key(str(nk))] = ns

    term_entries: dict[str, dict[str, Any]] = {}
    for k, v in cleaned.items():
        kn = _norm_term_key(k)
        note = notes_norm.get(kn, "")
        if note and re.search(r"[一-鿿]", v):
            # Only attach visual notes to terms kept in English
            note = ""
        pol = _infer_term_policy(k, v, note)
        term_entries[k] = {
            "source": k,
            "target": v,
            "policy": pol,
            "strictness": _infer_term_strictness(k, pol),
            "note": note,
            "aliases": [],
            "status": "confirmed",
            "first_chunk": "initial",
        }

    result = ensure_glossary_schema(
        {
            "schema_version": GLOSSARY_SCHEMA_V,
            "revision": 1,
            "video_id": meta.get("video_id", ""),
            "model": cfg.model,
            "domain": str(parsed.get("domain", "通用内容")) if isinstance(parsed, dict) else "通用内容",
            "style": str(parsed.get("style", "自然口语化中文解说")) if isinstance(parsed, dict) else "自然口语化中文解说",
            "scope": "chunk_local",
            "frozen": False,
            "glossary": cleaned,
            "term_entries": term_entries,
            "term_conflicts": [],
        }
    )
    write_json(glossary_path, result)
    return result


def merge_living_glossary(
    glossary_path: Path | None,
    glossary_data: dict[str, Any],
    raw_new_terms: dict[str, Any] | None,
    *,
    max_new_per_chunk: int = 6,
    chunk_id: str = "",
) -> list[str]:
    """Append newly discovered atomic terms to glossary_data; record explicit conflicts instead of silently dropping."""
    if not raw_new_terms or not isinstance(raw_new_terms, dict) or max_new_per_chunk <= 0:
        return []
    if bool(glossary_data.get("frozen")):
        return []

    filtered = filter_atomic_glossary(raw_new_terms)
    if not filtered:
        return []

    ensure_glossary_schema(glossary_data)
    glossary = glossary_data["glossary"]
    term_entries = glossary_data["term_entries"]

    existing_lower = {_norm_term_key(k): k for k in glossary}
    added: list[str] = []
    conflict_added = False
    for k, v in filtered.items():
        k_low = _norm_term_key(k)
        if k_low in existing_lower:
            canon_k = existing_lower[k_low]
            canon_v = str(glossary[canon_k])
            if _norm_term_key(v) != _norm_term_key(canon_v):
                _record_term_conflict(
                    glossary_data,
                    source=canon_k,
                    canonical_target=canon_v,
                    conflicting_target=v,
                    chunk_id=chunk_id,
                    stage="living_glossary",
                )
                conflict_added = True
            continue
        if len(added) >= max_new_per_chunk:
            continue
        glossary[k] = v
        pol = _infer_term_policy(k, v)
        term_entries[k] = {
            "source": k,
            "target": v,
            "policy": pol,
            "strictness": _infer_term_strictness(k, pol),
            "note": "",
            "aliases": [],
            "status": "confirmed",
            "first_chunk": chunk_id,
        }
        existing_lower[k_low] = k
        added.append(k)

    if added or conflict_added:
        glossary_data["revision"] = int(glossary_data.get("revision") or 1) + 1
        if glossary_path is not None:
            write_json(glossary_path, glossary_data)
    return added


def load_story_context(
    story_state_path: Path,
    chunk_index: int,
) -> tuple[str, str, list[dict[str, Any]]]:
    """Load two-layer long-video memory: (video_premise, recent_summary, prev_tail_cues)."""
    if chunk_index <= 0 or not story_state_path.exists():
        return "", "", []
    try:
        data = read_json(story_state_path)
    except Exception:
        return "", "", []
    if not isinstance(data, dict):
        return "", "", []

    premise = str(data.get("premise") or "").strip()
    snapshots = data.get("chunk_snapshots")
    prev_key = str(chunk_index - 1)

    if isinstance(snapshots, dict):
        snap = snapshots.get(prev_key)
        if isinstance(snap, dict):
            summary = str(snap.get("summary") or "").strip()
            tail = list(snap.get("tail_cues") or [])[-3:]
            return premise, summary, tail

    last_idx = int(data.get("last_chunk_index", -1))
    if last_idx < chunk_index:
        summary = str(data.get("recent_summary") or data.get("summary") or "").strip()
        tail = list(data.get("tail_cues") or [])[-3:]
        return premise, summary, tail

    if isinstance(snapshots, dict):
        earlier_indices: list[int] = []
        for k in snapshots:
            try:
                ki = int(k)
                if ki < chunk_index:
                    earlier_indices.append(ki)
            except (ValueError, TypeError):
                pass
        if earlier_indices:
            snap = snapshots.get(str(max(earlier_indices)))
            if isinstance(snap, dict):
                summary = str(snap.get("summary") or "").strip()
                tail = list(snap.get("tail_cues") or [])[-3:]
                return premise, summary, tail

    return premise, "", []


def _update_story_state(
    story_state_out: Path,
    *,
    meta: dict[str, Any],
    chunk: dict[str, Any],
    chunk_summary: str,
    out_cues: list[dict[str, Any]],
    video_premise: str = "",
) -> None:
    """Persist two-layer story_state.json keeping fixed `premise` immutable and preserving `chunk_snapshots`."""
    existing: dict[str, Any] = {}
    if story_state_out.exists():
        try:
            loaded = read_json(story_state_out)
            if isinstance(loaded, dict):
                existing = loaded
        except Exception:
            existing = {}

    cur_idx = int(chunk.get("chunk_index", 0))
    cur_id = str(chunk.get("chunk_id") or f"chunk_{cur_idx:03d}")
    clean_summary = str(chunk_summary or "").strip()[:400]

    # Immutable video-wide premise: keep existing once set; otherwise seed from passed premise or chunk 0
    premise = str(existing.get("premise") or "").strip()
    if not premise:
        if (video_premise or "").strip():
            premise = video_premise.strip()[:360]
        else:
            title_part = str(meta.get("title") or "").strip()
            if title_part and clean_summary:
                premise = f"《{title_part}》：{clean_summary}"[:360]
            else:
                premise = (clean_summary or title_part)[:360]

    tail_cues = [
        {
            "en_clean": str(c.get("en_clean") or c.get("text_en", "")),
            "zh_initial": str(c.get("zh_initial") or c.get("zh_draft", "")),
        }
        for c in out_cues[-3:]
    ]

    snapshots_raw = existing.get("chunk_snapshots")
    snapshots: dict[str, Any] = dict(snapshots_raw) if isinstance(snapshots_raw, dict) else {}
    snapshots[str(cur_idx)] = {
        "chunk_id": cur_id,
        "summary": clean_summary,
        "tail_cues": tail_cues,
    }
    latest_key = max(snapshots, key=int)
    latest_idx = int(latest_key)
    latest = snapshots[latest_key]
    latest_summary = str(latest.get("summary") or "").strip()[:400]

    write_json(
        story_state_out,
        {
            "premise": premise,
            "recent_summary": latest_summary,
            "summary": latest_summary,
            "last_chunk_index": latest_idx,
            "last_chunk_id": str(latest.get("chunk_id") or f"chunk_{latest_idx:03d}"),
            "tail_cues": list(latest.get("tail_cues") or [])[-3:],
            "chunk_snapshots": snapshots,
        },
    )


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
            hint = f" [保留英文，绝不翻成中文且绝不加括号解释；画面译注将另行展示：{note}]" if note else " [保留英文，绝不翻成中文且绝不加括号解释]"
            lines.append(f"- {src} -> {tgt}{hint}")
        elif policy == "keep":
            lines.append(f"- {src} -> {tgt} [保留英文]")
        else:
            lines.append(f"- {src} -> {tgt}")
    return "\n".join(lines)


def _clean_spoken_zh(text: str) -> str:
    s = _strip_thought_tags(text).strip()
    s = re.sub(r"^(?:译文|配音稿|中文|最终译文|润色后|修改后|改写后|扩写后)[:：]\s*", "", s)
    s = s.strip().strip('"').strip("'")
    s = re.sub(r"[（(]\s*(?:注|译注|意指|即)[^）)]*[）)]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


_MATCH_EN_STOPWORDS = frozenset(
    {
        "i", "m", "s", "t", "re", "ve", "ll", "d", "the", "a", "an", "to", "of", "and", "in", "is",
        "it", "that", "this", "gonna", "wanna", "yeah", "yes", "no", "oh", "uh", "um", "you", "we",
        "they", "he", "she", "so", "just", "like", "be", "are", "was", "were", "have", "has", "had",
        "do", "does", "did", "for", "on", "with", "at", "as", "but", "or", "if", "now", "well",
        "ok", "okay",
    }
)
_MATCH_SPOKEN_NUM_WORDS = frozenset(
    {
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
        "nineteen", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
        "hundred", "thousand", "million", "o", "oh",
    }
)


def _norm_en_tokens_for_match(text: str) -> list[str]:
    """Normalize alphanumeric English tokens, collapsing digits & spoken numbers to '#num'."""
    out: list[str] = []
    for tok in re.findall(r"[a-z]+|[0-9]+", str(text or "").lower()):
        if tok.isdigit() or tok in _MATCH_SPOKEN_NUM_WORDS:
            if not out or out[-1] != "#num":
                out.append("#num")
        else:
            out.append(tok[:-1] if len(tok) > 4 and tok.endswith("s") else tok)
    return out


def _en_lexical_match_ok(candidate: str, original: str) -> bool:
    """Verify an LLM-cleaned English cue still aligns lexically with the original ASR cue."""
    orig_toks = _norm_en_tokens_for_match(original)
    cand_toks = _norm_en_tokens_for_match(candidate)
    if not orig_toks:
        return True
    if not cand_toks:
        return False
    if len(cand_toks) > max(len(orig_toks) + 6, int(len(orig_toks) * 1.65)):
        return False
    if len(orig_toks) >= 5 and len(cand_toks) < max(2, int(len(orig_toks) * 0.45)):
        return False

    orig_c = {t for t in orig_toks if t not in _MATCH_EN_STOPWORDS and t != "#num"}
    cand_c = {t for t in cand_toks if t not in _MATCH_EN_STOPWORDS and t != "#num"}
    if not orig_c or not cand_c:
        oa, ca = set(orig_toks), set(cand_toks)
        return (len(oa & ca) / max(1, len(oa | ca))) >= 0.30
    jaccard_c = len(orig_c & cand_c) / max(1, len(orig_c | cand_c))
    if jaccard_c >= 0.35:
        return True
    oa, ca = set(orig_toks), set(cand_toks)
    return (len(oa & ca) / max(1, len(oa | ca))) >= 0.50


def _clean_en_text(candidate: str | None, fallback: str) -> str:
    if not candidate:
        return fallback
    s = re.sub(r"\s+", " ", str(candidate).strip().strip('"').strip("'"))
    if not s or re.search(r"[\u4e00-\u9fff]", s):
        return fallback
    if len(fallback) >= 12 and (len(s) < len(fallback) * 0.45 or len(s) > len(fallback) * 2.1):
        return fallback
    if fallback and not _en_lexical_match_ok(s, fallback):
        return fallback
    return s


def estimate_cue_syllable_budget(cue: dict[str, Any], *, voice_sps: float = 4.55) -> tuple[int, int]:
    """Compute target Chinese spoken syllable range [min_syl, max_syl] calibrated for prosody & code tokens."""
    base_ms = max(300, int(cue.get("base_window_ms") or 2000))
    allowed_ms = max(base_ms, int(cue.get("allowed_window_ms") or base_ms))
    prosody_pad_ms = 110 if allowed_ms >= 1300 else (60 if allowed_ms >= 900 else 0)
    text_en = str(cue.get("text_en") or cue.get("en_clean") or "")
    code_tokens = re.findall(
        r"\b(?:[A-Z]{2,5}|[A-Za-z0-9]+(?:[._/-][A-Za-z0-9]+)+|[a-z]+[A-Z][A-Za-z0-9]*)\b",
        text_en,
    )
    code_pad_ms = min(240, len(code_tokens) * 65)
    eff_base_s = max(0.26, (base_ms - prosody_pad_ms) / 1000.0)
    eff_allowed_s = max(0.28, (allowed_ms - prosody_pad_ms - code_pad_ms) / 1000.0)
    min_floor = 2 if allowed_ms < 1100 else (3 if allowed_ms < 1500 else 4)
    raw_max = (
        int(math.floor(eff_allowed_s * voice_sps))
        if allowed_ms < 900
        else int(round(eff_allowed_s * voice_sps))
    )
    max_syl = max(min_floor, raw_max)
    raw_min = max(min_floor, int(round(eff_base_s * voice_sps * 0.86)))
    if max_syl <= raw_min:
        min_syl = max(
            min_floor,
            max_syl - 1 if (max_syl > min_floor and code_pad_ms == 0) else max_syl,
        )
    else:
        min_syl = raw_min
    return min_syl, max_syl


def _cue_group_id(cue: dict[str, Any]) -> int:
    gid = cue.get("sentence_id")
    if gid is not None:
        try:
            return int(gid)
        except (ValueError, TypeError):
            pass
    return int(cue["id"])


def _group_contiguous_cues(cues: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Partition cues into contiguous sentence_id groups without reordering."""
    groups: list[list[dict[str, Any]]] = []
    for c in cues:
        gid = _cue_group_id(c)
        if groups and _cue_group_id(groups[-1][0]) == gid:
            groups[-1].append(c)
        else:
            groups.append([c])
    return groups


def _partition_cues_group_safe(cues: list[dict[str, Any]], max_block_size: int) -> list[list[dict[str, Any]]]:
    """Pack cues into blocks <= max_block_size without ever cutting inside a sentence_id group."""
    cap = max(1, int(max_block_size))
    groups = _group_contiguous_cues(cues)
    blocks: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    for g in groups:
        if cur and len(cur) + len(g) > cap:
            blocks.append(cur)
            cur = list(g)
        else:
            cur.extend(g)
    if cur:
        blocks.append(cur)
    return blocks


def _split_block_group_safe(block: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split a block near its midpoint on a sentence_id group boundary whenever >=2 groups exist."""
    groups = _group_contiguous_cues(block)
    if len(groups) < 2:
        mid = len(block) // 2
        return block[:mid], block[mid:]
    target = len(block) / 2.0
    best_split = 1
    best_dist = float("inf")
    acc = 0
    for idx in range(len(groups) - 1):
        acc += len(groups[idx])
        dist = abs(acc - target)
        if dist < best_dist:
            best_dist = dist
            best_split = idx + 1
    left = [c for g in groups[:best_split] for c in g]
    right = [c for g in groups[best_split:] for c in g]
    return left, right


def _repair_tier1_group_terminology(
    group: list[dict[str, Any]],
    *,
    block_out: dict[int, tuple[str, str]],
    budgets: dict[int, tuple[int, int]],
    glossary_data: dict[str, Any],
    term_issues: list[str],
    style: str,
    use_duration_budget: bool,
    llm_config: LLMConfig,
    tracker: LLMCallTracker | None,
    prev_neighbor: tuple[str, str] | None = None,
    next_neighbor: tuple[str, str] | None = None,
) -> dict[str, Any]:
    """Run one lightweight targeted single-group pre-TTS repair for terminology, coherence, or gross length blowups."""
    gid = _cue_group_id(group[0])
    cue_ids = [int(c["id"]) for c in group]
    g_en = [block_out[cid][0] for cid in cue_ids]
    g_zh = [block_out[cid][1] for cid in cue_ids]
    scoped_txt = format_glossary_for_text(" ".join(g_en), glossary_data)

    payload_cues: list[dict[str, Any]] = []
    for cid, en_c, cur_zh in zip(cue_ids, g_en, g_zh):
        item: dict[str, Any] = {"id": cid, "en": en_c, "zh_bad": cur_zh}
        if use_duration_budget and cid in budgets:
            lo_s, hi_s = budgets[cid]
            item["syl"] = f"{lo_s}-{hi_s}"
        payload_cues.append(item)

    needs_prev_ctx = any(
        any(tok in iss for tok in ("adjacent", "duplicate", "modifier", "boundary", "dangling"))
        for iss in term_issues
    )
    prev_ctx_line = ""
    if needs_prev_ctx and prev_neighbor is not None and prev_neighbor[1].strip():
        prev_ctx_line = (
            f"\n紧邻前句（仅作语境衔接，严禁与前句重复相同中文表达或残句断层）：\n"
            f"  EN: {prev_neighbor[0]} -> ZH: {prev_neighbor[1]}\n"
        )

    issue_desc = "；".join(term_issues)
    prompt = f"""你是中文视频配音术语与连贯性质检修复专家。下面这组同句 `sentence_id={gid}` 的初译违反了硬性术语、连贯去重或音节上限规则，请做**最小改动定向修复**，使其 100% 合规且保持口语自然流畅、音节贴合 `syl` 预算。

必须修复的问题：
{issue_desc}
{prev_ctx_line}
本句组命中术语表（严格遵守）：
{scoped_txt}

口吻：{style}
规则：
{_ADJACENT_CUE_RULE}
{_GENERIC_CONCEPT_RULE}
1. 凡 `[保留英文...]` 的词必须原样保留英文，严禁翻成中文，也严禁在括号里加中文解释（画面译注另行展示）；
2. 凡指定中文译法的术语必须严格使用该译法；
3. 保留原有数字、英文缩写与核心语义，不引入同组边界重复词、相邻中文复读或非末条省略号 `……`；
4. 严格输出 JSON 数组 `[{{"id":1,"zh":"修复后中文"}}]`，覆盖本组全部 `id`，不要代码块或解释。

待修复句组：
{json.dumps(payload_cues, ensure_ascii=False, indent=2)}"""

    record: dict[str, Any] = {
        "sentence_id": gid,
        "cue_ids": cue_ids,
        "issues": list(term_issues),
        "before": list(g_zh),
        "after": list(g_zh),
        "accepted": False,
    }
    try:
        raw = _call_llm_api(
            prompt,
            llm_config=llm_config,
            **stage_call_kwargs(llm_config, "tier1_term_repair", len(group)),
            retry_on_timeout=True,
            tracker=tracker,
            tier="tier1",
            stage="tier1_term_repair",
            cue_count=len(group),
        )
        obj = _parse_json_lenient(raw)
        arr = obj.get("cues") if isinstance(obj, dict) else obj
    except (ConfigError, LLMRequestRejectedError):
        raise
    except Exception:
        return record

    if not isinstance(arr, list):
        return record

    repaired_map: dict[int, str] = {}
    for it in arr:
        if isinstance(it, dict) and "id" in it:
            val = it.get("zh") if it.get("zh") is not None else (it.get("zh_new") or it.get("zh_initial"))
            if val is not None:
                try:
                    cid = int(it["id"])
                    cleaned = _clean_spoken_zh(str(val))
                    if cleaned:
                        repaired_map[cid] = cleaned
                except (ValueError, TypeError):
                    pass

    repaired_zhs = [repaired_map.get(cid, cur_zh) for cid, cur_zh in zip(cue_ids, g_zh)]
    if repaired_zhs == g_zh:
        return record

    ok_term, _ = check_group_terminology(g_en, repaired_zhs, glossary_data)
    if not ok_term:
        return record

    min_syls = [
        max(2, min(count_spoken_syllables(cur_z), 3 if budgets[cid][0] >= 3 else 2))
        for cid, cur_z in zip(cue_ids, g_zh)
    ]
    ok_coh, coh_issues = check_group_coherence(
        g_en,
        repaired_zhs,
        min_syl_per_cue=min_syls,
        ref_zh_list=g_zh,
        glossary_data=glossary_data,
    )
    blocking_coh = [
        iss
        for iss in coh_issues
        if iss.startswith(
            (
                "empty_sibling:",
                "group_dropped_number:",
                "group_dropped_acronym:",
                "term_",
                "continuation_ellipsis:",
                "boundary_duplicate:",
            )
        )
    ]
    if not ok_coh and blocking_coh:
        return record

    adj_en = list(g_en)
    adj_zh = list(repaired_zhs)
    adj_prot = [False] * len(g_en)
    if prev_neighbor is not None:
        adj_en.insert(0, prev_neighbor[0])
        adj_zh.insert(0, prev_neighbor[1])
        adj_prot.insert(0, True)
    if next_neighbor is not None:
        adj_en.append(next_neighbor[0])
        adj_zh.append(next_neighbor[1])
        adj_prot.append(True)
    ok_adj, _ = check_adjacent_cue_coherence(
        adj_en,
        adj_zh,
        protected_cues=adj_prot if (prev_neighbor is not None or next_neighbor is not None) else None,
    )
    if not ok_adj:
        return record

    if all(iss.startswith("gross_syllable_overrun:") for iss in term_issues):
        if sum(count_spoken_syllables(z) for z in repaired_zhs) >= sum(count_spoken_syllables(z) for z in g_zh):
            return record

    for cid, new_zh in zip(cue_ids, repaired_zhs):
        block_out[cid] = (block_out[cid][0], new_zh)
    record["after"] = repaired_zhs
    record["accepted"] = True
    return record


def translate_cues_in_blocks(
    cues: list[dict[str, Any]],
    *,
    meta: dict[str, Any],
    chunk: dict[str, Any],
    glossary_data: dict[str, Any],
    out_path: Path,
    glossary_path: Path | None = None,
    prev_context_cues: list[dict[str, Any]] | None = None,
    video_premise: str = "",
    story_summary: str = "",
    story_state_out: Path | None = None,
    block_size: int | None = None,
    use_duration_budget: bool = True,
    voice_sps: float = 4.55,
    llm_config: LLMConfig | None = None,
    tracker: LLMCallTracker | None = None,
    tone: ToneCardConfig | None = None,
) -> list[dict[str, Any]]:
    """Tier-1 sentence-group-aware duration-budgeted contextual translation + ASR cleanup + scoped glossary + Tier-1 repair."""
    cfg = llm_config or resolve_llm_config()
    ensure_glossary_schema(glossary_data)
    is_frozen = bool(glossary_data.get("frozen"))
    glossary = glossary_data.get("glossary") or {}
    term_entries_digest = {
        k: (
            ent.get("target"),
            ent.get("policy"),
            ent.get("strictness"),
            tuple(ent.get("aliases") or ()),
            ent.get("status"),
        )
        for k, ent in (glossary_data.get("term_entries") or {}).items()
        if isinstance(ent, dict)
    }
    style = glossary_data.get("style") or "自然口语化中文讲解"
    eff_block_size = block_size if block_size is not None else resolve_stage_params(cfg, "translate_block").max_batch_size

    prev_tail = (prev_context_cues or [])[-3:]
    budgets = {
        int(c["id"]): estimate_cue_syllable_budget(c, voice_sps=voice_sps) for c in cues
    }
    cache_key = sha256_obj(
        {
            "schema_v": 7,
            "base_url": sanitize_llm_config_for_report(cfg)["base_url"],
            **_llm_cache_settings(cfg),
            "model": cfg.model,
            **({"tone": asdict(tone)} if tone is not None else {}),
            "cues": [(c["id"], _cue_group_id(c), c["text_en"], budgets[int(c["id"])])
                     + ((c["speaker_id"],) if c.get("speaker_id") is not None else ()) for c in cues],
            "protected": [
                (c["id"], c.get("human_locked"), c.get("locked"), c.get("manual_override"), c.get("zh_initial"))
                for c in cues
            ],
            "glossary": glossary,
            "term_entries": term_entries_digest,
            "term_expression_aliases": glossary_data.get("term_entries"),
            "term_conflicts": glossary_data.get("term_conflicts"),
            "glossary_revision": int(glossary_data.get("revision") or 1),
            "glossary_scope": str(glossary_data.get("scope") or "chunk_local"),
            "glossary_frozen": is_frozen,
            "style": style,
            "video_premise": (video_premise or "")[:300],
            "story_summary": story_summary[:400],
            "use_duration_budget": use_duration_budget,
            "prev": [
                (
                    c.get("en_clean") or c.get("text_en", ""),
                    c.get("zh_initial") or c.get("zh_draft", ""),
                )
                for c in prev_tail
            ],
        }
    )
    if out_path.exists():
        cached = read_json(out_path)
        if cached.get("cache_key") == cache_key and len(cached.get("cues") or []) == len(cues):
            cached_cues = cached["cues"]
            validate_translation_cues(cached_cues, glossary_data, previous_cue=prev_tail[-1] if prev_tail else None)
            if story_state_out is not None:
                _update_story_state(
                    story_state_out,
                    meta=meta,
                    chunk=chunk,
                    chunk_summary=str(cached.get("chunk_summary") or story_summary),
                    out_cues=cached_cues,
                    video_premise=video_premise,
                )
            return cached_cues

    translated_map: dict[int, tuple[str, str]] = {}
    repaired_cue_ids: set[int] = set()
    tier1_term_repairs: list[dict[str, Any]] = []
    latest_summary = story_summary
    remaining_new_terms = 0 if is_frozen else 6
    added_new_terms: list[str] = []
    rolling_ctx: list[dict[str, str]] = [
        {
            "en": str(c.get("en_clean") or c.get("text_en", "")),
            "zh": str(c.get("zh_initial") or c.get("zh_draft", "")),
        }
        for c in prev_tail
    ]

    def _process_block(block: list[dict[str, Any]], *, want_summary: bool) -> None:
        nonlocal latest_summary, remaining_new_terms
        block_en = " ".join(str(c.get("text_en") or "") for c in block)
        glossary_txt = format_glossary_for_text(block_en, glossary_data)

        ctx_lines: list[str] = []
        eff_premise = (video_premise or "").strip()
        if eff_premise:
            ctx_lines.append(f"全片固定背景设定：{eff_premise}")
        if latest_summary and latest_summary.strip() != eff_premise:
            ctx_lines.append(f"前一批次剧情/内容梗概：{latest_summary}")
        if rolling_ctx:
            ctx_lines.append("紧邻前文（仅供衔接，不要重复翻译）：")
            for x in rolling_ctx[-3:]:
                ctx_lines.append(f"  EN: {x['en']} -> ZH: {x['zh']}")
        ctx_block = ("\n".join(ctx_lines) + "\n\n") if ctx_lines else ""

        compact_items: list[dict[str, Any]] = []
        for c in block:
            cid = int(c["id"])
            entry: dict[str, Any] = {"id": cid, "gid": _cue_group_id(c), "en": c["text_en"]}
            if use_duration_budget:
                lo_s, hi_s = budgets[cid]
                entry["syl"] = f"{lo_s}-{hi_s}"
            low_w = c.get("low_conf_words") or []
            if low_w:
                entry["low_conf"] = low_w[:6]
            compact_items.append(entry)

        items_json = json.dumps(compact_items, ensure_ascii=False, separators=(",", ":"))
        budget_rule = (
            "4. **精准贴合口语音节预算 (`syl`)**：每条的 `syl`（如 `14-18`）是按原主播真实发声时长算出的推荐中文音节数（1汉字≈1音节），请在不丢核心事实、不注水的前提下尽量落在该区间内，避免太长超窗或太短导致画面嘴动无声。\n"
            if use_duration_budget
            else ""
        )
        if is_frozen:
            summary_schema = (
                '严格输出一个 JSON 对象：`{"summary":"用1-2句中文概括本段讲了什么供下一批衔接","cues":[{"id":1,"en":"清洗后英文","zh":"最终地道中文配音稿"}]}`'
                if want_summary
                else '严格输出一个 JSON 对象：`{"cues":[{"id":1,"en":"清洗后英文","zh":"最终地道中文配音稿"}]}`'
            )
        else:
            summary_schema = (
                '严格输出一个 JSON 对象：`{"summary":"用1-2句中文概括本段讲了什么供下一批衔接","new_terms":{"可选的新发现原子术语":"唯一中文译法或保留原词"},"cues":[{"id":1,"en":"清洗后英文","zh":"最终地道中文配音稿"}]}`（仅收录本批首次出现且不在现有术语表中的核心原子术语，最多6个，无则 `{}`，绝不覆盖已有术语）'
                if want_summary
                else '严格输出一个 JSON 对象：`{"new_terms":{"可选的新发现原子术语":"唯一中文译法或保留原词"},"cues":[{"id":1,"en":"清洗后英文","zh":"最终地道中文配音稿"}]}`（无新术语则 `new_terms` 为 `{}`）'
            )

        prompt = f"""你是顶级中文科技/泛娱乐视频配音本地化总监，一步完成【整句组联合清洗 + 术语锁定 + 去翻译腔地道口语意译 + 时长贴合】。

视频标题：{meta.get('title', '')}
当前批次：{chunk.get('title', '')}
配音口吻：{style}
本段命中共享原子术语表（必须严格遵守）：
{glossary_txt}

{ctx_block}严格规则：
{_ADJACENT_CUE_RULE}
{_GENERIC_CONCEPT_RULE}
1. **`gid` 整句组联合翻译（最高优先级）**：
   - 共享同一个 `gid` 的相邻条目属于**同一句完整英文**，必须作为一个整体来理解、翻译并自然分配到各条 `id` 中，保证连读起来是一句完整通顺的中文；
   - 自然消融英文口语自我修正与填充词（如 `can be... can give` 直接保留最终意图、`uh/um` 去掉），不要机械直译两次半截谓语；
   - **严禁**在非末条末尾使用无依据的 `……` 或 `...` 充当跨条连接符（用自然逗号或干净断句即可）；
   - **严禁**相邻同组条目在接缝处重复动词/情态词/连接词（例如绝不允许前条结尾“……其实能……”而下条开头又“能让 AI……”，或前条“大概是”下条又“是……”）。
2. **`en`（清洗后英文）**：修复明显语音听写错词（尤其重点核对 `low_conf` 标出的低置信度词，如 `grill with doc skill`→`grill with docs skill`、`walk through`→`walkthrough`）并整理标点，无误则保留原文。
3. **`zh`（最终播报级中文配音稿）**：
   - 彻底消除翻译腔和生硬被动句（禁止“要更是一门”“拥有了……之一”），按中文母语 UP 主自然聊天的语序重写；
   - 英文习语地道本土化（如 `Let's dive in`→“咱们直接开始”，`got 40 FPS back`→“涨回40帧”而非“变成40帧”）；
   - **严格遵守术语表**：凡术语表中标注 `[保留英文]` 或 `[保留英文，绝不翻成中文...]` 的领域词，中文配音和字幕里必须原样保留英文词，**绝对禁止**擅自改译成中文（如绝不把锁定保留英文的 `diagram` 译成“图表/示意图”），也**绝对禁止**在配音稿里加任何括号译注（画面译注由独立 ASS 浮层自动展示）；凡指定中文译法的术语必须全片统一使用该译法；
   - 严保整句组内所有核心因果、数字、专名和术语表中的短缩写（如 `PR`/`AI`/`DDD`/`ADR`/`skills`），严禁加任何括号注释。
{budget_rule}5. {summary_schema}，条数与 id 必须和输入 100% 一致，不要输出代码块标记或解释。

输入：
{items_json}"""

        if tone is not None:
            prompt = json.dumps({"title": meta.get("title", ""), "chunk": chunk.get("title", ""),
                "glossary": glossary_data, "context": ctx_lines, "want_summary": want_summary,
                "cues": [{**item, "min_syllables": budgets[item["id"]][0], "max_syllables": budgets[item["id"]][1]} for item in compact_items]}, ensure_ascii=False)
        raw = ""
        try:
            raw = _call_llm_api(
                prompt,
                **({"system_prompt": tone_prompts.build_translate_block_system_prompt(tone)} if tone else {}),
                llm_config=cfg,
                **stage_call_kwargs(cfg, "translate_block", len(block)),
                retry_on_timeout=(len(block) == 1),
                tracker=tracker,
                tier="tier1",
                stage="translate_budgeted",
                cue_count=len(block),
            )
        except (ConfigError, LLMRequestRejectedError):
            raise
        except Exception:
            if len(block) > 1:
                left, right = _split_block_group_safe(block)
                _process_block(left, want_summary=False)
                _process_block(right, want_summary=want_summary)
                return
            raw = ""

        parsed_list: list[dict[str, Any]] = []
        if raw:
            try:
                obj = _parse_json_lenient(raw)
                if isinstance(obj, dict):
                    if isinstance(obj.get("summary"), str) and obj["summary"].strip():
                        latest_summary = obj["summary"].strip()[:300]
                    raw_new_terms = obj.get("new_terms")
                    if not is_frozen and isinstance(raw_new_terms, dict) and raw_new_terms and remaining_new_terms > 0:
                        added = merge_living_glossary(
                            glossary_path,
                            glossary_data,
                            raw_new_terms,
                            max_new_per_chunk=remaining_new_terms,
                            chunk_id=str(chunk.get("chunk_id") or ""),
                        )
                        if added:
                            added_new_terms.extend(added)
                            remaining_new_terms = max(0, remaining_new_terms - len(added))
                    if isinstance(obj.get("cues"), list):
                        parsed_list = obj["cues"]
                elif isinstance(obj, list):
                    parsed_list = obj
            except Exception:
                parsed_list = []

        block_out: dict[int, tuple[str, str]] = {}
        orig_by_id = {int(c["id"]): str(c["text_en"]) for c in block}
        rejected_shift_cnt = 0
        seen_long_zh: dict[str, int] = {}
        for item in parsed_list:
            if not isinstance(item, dict) or "id" not in item:
                continue
            raw_zh = (
                item.get("zh")
                if item.get("zh") is not None
                else (item.get("zh_draft") if item.get("zh_draft") is not None else item.get("zh_initial"))
            )
            if raw_zh is None:
                continue
            try:
                cid = int(item["id"])
                if cid not in orig_by_id:
                    rejected_shift_cnt += 1
                    continue
                orig_en = orig_by_id[cid]
                raw_en = item.get("en") if item.get("en") is not None else item.get("en_clean")
                if raw_en is not None and str(raw_en).strip():
                    cand_en_str = re.sub(r"\s+", " ", str(raw_en).strip().strip('"').strip("'"))
                    if not _en_lexical_match_ok(cand_en_str, orig_en):
                        rejected_shift_cnt += 1
                        continue
                zh = _clean_spoken_zh(str(raw_zh))
                if not zh:
                    continue
                zh_key = re.sub(r"[\s，。！？、,.!?；;：:“”\"']+", "", zh)
                if len(zh_key) >= 8 and zh_key in seen_long_zh:
                    prev_cid = seen_long_zh[zh_key]
                    if prev_cid != cid and not _en_lexical_match_ok(orig_en, orig_by_id.get(prev_cid, "")):
                        rejected_shift_cnt += 1
                        continue
                en_c = _clean_en_text(raw_en, orig_en)
                if zh_key:
                    seen_long_zh[zh_key] = cid
                block_out[cid] = (en_c, zh)
            except (ValueError, TypeError):
                pass

        min_accept = len(block) if len(block) <= 4 else max(1, int(math.ceil(len(block) * 0.9)))
        if (rejected_shift_cnt > 0 or len(block_out) < min_accept) and len(block) > 1:
            left, right = _split_block_group_safe(block)
            _process_block(left, want_summary=False)
            _process_block(right, want_summary=want_summary)
            return

        for c in block:
            cid = int(c["id"])
            if cid not in block_out:
                lo_s, hi_s = budgets[cid]
                single_glossary_txt = format_glossary_for_text(str(c.get("text_en") or ""), glossary_data)
                single_prompt = f"""将下面英文口语译成自然地道、无翻译腔的中文配音稿（目标约 {lo_s}-{hi_s} 音节，遵守术语表，不加括号注释，直接输出中文）：
术语表：
{single_glossary_txt}

英文：{c['text_en']}"""
                single_prompt += f"\n{_ADJACENT_CUE_RULE}\n{_GENERIC_CONCEPT_RULE}\n相邻英文语境：" + " | ".join(str(x["text_en"]) for x in block)
                zh = _clean_spoken_zh(
                    _call_llm_api(
                        single_prompt,
                **({"system_prompt": tone_prompts.build_translate_block_system_prompt(tone)} if tone else {}),
                        llm_config=cfg,
                        **stage_call_kwargs(cfg, "translate_fallback_single"),
                        tracker=tracker,
                        tier="tier1",
                        stage="translate_fallback_single",
                        cue_count=1,
                    )
                )
                block_out[cid] = (c["text_en"], zh)

        # Tier-1 post-block deterministic terminology + pre-TTS coherence/duplicate/gross-overrun gate
        prev_gate_neighbor: tuple[str, str] | None = (
            (rolling_ctx[-1]["en"], rolling_ctx[-1]["zh"]) if rolling_ctx else None
        )
        groups_in_block = _group_contiguous_cues(block)
        for g_idx_in_block, group in enumerate(groups_in_block):
            last_gid_cid = int(group[-1]["id"])
            if any(c.get("locked") or c.get("manual_override") for c in group):
                prev_gate_neighbor = (block_out[last_gid_cid][0], block_out[last_gid_cid][1])
                continue
            g_ids = [int(c["id"]) for c in group]
            g_en = [block_out[cid][0] for cid in g_ids]
            g_zh = [block_out[cid][1] for cid in g_ids]
            _, term_issues = check_group_terminology(g_en, g_zh, glossary_data)
            _, coh_issues = check_group_coherence(g_en, g_zh, glossary_data=glossary_data)
            pre_tts_coh = [
                iss
                for iss in coh_issues
                if iss.startswith(
                    (
                        "continuation_ellipsis:",
                        "boundary_duplicate:",
                        "group_dropped_number:",
                        "group_dropped_acronym:",
                        "empty_sibling:",
                    )
                )
            ]
            adj_en = [prev_gate_neighbor[0], *g_en] if prev_gate_neighbor is not None else list(g_en)
            adj_zh = [prev_gate_neighbor[1], *g_zh] if prev_gate_neighbor is not None else list(g_zh)
            adj_prot = [True, *([False] * len(g_en))] if prev_gate_neighbor is not None else None
            _, adj_issues = check_adjacent_cue_coherence(adj_en, adj_zh, protected_cues=adj_prot)

            overrun_issues: list[str] = []
            if use_duration_budget:
                for cid, zh_txt in zip(g_ids, g_zh):
                    _, hi_s = budgets[cid]
                    cur_s = count_spoken_syllables(zh_txt)
                    if cur_s > max(hi_s + 7, int(math.ceil(hi_s * 1.55))):
                        overrun_issues.append(f"gross_syllable_overrun:{cid}({cur_s}>{hi_s})")

            gate_issues = list(dict.fromkeys([*term_issues, *pre_tts_coh, *adj_issues, *overrun_issues]))
            if gate_issues:
                next_gate_neighbor: tuple[str, str] | None = None
                if g_idx_in_block + 1 < len(groups_in_block):
                    nxt_cid = int(groups_in_block[g_idx_in_block + 1][0]["id"])
                    next_gate_neighbor = (block_out[nxt_cid][0], block_out[nxt_cid][1])
                repair_extra_kwargs: dict[str, Any] = {}
                if next_gate_neighbor is not None:
                    repair_extra_kwargs["next_neighbor"] = next_gate_neighbor
                rep_rec = _repair_tier1_group_terminology(
                    group,
                    block_out=block_out,
                    budgets=budgets,
                    glossary_data=glossary_data,
                    term_issues=gate_issues,
                    style=style,
                    use_duration_budget=use_duration_budget,
                    llm_config=cfg,
                    tracker=tracker,
                    prev_neighbor=prev_gate_neighbor,
                    **repair_extra_kwargs,
                )
                tier1_term_repairs.append(rep_rec)
                if rep_rec.get("accepted"):
                    for rcid in rep_rec["cue_ids"]:
                        repaired_cue_ids.add(int(rcid))
            prev_gate_neighbor = (block_out[last_gid_cid][0], block_out[last_gid_cid][1])

        for c in block:
            cid = int(c["id"])
            en_c, zh = block_out[cid]
            translated_map[cid] = (en_c, zh)
            rolling_ctx.append({"en": en_c, "zh": zh})

    blocks = _partition_cues_group_safe(cues, max(1, eff_block_size))
    total_blocks = len(blocks)
    for b_idx, block in enumerate(blocks):
        _process_block(block, want_summary=(b_idx == total_blocks - 1))

    out_cues: list[dict[str, Any]] = []
    for c in cues:
        cid = int(c["id"])
        en_c, zh = translated_map[cid]
        lo_s, hi_s = budgets[cid]
        item = dict(c)
        item["en_clean"] = en_c
        item["zh_draft"] = zh
        item["zh_initial"] = zh
        item["target_syl_range"] = [lo_s, hi_s]
        if c.get("locked") or c.get("manual_override"):
            item["en_clean"] = str(c.get("en_clean") or c.get("text_en") or "")
            item["zh_initial"] = str(c.get("zh_initial") or c.get("zh_draft") or c.get("final_zh") or "")
            item["zh_draft"] = str(c.get("zh_draft") or item["zh_initial"])
        elif cid in repaired_cue_ids:
            item["tier1_term_repaired"] = True
        out_cues.append(item)

    validate_translation_cues(out_cues, glossary_data, previous_cue=prev_tail[-1] if prev_tail else None)
    write_json(
        out_path,
        {
            "cache_key": cache_key,
            "model": cfg.model,
            "base_url": sanitize_llm_config_for_report(cfg)["base_url"],
            "chunk_summary": latest_summary,
            "new_terms_added": added_new_terms,
            "tier1_term_repairs": tier1_term_repairs,
            "cues": out_cues,
        },
    )

    if story_state_out is not None:
        _update_story_state(
            story_state_out,
            meta=meta,
            chunk=chunk,
            chunk_summary=latest_summary,
            out_cues=out_cues,
            video_premise=video_premise,
        )

    return out_cues


def _number_present_in_zh(num_str: str, zh: str) -> bool:
    clean = num_str.replace(",", "")
    if clean in zh or num_str in zh:
        return True
    if clean.isdigit():
        val = int(clean)
        if val >= 10000 and ("万" in zh):
            return True
        if val >= 1000 and ("千" in zh):
            return True
        if 100 <= val < 1000 and ("百" in zh) and any(ch in zh for ch in _CN_DIGIT_MAP.get(clean[0], "")):
            return True
        if 10 <= val < 100 and ("十" in zh):
            if clean[0] == "1" or any(ch in zh for ch in _CN_DIGIT_MAP.get(clean[0], "")):
                return True
        if len(clean) == 1 and any(ch in zh for ch in _CN_DIGIT_MAP.get(clean, "")):
            return True
    elif "." in clean:
        head, tail = clean.split(".", 1)
        if "点" in zh and head.isdigit() and tail.isdigit():
            head_ok = _number_present_in_zh(head, zh)
            tail_ok = any(ch in zh for ch in _CN_DIGIT_MAP.get(tail[0], "")) if tail else True
            if head_ok and tail_ok:
                return True
    return False


_CONTINUATION_ELLIPSIS_RE = re.compile(r"(?:……|…|\.{3})\s*[”’\"')）]?\s*$")
_EDGE_PUNCT_TAIL_RE = re.compile(r"[\s，,。\.、；;：:！!？\?…—\-~\"'“”‘’()（）]+$")
_EDGE_PUNCT_HEAD_RE = re.compile(r"^[\s，,。\.、；;：:！!？\?…—\-~\"'“”‘’()（）]+")

_BOUNDARY_DUP_1CHAR = set("能会要让把给去来就也都但而并是")
_BOUNDARY_DUP_2CHAR = {
    "可以",
    "能够",
    "应该",
    "需要",
    "必须",
    "因为",
    "所以",
    "如果",
    "但是",
    "而且",
    "并且",
    "或者",
    "然后",
    "接着",
    "就是",
    "其实",
    "已经",
    "正在",
    "就会",
    "就能",
    "也能",
    "还能",
    "都会",
    "都能",
    "不仅",
    "虽然",
    "不过",
    "只是",
    "甚至",
    "还是",
    "也是",
    "都是",
    "不是",
    "为了",
    "通过",
    "关于",
}
_BOUNDARY_DUP_STEM_PAIRS = {("能够", "能"), ("能", "能够")}
_NON_MODAL_SUFFIXES: dict[str, set[str]] = {
    "能": {
        "功能", "性能", "技能", "智能", "潜能", "本能", "全能", "产能",
        "效能", "耗能", "节能", "动能", "势能", "电能", "热能", "光能",
        "核能", "高能", "低能", "无能", "万能", "体能",
    },
    "会": {
        "机会", "会议", "社会", "体会", "误会", "大会", "协会", "工会",
        "约会", "展会", "晚会", "聚会", "教会", "议会", "领会", "理会",
        "照会", "行会", "商会", "总会", "分会", "例会",
    },
    "要": {
        "重要", "主要", "必要", "首要", "次要", "概要", "摘要", "纲要",
        "提要", "纪要", "简要", "紧要", "险要", "机要", "政要", "权要",
    },
    "来": {
        "未来", "原来", "本来", "后来", "以来", "从来", "向来", "历来",
        "近来", "外来", "年来", "月来", "日来",
    },
    "去": {"过去", "逝去", "离去", "死去"},
    "就": {"成就", "造就", "迁就", "将就"},
    "都": {"首都", "成都", "古都", "大都", "帝都", "魔都", "花都"},
    "并": {"合并", "兼并", "吞并", "归并", "一并"},
    "让": {"转让", "避让", "礼让", "退让", "谦让", "忍让", "出让"},
    "把": {"火把", "车把", "门把", "拖把", "扫把"},
    "给": {"供给", "补给", "配给", "自给"},
}


def _normalized_intent(text: str) -> str:
    return "".join(ch.casefold() for ch in unicodedata.normalize("NFKC", text) if ch.isalnum())


def _english_restart(left: str, right: str) -> bool:
    words = re.findall(r"[a-z0-9]+(?:'[a-z]+)?", left.casefold())
    following = re.findall(r"[a-z0-9]+(?:'[a-z]+)?", right.casefold())
    had_filler = bool(words and words[-1] in {"um", "uh", "erm", "er"})
    while words and words[-1] in {"um", "uh", "erm", "er"}:
        words.pop()
    return bool(
        2 <= len(words) <= 8 and len(following) > len(words)
        and following[:len(words)] == words
        and (had_filler or not re.search(r"[.!?]\s*$", left))
    )


def check_adjacent_cue_coherence(
    en_list: list[str], zh_list: list[str],
    *, protected_cues: list[bool] | None = None, check_single_cues: bool = True,
) -> tuple[bool, list[str]]:
    """Conservative full-intent duplicate and broken-modifier checks across any adjacent cues."""
    if len(en_list) != len(zh_list) or (protected_cues is not None and len(protected_cues) != len(zh_list)):
        return False, ["group_len_mismatch"]
    protected = protected_cues if protected_cues is not None else [False] * len(zh_list)
    issues: list[str] = []
    for idx in range(len(zh_list) - 1):
        if protected[idx] and protected[idx + 1]:
            continue
        left, right = str(zh_list[idx] or ""), str(zh_list[idx + 1] or "")
        a, b = _normalized_intent(left), _normalized_intent(right)
        restart = _english_restart(en_list[idx], en_list[idx + 1])
        if a and b and restart:
            exact = a == b and len(a) >= 4
            # Numbers, negation and modal changes can reverse the meaning of
            # otherwise nearly identical Chinese. Never treat those as duplicates.
            marker_pattern = r"\d+|[零一二三四五六七八九十百千万两]+|不|没|未|无|别|能|可|会|要|必须"
            near = (
                min(len(a), len(b)) >= 8
                and re.findall(marker_pattern, a) == re.findall(marker_pattern, b)
                and SequenceMatcher(None, a, b, autojunk=False).ratio() >= 0.90
            )
            if exact or near:
                issues.append(f"adjacent_duplicate:{idx}->{idx + 1}:restart")

        left_core = re.sub(r"[\s，。！？、,.!?；;：:]+$", "", left)
        right_core = re.sub(r"^[\s，。！？、,.!?；;：:]+", "", right)
        compressed = bool(re.search(r"(?:净|清洁)上下文(?:子)?\s*(?:AI\s*)?助手", right_core, re.IGNORECASE))
        strong_tail = left_core.endswith(("全新的", "崭新的", "干净的", "新的"))
        independent_restart = bool(re.match(r"\s*(?:a|an)\s+(?:new|clean|fresh)\b", en_list[idx + 1], re.IGNORECASE))
        # A possessive/nominalized 的 (e.g. 这是我的) is not a detached modifier.
        clause_restart = bool(re.match(r"(?:然后|因此|所以|但是|接下来|我们(?:要|会)|它(?:会|能))", right_core))
        if strong_tail and (compressed or independent_restart or clause_restart):
            issues.append(f"dangling_modifier:{idx}->{idx + 1}")
    # The malformed noun phrase can also occur in a single cue.
    for idx, text in enumerate(zh_list):
        if check_single_cues and not protected[idx] and re.search(r"(?:净|清洁)上下文(?:子)?\s*(?:AI\s*)?助手", str(text), re.IGNORECASE):
            issue = f"compressed_modifier:{idx}:clean_context"
            if issue not in issues:
                issues.append(issue)
    return not issues, issues


class TranslationCoherenceError(ValueError):
    """Unsafe automatic cue text must be corrected before TTS/rendering."""

    def __init__(self, issues: list[str]) -> None:
        self.issues = issues
        super().__init__("Unsafe cue translation: " + ", ".join(issues))


def validate_translation_cues(
    cues: list[dict[str, Any]], glossary_data: dict[str, Any] | None = None,
    *, previous_cue: dict[str, Any] | None = None,
) -> None:
    """Fail closed on unsafe automatic text without changing protected cues or timing."""
    en = [str(c.get("text_en") or c.get("en_clean") or "") for c in cues]
    zh = [str(c.get("zh_initial") or c.get("zh_draft") or "") for c in cues]
    protected = [bool(c.get("locked") or c.get("manual_override")) for c in cues]
    _, issues = check_adjacent_cue_coherence(en, zh, protected_cues=protected)
    if previous_cue and cues:
        prev_en = str(previous_cue.get("text_en") or previous_cue.get("en_clean") or "")
        prev_zh = str(previous_cue.get("final_zh") or previous_cue.get("zh_initial") or previous_cue.get("zh_draft") or "")
        _, boundary_issues = check_adjacent_cue_coherence(
            [prev_en, en[0]], [prev_zh, zh[0]],
            protected_cues=[True, protected[0]], check_single_cues=False,
        )
        issues.extend("previous_chunk:" + issue for issue in boundary_issues)
    for cue, text in zip(cues, zh):
        if cue.get("locked") or cue.get("manual_override"):
            continue
        _, term_issues = check_group_terminology([str(cue.get("text_en") or "")], [text], glossary_data)
        # Canonical terms may move between siblings, so per-cue missing-term
        # checks belong to the whole-group gate, not this adjacent-cue audit.
        issues.extend(f"cue:{cue['id']}:{i}" for i in term_issues if not i.startswith("term_missing:"))
    if issues:
        raise TranslationCoherenceError(issues)


def _is_valid_spoken_candidate(
    zh_text: str,
    en_text: str,
    glossary_data: dict[str, Any] | None = None,
    ref_zh: str | None = None,
) -> bool:
    """Allow normal Chinese text, or pure kept-English glossary terms / acronyms / numbers without stray untranslated English."""
    z = (zh_text or "").strip()
    if len(z) < 2:
        return False
    if re.search(r"[\u4e00-\u9fff]", z):
        return True

    alpha_tokens = re.findall(r"[A-Za-z][A-Za-z0-9._-]*", z)
    has_digits = bool(re.search(r"\d", z))
    if not alpha_tokens and not has_digits:
        return False

    if not alpha_tokens:
        return True

    allowed_words: set[str] = set()
    if glossary_data:
        for ent in match_terms_in_text(en_text, glossary_data, include_proposed=True):
            policy = str(ent.get("policy") or "").strip().lower()
            tgt = str(ent.get("target") or "")
            is_kept_en = policy in ("keep", "keep_with_note") or (
                tgt.isascii() and not re.search(r"[\u4e00-\u9fff]", tgt)
            )
            if not is_kept_en:
                continue
            for phrase in (ent.get("source"), tgt, *(ent.get("aliases") or [])):
                for w in re.findall(r"[A-Za-z0-9]+", str(phrase or "").lower()):
                    allowed_words.add(w)
                    allowed_words.add(_canonical_sing_word(w))
    for acr in re.findall(r"\b[A-Z]{2,5}\b", en_text or ""):
        allowed_words.add(acr.lower())
    if not allowed_words and ref_zh and not re.search(r"[\u4e00-\u9fff]", ref_zh):
        for w in re.findall(r"[A-Za-z0-9]+", ref_zh.lower()):
            allowed_words.add(w)
            allowed_words.add(_canonical_sing_word(w))

    if not allowed_words:
        return False

    for tok in alpha_tokens:
        parts = re.findall(r"[a-z0-9]+", tok.lower())
        if not parts:
            return False
        for p in parts:
            if p not in allowed_words and _canonical_sing_word(p) not in allowed_words:
                return False
    return True


def check_group_coherence(
    group_en_list: list[str],
    group_zh_list: list[str],
    *,
    min_syl_per_cue: list[int] | None = None,
    ref_zh_list: list[str] | None = None,
    glossary_data: dict[str, Any] | None = None,
) -> tuple[bool, list[str]]:
    """Deterministic whole-group coherence, fact-conservation, and terminology validator for a sentence_id group."""
    issues: list[str] = []
    if not group_zh_list or len(group_zh_list) != len(group_en_list):
        return False, ["group_len_mismatch"]

    n_cues = len(group_zh_list)

    # 1. Per-sibling non-empty & minimum syllable check + 2. Non-final continuation ellipsis check
    for idx, raw_z in enumerate(group_zh_list):
        z = (raw_z or "").strip()
        ref_z = ref_zh_list[idx] if ref_zh_list and idx < len(ref_zh_list) else None
        if not _is_valid_spoken_candidate(z, group_en_list[idx], glossary_data, ref_z):
            issues.append(f"empty_sibling:{idx}")
            continue
        req_min = 2
        if min_syl_per_cue is not None and idx < len(min_syl_per_cue):
            req_min = max(2, int(min_syl_per_cue[idx]))
        syl = count_spoken_syllables(z)
        if syl < req_min:
            issues.append(f"short_sibling:{idx}:{syl}<{req_min}")
        if idx < n_cues - 1 and _CONTINUATION_ELLIPSIS_RE.search(z):
            issues.append(f"continuation_ellipsis:{idx}")

    _, adjacent_issues = check_adjacent_cue_coherence(group_en_list, group_zh_list)
    issues.extend(adjacent_issues)

    # 3. Duplicate boundary predicate / modal / connector collisions across adjacent siblings
    for idx in range(n_cues - 1):
        left_core = _EDGE_PUNCT_TAIL_RE.sub("", (group_zh_list[idx] or "").strip())
        right_core = _EDGE_PUNCT_HEAD_RE.sub("", (group_zh_list[idx + 1] or "").strip())
        if not left_core or not right_core:
            continue
        dup_found = False
        if len(left_core) >= 2 and len(right_core) >= 2:
            tail2 = left_core[-2:]
            head2 = right_core[:2]
            if tail2 == head2 and tail2 in _BOUNDARY_DUP_2CHAR:
                issues.append(f"boundary_duplicate:{idx}->{idx + 1}:{tail2}")
                dup_found = True
        if not dup_found:
            for l_stem, r_stem in _BOUNDARY_DUP_STEM_PAIRS:
                if left_core.endswith(l_stem) and right_core.startswith(r_stem):
                    issues.append(f"boundary_duplicate:{idx}->{idx + 1}:{l_stem}/{r_stem}")
                    dup_found = True
                    break
        if not dup_found:
            ch = left_core[-1]
            if ch in _BOUNDARY_DUP_1CHAR and right_core[0] == ch:
                tail2 = left_core[-2:] if len(left_core) >= 2 else ""
                if tail2 not in _NON_MODAL_SUFFIXES.get(ch, ()) and not (
                    ch == "去" and right_core.startswith("去年")
                ):
                    issues.append(f"boundary_duplicate:{idx}->{idx + 1}:{ch}")

    # 4. Group-level fact conservation (numbers & core acronyms may move cleanly across siblings)
    combined_en = " ".join(str(x or "") for x in group_en_list)
    combined_zh = " ".join(str(x or "") for x in group_zh_list)
    ref_combined_zh = " ".join(str(x or "") for x in ref_zh_list) if ref_zh_list is not None else None

    for num in dict.fromkeys(extract_numbers_and_codes(combined_en)):
        if ref_combined_zh is None or _number_present_in_zh(num, ref_combined_zh):
            if not _number_present_in_zh(num, combined_zh):
                issues.append(f"group_dropped_number:{num}")

    combined_zh_upper = combined_zh.upper()
    ref_upper = ref_combined_zh.upper() if ref_combined_zh is not None else None
    for acr in sorted(set(re.findall(r"\b[A-Z]{2,5}\b", combined_en))):
        must_keep = (
            (acr in _KEEP_CONCISE_ACRONYMS and (ref_upper is None or acr in ref_upper))
            or (ref_upper is not None and acr in ref_upper)
        )
        if must_keep and acr not in combined_zh_upper:
            issues.append(f"group_dropped_acronym:{acr}")

    # 5. Deterministic terminology consistency gate across the whole sentence_id group
    _, term_issues = check_group_terminology(
        group_en_list,
        group_zh_list,
        glossary_data,
        ref_zh_list=ref_zh_list,
    )
    issues.extend(term_issues)

    return len(issues) == 0, issues


def check_semantic_integrity(
    text_en: str,
    zh_initial: str,
    zh_candidate: str,
    *,
    target_syllables: int | None = None,
    direction: str = "shorten",
    glossary_data: dict[str, Any] | None = None,
) -> tuple[bool, list[str]]:
    """Deterministic guard for both shortening and expansion rewrites."""
    issues: list[str] = []
    cand = zh_candidate.strip()
    if len(cand) < 2:
        return False, ["empty_candidate"]
    if not _is_valid_spoken_candidate(cand, text_en, glossary_data, zh_initial):
        return False, ["no_chinese_chars"]
    issues.extend(check_untranslated_generic_concepts(cand, glossary_data))

    init_syl = count_spoken_syllables(zh_initial)
    cand_syl = count_spoken_syllables(cand)

    if direction == "expand":
        if cand_syl < init_syl:
            issues.append("shorter_than_initial")
        win_floor = (target_syllables + 4) if target_syllables is not None else 0
        max_allowed_syl = max(init_syl + 4, int(math.ceil(init_syl * 1.75)), win_floor)
        if cand_syl > max_allowed_syl:
            issues.append("over_expanded")
    else:
        min_syl = max(4, int(init_syl * 0.42))
        if target_syllables is not None:
            min_syl = min(min_syl, max(2, int(target_syllables * 0.72)))
        if init_syl >= 10 and cand_syl < min_syl:
            issues.append("over_compressed")

    init_clean = re.sub(r"\s+", "", zh_initial)
    cand_clean = re.sub(r"\s+", "", cand)
    if cand_clean.endswith(("，", "、", ",", "：", ":")):
        if not init_clean.endswith(("，", "、", ",")):
            issues.append("dangling_comma")

    en_nums = extract_numbers_and_codes(text_en)
    for n in en_nums:
        if _number_present_in_zh(n, zh_initial) and not _number_present_in_zh(n, cand):
            issues.append(f"dropped_number:{n}")

    for acr in set(re.findall(r"\b[A-Z]{2,5}\b", text_en)):
        if acr in zh_initial.upper() and acr not in cand.upper():
            issues.append(f"dropped_acronym:{acr}")

    if glossary_data:
        _, term_issues = check_group_terminology(
            [text_en],
            [cand],
            glossary_data,
            ref_zh_list=[zh_initial],
        )
        issues.extend(term_issues)

    return len(issues) == 0, issues


def _reflection_candidate_ok(
    en_clean: str,
    zh_draft: str,
    zh_polished: str,
    *,
    glossary_data: dict[str, Any] | None = None,
) -> bool:
    cand = zh_polished.strip()
    if not _is_valid_spoken_candidate(cand, en_clean, glossary_data, zh_draft):
        return False
    if check_untranslated_generic_concepts(cand, glossary_data):
        return False
    draft_syl = count_spoken_syllables(zh_draft)
    cand_syl = count_spoken_syllables(cand)
    if draft_syl >= 8 and (cand_syl < max(4, int(draft_syl * 0.45)) or cand_syl > int(draft_syl * 1.85)):
        return False
    for n in extract_numbers_and_codes(en_clean):
        if _number_present_in_zh(n, zh_draft) and not _number_present_in_zh(n, cand):
            return False
    for acr in set(re.findall(r"\b[A-Z]{2,5}\b", en_clean)):
        if acr in zh_draft.upper() and acr not in cand.upper():
            return False
    if glossary_data:
        term_ok, _ = check_group_terminology([en_clean], [cand], glossary_data, ref_zh_list=[zh_draft])
        if not term_ok:
            return False
    return True


def reflect_polish_cues(
    translated_cues: list[dict[str, Any]],
    *,
    meta: dict[str, Any],
    chunk: dict[str, Any],
    glossary_data: dict[str, Any],
    out_path: Path,
    llm_config: LLMConfig | None = None,
    block_size: int | None = None,
    tracker: LLMCallTracker | None = None,
    tone: ToneCardConfig | None = None,
) -> list[dict[str, Any]]:
    """Optional dedicated reflection pass (enabled via --two-pass-reflect or when using basic Tier-1)."""
    cfg = llm_config or resolve_llm_config()
    block_size = block_size if block_size is not None else resolve_stage_params(cfg, "reflect_polish").max_batch_size
    ensure_glossary_schema(glossary_data)
    glossary = glossary_data.get("glossary") or {}
    term_entries_digest = {
        k: (
            ent.get("target"),
            ent.get("policy"),
            ent.get("strictness"),
            ent.get("kind"),
            tuple(ent.get("aliases") or ()),
            tuple(ent.get("zh_aliases") or ()),
            ent.get("status"),
        )
        for k, ent in (glossary_data.get("term_entries") or {}).items()
        if isinstance(ent, dict)
    }
    style = glossary_data.get("style") or "自然口语化中文讲解"

    cache_key = sha256_obj(
        {
            "schema_v": 3,
            "base_url": sanitize_llm_config_for_report(cfg)["base_url"],
            **_llm_cache_settings(cfg),
            "model": cfg.model,
            **({"tone": asdict(tone)} if tone is not None else {}),
            "cues": [
                (c["id"], c.get("en_clean") or c.get("text_en", ""), c.get("zh_draft") or c.get("zh_initial", ""))
                for c in translated_cues
            ],
            "glossary": glossary,
            "term_entries": term_entries_digest,
            "term_conflicts": glossary_data.get("term_conflicts"),
            "glossary_revision": int(glossary_data.get("revision") or 1),
            "protected": [(c["id"], c.get("locked"), c.get("manual_override"), c.get("zh_initial")) for c in translated_cues],
            "style": style,
        }
    )
    if out_path.exists():
        cached = read_json(out_path)
        if cached.get("cache_key") == cache_key and len(cached.get("cues") or []) == len(translated_cues):
            validate_translation_cues(cached["cues"], glossary_data)
            return cached["cues"]

    polished_map: dict[int, str] = {}
    rolling_prev: list[str] = []

    def _process_polish_block(block: list[dict[str, Any]]) -> None:
        block_en = " ".join(str(c.get("en_clean") or c.get("text_en", "")) for c in block)
        glossary_txt = format_glossary_for_text(block_en, glossary_data)
        prev_block = ""
        if rolling_prev:
            prev_block = "前文已润色定稿（仅供语境衔接）：\n" + "\n".join(f"  - {s}" for s in rolling_prev[-3:]) + "\n\n"

        items_json = json.dumps(
            [
                {
                    "id": c["id"],
                    "en": c.get("en_clean") or c.get("text_en", ""),
                    "zh": c.get("zh_draft") or c.get("zh_initial", ""),
                }
                for c in block
            ],
            ensure_ascii=False,
            separators=(",", ":"),
        )

        prompt = f"""你是资深中文视频配音审校总监。请对每条初稿 `zh` 对照 `en` 做反思润色：彻底去除翻译腔、自然意译英文习语、保持原节奏与数字缩写不丢。严格输出 JSON 数组 `[{{"id":1,"zh":"..."}}]`，不要代码块或解释。
{_ADJACENT_CUE_RULE}
{_GENERIC_CONCEPT_RULE}

术语表：
{glossary_txt}
口吻：{style}
{prev_block}输入：
{items_json}"""

        raw = ""
        try:
            raw = _call_llm_api(
                prompt,
                **({"system_prompt": tone_prompts.build_translate_block_system_prompt(tone)} if tone else {}),
                llm_config=cfg,
                **stage_call_kwargs(cfg, "reflect_polish", len(block)),
                retry_on_timeout=(len(block) == 1),
                tracker=tracker,
                tier="tier1",
                stage="reflect_polish",
                cue_count=len(block),
            )
        except (ConfigError, LLMRequestRejectedError):
            raise
        except LLMOutputTruncatedError:
            if len(block) > 1:
                mid = len(block) // 2
                _process_polish_block(block[:mid])
                _process_polish_block(block[mid:])
                return
            raise
        except Exception:
            if len(block) > 1:
                mid = len(block) // 2
                _process_polish_block(block[:mid])
                _process_polish_block(block[mid:])
                return
            raw = ""

        parsed: list[dict[str, Any]] = []
        if raw:
            try:
                obj = _parse_json_lenient(raw)
                if isinstance(obj, list):
                    parsed = obj
            except Exception:
                parsed = []

        block_out: dict[int, str] = {}
        for item in parsed:
            if not isinstance(item, dict) or "id" not in item:
                continue
            val = item.get("zh") or item.get("zh_polished") or item.get("zh_initial")
            if val:
                try:
                    block_out[int(item["id"])] = _clean_spoken_zh(str(val))
                except (ValueError, TypeError):
                    pass

        for c in block:
            cid = int(c["id"])
            en_clean = str(c.get("en_clean") or c.get("text_en", ""))
            zh_draft = str(c.get("zh_draft") or c.get("zh_initial", ""))
            cand = block_out.get(cid)
            final_p = (
                cand
                if (cand and _reflection_candidate_ok(en_clean, zh_draft, cand, glossary_data=glossary_data))
                else zh_draft
            )
            polished_map[cid] = final_p
            rolling_prev.append(final_p)

    for start in range(0, len(translated_cues), max(1, block_size)):
        _process_polish_block(translated_cues[start : start + max(1, block_size)])

    out_cues: list[dict[str, Any]] = []
    for c in translated_cues:
        cid = int(c["id"])
        item = dict(c)
        item["en_clean"] = str(c.get("en_clean") or c.get("text_en", ""))
        item["zh_draft"] = str(c.get("zh_draft") or c.get("zh_initial", ""))
        item["zh_initial"] = polished_map[cid]
        if c.get("locked") or c.get("manual_override"):
            item["zh_initial"] = str(c.get("zh_initial") or c.get("zh_draft") or "")
        out_cues.append(item)

    validate_translation_cues(out_cues, glossary_data)
    write_json(out_path, {"cache_key": cache_key, "model": cfg.model, "base_url": sanitize_llm_config_for_report(cfg)["base_url"], "cues": out_cues})
    return out_cues


def batch_rewrite_cues_tier2(
    flagged_items: list[dict[str, Any]],
    *,
    glossary: dict[str, str],
    tier2_config: LLMConfig,
    tracker: LLMCallTracker | None = None,
    max_batch_size: int | None = None,
) -> dict[int, str]:
    """Tier-2 surgical escalation with balanced auto sub-batching (<= max_batch_size) and half-split fallback.

    Ideal for `anycodex/gpt-6.1-sol` (automatically omits `temperature`): high causal/length accuracy
    at minimal quota cost while keeping prompt sizes bounded on long chunks.
    """
    if not flagged_items:
        return {}

    cap = max(1, int(max_batch_size if max_batch_size is not None else resolve_stage_params(tier2_config, "batch_surgical_rewrite").max_batch_size))
    last_leaf_err: Exception | None = None

    def _run_subbatch(sub_items: list[dict[str, Any]]) -> dict[int, str]:
        nonlocal last_leaf_err
        if not sub_items:
            return {}

        joined_en = " ".join(str(x.get("en_clean") or "") for x in sub_items)
        projected = project_glossary_for_text(joined_en, glossary)
        term_block = _format_glossary_lines(projected) if projected.get("glossary") else "（保持专有名词与缩写如 PR/AI/DDD 原貌）"

        payload_items: list[dict[str, Any]] = []
        for x in sub_items:
            direction = x["direction"]
            t_syl = int(x["target_syl"])
            if direction == "shorten":
                if t_syl <= 3:
                    action_note = (
                        f"极短时间窗超长({x['measured_ms']}ms > {x['allowed_ms']}ms)，"
                        f"必须精炼到严格不超过 {t_syl} 个汉字/音节（绝不加“咱们/这就/吧”等语气凑字，如2字“开始。”），保住核心含义"
                    )
                else:
                    action_note = (
                        f"超长({x['measured_ms']}ms > {x['allowed_ms']}ms)，"
                        f"需精炼到约 {t_syl} 音节（勿超 {t_syl + 1} 音节），保住核心因果/数字/专名"
                    )
            else:
                action_note = (
                    f"偏短嘴动无声({x['measured_ms']}ms < {x['base_ms']}ms)，"
                    f"需忠实原意自然说饱满到约 {t_syl} 音节，严禁瞎编注水"
                )
            payload_items.append(
                {
                    "id": int(x["id"]),
                    "en": x["en_clean"],
                    "zh_cur": x["zh_current"],
                    "task": action_note,
                    "target_syl": t_syl,
                }
            )

        prompt = f"""你是顶级中文配音时序精修专家。以下几条句子实测 TTS 语长未命中视频时间窗，请按每条的 `task` 和 `target_syl`（1汉字≈1音节）一次性精修定稿：

相关术语表：
{term_block}

硬性要求：
{_ADJACENT_CUE_RULE}
{_GENERIC_CONCEPT_RULE}
1. 严格贴近每条的 `target_syl`（常规句误差 ±2 音节内；若 `target_syl <= 3` 属极短时间窗，必须严格 `<= target_syl` 音节，禁止加“咱们/这就/吧”等凑字词），口语自然地道、绝不要电报体，英文习语按中文习惯意译。
2. 严保所有数字、英文缩写和核心因果关系；严禁添加括号注释。
3. 严格输出 JSON 数组 `[{{"id":1,"zh":"..."}}]`，不要代码块或任何多余解释。

待精修句子：
{json.dumps(payload_items, ensure_ascii=False, indent=2)}"""

        try:
            raw = _call_llm_api(
                prompt,
                llm_config=tier2_config,
                **stage_call_kwargs(tier2_config, "batch_surgical_rewrite", len(sub_items)),
                retry_on_timeout=(len(sub_items) == 1),
                tracker=tracker,
                tier="tier2",
                stage="batch_surgical_rewrite",
                cue_count=len(sub_items),
            )
        except (ConfigError, LLMRequestRejectedError):
            raise
        except Exception as exc:
            if len(sub_items) > 1:
                mid = len(sub_items) // 2
                left = _run_subbatch(sub_items[:mid])
                right = _run_subbatch(sub_items[mid:])
                return {**left, **right}
            last_leaf_err = exc
            return {}

        sub_out: dict[int, str] = {}
        try:
            obj = _parse_json_lenient(raw)
            arr = obj.get("cues") if isinstance(obj, dict) else obj
            if isinstance(arr, list):
                for it in arr:
                    if isinstance(it, dict) and "id" in it and (it.get("zh") or it.get("zh_new")):
                        cid = int(it["id"])
                        zh = _clean_spoken_zh(str(it.get("zh") or it.get("zh_new")))
                        if zh:
                            sub_out[cid] = zh
        except Exception:
            sub_out = {}

        if not sub_out and len(sub_items) > 1:
            mid = len(sub_items) // 2
            left = _run_subbatch(sub_items[:mid])
            right = _run_subbatch(sub_items[mid:])
            return {**left, **right}

        return sub_out

    # Split flagged_items into evenly balanced sub-batches of <= cap cues
    n_total = len(flagged_items)
    n_batches = math.ceil(n_total / cap)
    base_sz, rem = divmod(n_total, n_batches)

    merged: dict[int, str] = {}
    pos = 0
    for b_idx in range(n_batches):
        sz = base_sz + (1 if b_idx < rem else 0)
        batch = flagged_items[pos : pos + sz]
        pos += sz
        merged.update(_run_subbatch(batch))

    if not merged and last_leaf_err is not None:
        raise last_leaf_err
    return merged


def _pack_groups_for_tier2(
    flagged_groups: list[dict[str, Any]],
    max_cues_per_batch: int,
) -> list[list[dict[str, Any]]]:
    """Pack whole sentence_id groups into balanced sub-batches <= max_cues_per_batch without ever splitting inside a group."""
    cap = max(1, int(max_cues_per_batch))
    total_cues = sum(max(1, len(g.get("cues") or [])) for g in flagged_groups)
    n_target_batches = max(1, math.ceil(total_cues / cap))
    soft_target = max(1, math.ceil(total_cues / n_target_batches))

    batches: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_cues = 0
    for idx, g in enumerate(flagged_groups):
        g_len = max(1, len(g.get("cues") or []))
        remaining_groups = len(flagged_groups) - idx
        remaining_batches_needed = max(0, n_target_batches - len(batches) - 1)
        if cur and (
            cur_cues + g_len > cap
            or (
                remaining_batches_needed > 0
                and remaining_groups >= remaining_batches_needed
                and cur_cues >= soft_target
            )
        ):
            batches.append(cur)
            cur = [g]
            cur_cues = g_len
        else:
            cur.append(g)
            cur_cues += g_len
    if cur:
        batches.append(cur)
    return batches


_HIGH_RISK_EN_TOKEN_RE = re.compile(
    r"\b(?:not|no|never|without|cannot|can't|don't|doesn't|didn't|won't|isn't|aren't|wasn't|weren't|"
    r"it|its|this|that|these|those|they|them|their|he|him|his|she|her|which)\b",
    re.IGNORECASE,
)


def batch_rewrite_groups_tier2(
    flagged_groups: list[dict[str, Any]],
    *,
    glossary: dict[str, str],
    tier2_config: LLMConfig,
    low_risk_config: LLMConfig | None = None,
    glossary_data: dict[str, Any] | None = None,
    tracker: LLMCallTracker | None = None,
    max_cues_per_batch: int | None = None,
    tone: ToneCardConfig | None = None,
) -> dict[int, str]:
    """Whole-group joint Tier-2 rewrite preserving locked cues verbatim and sub-batching strictly on group boundaries."""
    if not flagged_groups:
        return {}

    params = resolve_stage_params(tier2_config, "batch_group_rewrite")
    concurrency = params.max_concurrency
    if type(concurrency) is not int or concurrency < 1:
        raise ConfigError("batch_group_rewrite.max_concurrency must be a positive integer")
    flagged_groups = deepcopy(flagged_groups)
    eff_glossary_src: dict[str, Any] = deepcopy(glossary_data if glossary_data is not None else glossary)
    last_leaf_err: Exception | None = None
    abort = Event()

    def _is_high_risk_group(g: dict[str, Any]) -> bool:
        if g.get("coherence_issues"):
            return True
        g_cues = g.get("cues") or []
        if len(g_cues) > 1:
            return True
        for c in g_cues:
            if str(c.get("direction") or "") == "coherence":
                return True
            zh_cur = str(c.get("zh_current") or "")
            if "……" in zh_cur or "..." in zh_cur:
                return True
            en_txt = str(c.get("en_clean") or "")
            if extract_numbers_and_codes(en_txt) or _HIGH_RISK_EN_TOKEN_RE.search(en_txt):
                return True
            for ent in match_terms_in_text(
                en_txt, eff_glossary_src, include_proposed=False
            ):
                if ent.get("strictness") == "hard":
                    return True
        return False

    def _resolve_low_risk_call_config(cue_cnt: int) -> tuple[LLMConfig, dict[str, Any]]:
        base_cfg = low_risk_config if low_risk_config is not None else tier2_config
        has_custom_stage_budget = (
            base_cfg.max_tokens is not None
            or "batch_group_rewrite" in (base_cfg.stage_overrides or {})
        )
        call_kwargs = stage_call_kwargs(base_cfg, "batch_group_rewrite", cue_cnt)
        if has_custom_stage_budget:
            return base_cfg, call_kwargs
        call_kwargs = dict(call_kwargs)
        call_kwargs["max_tokens"] = min(
            int(call_kwargs["max_tokens"]),
            max(1024, 320 * max(1, cue_cnt)),
        )
        return base_cfg, call_kwargs

    def _run_group_subbatch(
        sub_groups: list[dict[str, Any]],
        call_tracker: LLMCallTracker | None,
        leaf_errors: list[Exception],
        *,
        low_risk: bool = False,
    ) -> dict[int, str]:
        if not sub_groups or abort.is_set():
            return {}

        all_cues = [c for g in sub_groups for c in (g.get("cues") or [])]
        if not all_cues:
            return {}

        joined_en = " ".join(str(c.get("en_clean") or "") for c in all_cues)
        projected = project_glossary_for_text(joined_en, eff_glossary_src, include_proposed=False)
        term_block = _format_glossary_lines(projected) if projected.get("glossary") else "（保持专有名词与缩写如 PR/AI/DDD 原貌）"

        locked_verbatim: dict[int, str] = {}
        payload_groups: list[dict[str, Any]] = []
        for g in sub_groups:
            g_cues_payload: list[dict[str, Any]] = []
            for c in g.get("cues") or []:
                cid = int(c["id"])
                locked = bool(c.get("locked") or c.get("manual_override"))
                zh_cur = str(c.get("zh_current") or "")
                direction = str(c.get("direction") or "ok")
                t_syl = int(c.get("target_syl") or count_spoken_syllables(zh_cur))
                if locked:
                    locked_verbatim[cid] = zh_cur
                    action_note = "【已锁定】必须逐字原样保留，严禁修改任何字符，同组其余未锁定子句需与本句无缝衔接"
                elif direction == "shorten":
                    if t_syl <= 3:
                        action_note = (
                            f"极短时间窗超长({c.get('measured_ms')}ms > {c.get('allowed_ms')}ms)，"
                            f"必须精炼到严格不超过 {t_syl} 音节（绝不加“咱们/这就/吧”等凑字词）"
                        )
                    elif t_syl <= 6:
                        action_note = (
                            f"短时间窗超长({c.get('measured_ms')}ms > {c.get('allowed_ms')}ms)，"
                            f"需精炼到约 {t_syl} 音节（绝不超越 {t_syl} 音节太长）；若必须保留的英文术语本身已占满预算，"
                            "可直接省略多余的引导汉字（如“叫/即/就是/所以”）只保留术语本身，严禁把英文硬锁术语改译中文"
                        )
                    else:
                        action_note = (
                            f"超长({c.get('measured_ms')}ms > {c.get('allowed_ms')}ms)，"
                            f"需精炼到约 {t_syl} 音节（勿超 {t_syl + 1} 音节），可把修饰语顺滑移给同组未锁定兄弟句"
                        )
                elif direction == "expand":
                    action_note = (
                        f"偏短嘴动无声({c.get('measured_ms')}ms < {c.get('base_ms')}ms)，"
                        f"必须用自然完整的口语表达扩展至约 {t_syl} 音节（不少于 {max(4, t_syl - 1)} 音节）："
                        "同组多条可从超长兄弟句顺滑承接子句；若为单句或原英文含口语停顿/省略（如 Uh/……），"
                        "请结合前后句语境补全完整谓语与宾语、去掉干瘪省略号，确保忠实原意且不瞎编事实"
                    )
                elif direction == "coherence":
                    action_note = (
                        f"需消除跨句断层/省略号/边界重复词，保持约 {t_syl} 音节且与同组连贯成句"
                    )
                else:
                    action_note = (
                        f"时长已达标({c.get('measured_ms')}ms)，可随整句顺滑微调措辞（保持约 {t_syl} 音节）"
                    )
                g_cues_payload.append(
                    {
                        "id": cid,
                        "en": str(c.get("en_clean") or ""),
                        "zh_cur": zh_cur,
                        "locked": locked,
                        "direction": direction,
                        "target_syl": t_syl,
                        "task": action_note,
                    }
                )
            g_entry: dict[str, Any] = {
                "sentence_id": int(g["sentence_id"]),
                "cues": g_cues_payload,
            }
            prev_zh = str(g.get("prev_group_zh") or "").strip()
            next_zh = str(g.get("next_group_zh") or "").strip()
            if prev_zh:
                g_entry["prev_group_zh"] = prev_zh
            if next_zh:
                g_entry["next_group_zh"] = next_zh
            coh_issues = g.get("coherence_issues") or []
            if coh_issues:
                g_entry["coherence_issues"] = list(coh_issues)
            payload_groups.append(g_entry)

        prompt = f"""你是顶级中文视频配音整句组精修总监。以下每个 `sentence_id` 组都是**同一句完整英文**的连续子句。请以**整句组为单位**联合改写，一次性同时解决时长命中与整句连贯性：

相关术语表：
{term_block}

硬性要求：
1. **整句连贯优先**：同一组内所有 `cues` 连读起来必须是一句自然流畅、无翻译腔的中文，并与 `prev_group_zh`、`next_group_zh` 顺滑衔接。
   - {_ADJACENT_CUE_RULE}
   - {_GENERIC_CONCEPT_RULE}
2. **组内自由挪移措辞与术语强锁定**：在保持整句组内所有数字、英文缩写、核心事实和**上方术语表 100% 守恒**的前提下（标为 `[保留英文...]` 的领域词哪怕为了压缩音节也**绝不能**替换成中文词，例如绝不能把 `diagram` 改成“图表/示意图”），可在同一组的未锁定兄弟 `cues` 之间自然挪移从句/修饰语以贴合各自的 `target_syl`（常规 ±2 音节；`target_syl <= 3` 极短窗严格 `<= target_syl`）。
3. **锁定句绝对不动**：凡是 `"locked": true` 的条目，输出 `zh` 必须与 `zh_cur` **逐字完全一致**。
4. **严禁跨条断层与重复**：
   - **绝对禁止**在非末条末尾使用 `……` 或 `...` 充当跨条连接符（用自然逗号或干净断句）；
   - **绝对禁止**相邻同组条目在接缝处重复动词/情态词/连接词（如前条结尾“其实能……”下条又“能让 AI……”、前条“大概是”下条“是……”）；
   - 严禁加任何括号注释或瞎编原英文没有的事实。
5. 严格输出 JSON 数组 `[{{"id":1,"zh":"..."}}]`，覆盖所有输入组中的全部 `id`（含锁定条目原样输出），不要代码块或解释。

待精修整句组：
{json.dumps(payload_groups, ensure_ascii=False, indent=2)}"""

        eff_cfg = tier2_config
        call_kwargs = stage_call_kwargs(tier2_config, "batch_group_rewrite", len(all_cues))
        if low_risk:
            eff_cfg, call_kwargs = _resolve_low_risk_call_config(len(all_cues))
        try:
            raw = _call_llm_api(
                prompt,
                **({"system_prompt": tone_prompts.build_tier2_rewrite_system_prompt(tone)} if tone else {}),
                llm_config=eff_cfg,
                **call_kwargs,
                retry_on_timeout=(len(sub_groups) == 1),
                tracker=call_tracker,
                tier="tier2",
                stage="batch_group_rewrite",
                cue_count=len(all_cues),
            )
        except (ConfigError, LLMRequestRejectedError):
            abort.set()
            raise
        except Exception as exc:
            if len(sub_groups) > 1:
                mid = len(sub_groups) // 2
                left = _run_group_subbatch(sub_groups[:mid], call_tracker, leaf_errors, low_risk=low_risk)
                right = _run_group_subbatch(sub_groups[mid:], call_tracker, leaf_errors, low_risk=low_risk)
                return {**left, **right}
            leaf_errors.append(exc)
            return {}

        sub_out: dict[int, str] = {}
        expected_ids = {int(c["id"]) for c in all_cues}
        seen_ids: set[int] = set()
        try:
            obj = _parse_json_lenient(raw)
            arr = obj.get("cues") if isinstance(obj, dict) else obj
            if isinstance(arr, list):
                for it in arr:
                    if isinstance(it, dict) and "id" in it and (it.get("zh") or it.get("zh_new")):
                        cid = int(it["id"])
                        if cid not in expected_ids or cid in seen_ids:
                            return {}
                        seen_ids.add(cid)
                        if cid in locked_verbatim:
                            sub_out[cid] = locked_verbatim[cid]
                        else:
                            zh = _clean_spoken_zh(str(it.get("zh") or it.get("zh_new")))
                            if zh:
                                sub_out[cid] = zh
        except Exception:
            sub_out = {}

        if not sub_out and len(sub_groups) > 1:
            mid = len(sub_groups) // 2
            left = _run_group_subbatch(sub_groups[:mid], call_tracker, leaf_errors, low_risk=low_risk)
            right = _run_group_subbatch(sub_groups[mid:], call_tracker, leaf_errors, low_risk=low_risk)
            return {**left, **right}

        # Always guarantee locked cues remain verbatim if present in the parsed batch
        if sub_out:
            for cid, orig_zh in locked_verbatim.items():
                sub_out[cid] = orig_zh

        accepted: dict[int, str] = {}
        for group in sub_groups:
            group_cues = group.get("cues") or []
            ids = [int(c["id"]) for c in group_cues]
            if not all(cid in sub_out for cid in ids):
                continue
            en_list = [str(c.get("en_clean") or c.get("text_en") or "") for c in group_cues]
            zhs = [sub_out[cid] for cid in ids]
            ok, _ = check_group_coherence(en_list, zhs, glossary_data=eff_glossary_src)
            if not ok:
                continue
            boundary_en, boundary_zh = list(en_list), list(zhs)
            if group.get("prev_group_zh"):
                boundary_en.insert(0, str(group.get("prev_group_en") or ""))
                boundary_zh.insert(0, str(group["prev_group_zh"]))
            if group.get("next_group_zh"):
                boundary_en.append(str(group.get("next_group_en") or ""))
                boundary_zh.append(str(group["next_group_zh"]))
            if check_adjacent_cue_coherence(boundary_en, boundary_zh)[0]:
                accepted.update(zip(ids, zhs))
        return accepted

    def _run_batch(
        item: tuple[list[dict[str, Any]], bool],
    ) -> tuple[dict[int, str], list[dict[str, Any]], Exception | None]:
        batch, low_risk = item
        call_tracker = LLMCallTracker() if tracker is not None else None
        leaf_errors: list[Exception] = []
        try:
            result = _run_group_subbatch(batch, call_tracker, leaf_errors, low_risk=low_risk)
            error = leaf_errors[-1] if leaf_errors else None
        except (ConfigError, LLMRequestRejectedError) as exc:
            abort.set()
            result, error = {}, exc
        return result, call_tracker.calls if call_tracker is not None else [], error

    cap = max_cues_per_batch if max_cues_per_batch is not None else params.max_cues_per_batch
    low_risk_groups = [g for g in flagged_groups if not _is_high_risk_group(g)]
    high_risk_groups = [g for g in flagged_groups if _is_high_risk_group(g)]
    work_items: list[tuple[list[dict[str, Any]], bool]] = []
    if low_risk_groups:
        work_items.extend((b, True) for b in _pack_groups_for_tier2(low_risk_groups, cap))
    if high_risk_groups:
        work_items.extend((b, False) for b in _pack_groups_for_tier2(high_risk_groups, cap))

    merged: dict[int, str] = {}
    fatal_error: Exception | None = None
    executor = (
        ThreadPoolExecutor(max_workers=min(concurrency, len(work_items)))
        if concurrency > 1 and len(work_items) > 1
        else None
    )
    batch_results = executor.map(_run_batch, work_items) if executor is not None else map(_run_batch, work_items)
    try:
        for result, calls, error in batch_results:
            if tracker is not None:
                tracker.calls.extend(calls)
            if isinstance(error, (ConfigError, LLMRequestRejectedError)):
                if fatal_error is None:
                    fatal_error = error
            if error is not None:
                last_leaf_err = error
            merged.update(result)
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
    if fatal_error is not None:
        raise fatal_error

    # Simultaneous candidates in different groups/batches must not introduce
    # a new collision that neither group's original neighbor context contained.
    flattened = [(group, c) for group in flagged_groups for c in (group.get("cues") or [])]
    rejected_ids: set[int] = set()
    for (left_group, left), (right_group, right) in zip(flattened, flattened[1:]):
        if left_group is right_group:
            continue
        if int(right["id"]) != int(left["id"]) + 1:
            continue
        en_pair = [str(c.get("en_clean") or c.get("text_en") or "") for c in (left, right)]
        zh_pair = [merged.get(int(c["id"]), str(c.get("zh_current") or c.get("zh_initial") or "")) for c in (left, right)]
        if not check_adjacent_cue_coherence(en_pair, zh_pair)[0]:
            rejected_ids.update(int(c["id"]) for g in (left_group, right_group) for c in g.get("cues") or [])
    input_ids = [int(c["id"]) for _, c in flattened]
    merged = {cid: merged[cid] for cid in input_ids if cid in merged and cid not in rejected_ids}

    if not merged and last_leaf_err is not None:
        raise last_leaf_err
    return merged


def rewrite_cue_for_timing(
    *,
    text_en: str,
    zh_initial: str,
    target_syllables: int,
    glossary: dict[str, str],
    glossary_data: dict[str, Any] | None = None,
    direction: str = "shorten",
    prev_zh: str = "",
    next_zh: str = "",
    tracker: LLMCallTracker | None = None,
    fallback_config: LLMConfig | None = None,
    tone: ToneCardConfig | None = None,
) -> str:
    """Free Bilibili Index-Homura-9B fallback for single-cue bidirectional syllable rewriting."""
    if direction not in ("shorten", "expand"):
        raise ValueError(f"Unsupported rewrite direction: {direction!r}")

    eff_glossary_src: dict[str, Any] = glossary_data if glossary_data is not None else glossary
    projected = project_glossary_for_text(text_en, eff_glossary_src, include_proposed=False)
    term_block = (
        "必须严格遵守的术语（不可替换或加括号解释）：\n" + _format_glossary_lines(projected) + "\n"
        if projected.get("glossary")
        else ""
    )

    ctx_lines: list[str] = []
    if prev_zh and prev_zh.strip():
        ctx_lines.append(f"紧邻前句（仅作语境衔接，严禁重复其末尾词）：{prev_zh.strip()}")
    if next_zh and next_zh.strip():
        ctx_lines.append(f"紧邻后句（仅作语境衔接，严禁末尾用“……”连接且严禁重复其开头动词/情态词）：{next_zh.strip()}")
    ctx_block = ("\n".join(ctx_lines) + "\n") if ctx_lines else ""

    nums = extract_numbers_and_codes(text_en)
    num_hint = f"必须保留关键数字：{', '.join(nums)}。" if nums else ""

    if direction == "shorten":
        if target_syllables <= 3:
            short_rule = (
                f"极短时间窗：总字数必须严格不超过 {target_syllables} 个汉字/音节（1个汉字算1音节，"
                f"如 `Let's dive in.` 译为“开始。”或“走起。”），严禁加“咱们/这就/吧”等语气凑字。"
            )
        else:
            short_rule = (
                f"严格控制总音节数在约 {target_syllables} 个音节左右（1个汉字算1音节），语句要凝练顺口、"
                "不能删掉核心事实和关键术语；英文习语必须按中文习惯意译（如 `dive in` 译为“正式开始”而非“冲进去”）。"
            )
        prompt = f"""请将以下英文翻译并精炼为自然顺口的中文配音稿，用于视频音画同步配音。
{short_rule}{num_hint}
不要加任何括号注释、不要解释、不要用“……”结尾，直接输出最终中文配音句子。
{term_block}{ctx_block}
原英文：{text_en}
参考完整译文：{zh_initial}"""
    else:
        prompt = f"""以下中文配音稿过于简短，容易出现“嘴动无声”。请严格对照英文原句与前后文，将其自然补全为约 {target_syllables} 个音节（1个汉字算1音节，不少于 {max(4, target_syllables - 1)} 个音节）的中文口语配音稿。
严格要求：
1. **忠实于英文原句与前后语境**：还原原句隐含的主语、谓语、宾语及修饰语（若原英文有口语停顿如 `Uh` 或半句省略，可结合紧邻前后句自然说完），**严禁编造新事实或堆砌无意义水词**。
2. 保留所有关键数字、英文缩写和指定术语。{num_hint}
3. 不要加括号注释或解释，不要用“……”结尾，直接输出最终中文配音句子。
{term_block}{ctx_block}
原英文：{text_en}
当前偏短译文：{zh_initial}"""

    prompt += f"\n{_ADJACENT_CUE_RULE}\n{_GENERIC_CONCEPT_RULE}"
    cfg = fallback_config if fallback_config is not None else LLMConfig(model=HOMURA_MODEL)
    raw = _call_llm_api(
        prompt,
                **({"system_prompt": tone_prompts.build_single_rewrite_system_prompt(tone)} if tone else {}),
        llm_config=cfg,
        **stage_call_kwargs(cfg, "timing_fallback"),
        tier="tier2-free" if _is_index_endpoint(cfg.base_url) else "fallback",
        tracker=tracker,
        stage=f"homura_{direction}",
        cue_count=1,
    )
    if tone is not None:
        parsed = _parse_json_lenient(raw)
        if not isinstance(parsed, dict) or not isinstance(parsed.get("zh"), str):
            raise ValueError("Timing rewriter must return a JSON object with zh")
        return _clean_spoken_zh(parsed["zh"])
    first_line = next((ln.strip() for ln in raw.splitlines() if ln.strip()), raw.strip())
    return _clean_spoken_zh(first_line)
