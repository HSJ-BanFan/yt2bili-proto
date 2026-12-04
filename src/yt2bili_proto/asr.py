"""Dual-engine word-level ASR (Parakeet-TDT ONNX + faster-whisper), hybrid soft-VAD seam governance, acoustic edge tightening, and global DP cue segmentation."""

from __future__ import annotations

import os
import re
import threading
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np

from .utils import read_json, write_json

ASR_SCHEMA_V = 2
VAD_PROFILE = "soft_seam_v1"

_ASR_CACHE_LOCK = threading.Lock()
_PARAKEET_CACHE: dict[tuple[str, str], Any] = {}
_SILERO_VAD_CACHE: dict[str, Any] = {}
_WHISPER_CACHE: dict[tuple[str, str, str, int], Any] = {}

_STRONG_END_RE = re.compile(r"[.?!。？！…]+[\"')\]”’]*$")
_HARD_TERMINAL_RE = re.compile(r"[?!？！…]+[\"')\]”’]*$")
_CLAUSE_END_RE = re.compile(r"[,;:，；：]+[\"')\]”’]*$")
_PUNCT_STRIP_CHARS = ".,!?;:\"'()[]{}“”‘’…-"

_CONJUNCTIONS = {
    "and",
    "but",
    "so",
    "because",
    "where",
    "when",
    "while",
    "although",
    "however",
    "then",
}
_DANGLING_TAIL_WORDS = {
    "the",
    "a",
    "an",
    "to",
    "of",
    "in",
    "on",
    "into",
    "for",
    "with",
    "by",
    "at",
    "from",
    "how",
    "that",
    "which",
    "who",
    "and",
    "or",
    "but",
    "my",
    "your",
    "our",
    "their",
    "his",
    "her",
    "its",
    "this",
    "these",
    "those",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "have",
    "has",
    "had",
    "will",
    "would",
    "can",
    "could",
    "should",
    "very",
    "really",
}
_CLAUSE_CONTINUERS = {"that", "which", "who", "whom", "whose", "where"}
_VAD_LOWERCASE_OK = {
    "a",
    "an",
    "the",
    "in",
    "on",
    "at",
    "to",
    "of",
    "for",
    "with",
    "by",
    "from",
    "and",
    "but",
    "or",
    "so",
    "that",
    "which",
    "because",
    "when",
    "while",
    "where",
    "then",
    "even",
    "into",
    "it",
    "it's",
    "this",
    "these",
    "those",
    "there",
    "there's",
    "we",
    "you",
    "they",
    "he",
    "she",
    "is",
    "are",
    "was",
    "were",
    "can",
    "will",
    "either",
}
# 25 European languages natively supported by NVIDIA Parakeet-TDT-0.6B-v3
_PARAKEET_V3_LANGS = {
    "en",
    "de",
    "fr",
    "es",
    "it",
    "pt",
    "nl",
    "pl",
    "ru",
    "uk",
    "cs",
    "sk",
    "bg",
    "hr",
    "da",
    "et",
    "fi",
    "el",
    "hu",
    "lv",
    "lt",
    "mt",
    "ro",
    "sl",
    "sv",
}

# --- v0.4 Hybrid Seam Governance & Hard Protected Syntactic Span Tables ---

_PROTECTED_ABBREVS = {
    "mr.",
    "mrs.",
    "ms.",
    "dr.",
    "prof.",
    "sr.",
    "jr.",
    "vs.",
    "etc.",
    "eg.",
    "ie.",
    "e.g.",
    "i.e.",
    "u.s.",
    "u.s.a.",
    "u.k.",
    "inc.",
    "ltd.",
    "corp.",
    "dept.",
    "fig.",
    "no.",
    "st.",
    "ave.",
    "approx.",
    "est.",
    "jan.",
    "feb.",
    "mar.",
    "apr.",
    "jun.",
    "jul.",
    "aug.",
    "sep.",
    "sept.",
    "oct.",
    "nov.",
    "dec.",
    "a.m.",
    "p.m.",
    "ph.d.",
}
_DECIMAL_RE = re.compile(r"^[+-]?\d+\.\d+\.?$")
_VERSION_RE = re.compile(r"^v?\d+(?:\.\d+)+\.?$", re.IGNORECASE)
_MULTI_DOT_ABBREV_RE = re.compile(r"^(?:[A-Za-z]\.){2,}$")
_SINGLE_INITIAL_RE = re.compile(r"^[A-Z]\.$")
_FILENAME_EXT_RE = re.compile(
    r"^[\w\-]+\.(?:md|py|ts|tsx|js|jsx|mjs|cjs|json|yaml|yml|toml|txt|csv|html|css|scss|sh|bat|ps1|wav|mp3|mp4|mkv|png|jpg|jpeg|webp|svg|pdf|go|rs|java|cpp|c|h|rb|php|sql|xml|env|lock|log|com|org|net|io|dev|ai|app)\.?$",
    re.IGNORECASE,
)

# Right-side continuation tokens for forced-edge / soft-dip fake '.' downgrade (condition a)
_RIGHT_CONTINUATION_WORDS = {
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "can",
    "could",
    "will",
    "would",
    "should",
    "shall",
    "may",
    "might",
    "must",
    "has",
    "have",
    "had",
    "do",
    "does",
    "did",
    "form",
    "forms",
    "formed",
    "give",
    "gives",
    "make",
    "makes",
    "take",
    "takes",
    "get",
    "gets",
    "go",
    "goes",
    "come",
    "comes",
    "use",
    "uses",
    "run",
    "runs",
    "work",
    "works",
    "help",
    "helps",
    "need",
    "needs",
    "want",
    "wants",
    "mean",
    "means",
    "show",
    "shows",
    "tell",
    "tells",
    "keep",
    "keeps",
    "turn",
    "turns",
    "let",
    "lets",
    "put",
    "puts",
    "set",
    "sets",
    "look",
    "looks",
    "seem",
    "seems",
    "feel",
    "feels",
    "become",
    "becomes",
    "start",
    "starts",
    "stop",
    "stops",
    "try",
    "tries",
    "that",
    "which",
    "who",
    "whom",
    "whose",
    "where",
    "than",
    "as",
    "to",
    "of",
    "in",
    "on",
    "at",
    "for",
    "with",
    "by",
    "from",
    "into",
    "onto",
    "out",
    "up",
    "down",
    "off",
    "over",
    "under",
    "about",
    "through",
    "between",
    "against",
    "without",
    "within",
    "across",
    "around",
    "along",
    "and",
    "or",
    "but",
    "nor",
    "yet",
    "either",
    "too",
    "though",
    "anymore",
}

# Strict function-word incomplete clause tails (condition b)
_STRICT_INCOMPLETE_TAILS = _DANGLING_TAIL_WORDS | {
    "about",
    "around",
    "between",
    "through",
    "without",
    "within",
    "over",
    "under",
    "before",
    "after",
    "during",
    "until",
    "since",
    "shall",
    "may",
    "might",
    "must",
    "do",
    "does",
    "did",
    "going",
    "gonna",
    "wanna",
    "gotta",
    "trying",
    "some",
    "any",
    "each",
    "every",
    "another",
    "such",
    "nor",
    "whether",
    "if",
    "because",
    "while",
    "when",
    "where",
}

_SUBORDINATORS = {
    "that",
    "which",
    "who",
    "whom",
    "whose",
    "if",
    "whether",
    "when",
    "while",
    "where",
    "because",
    "although",
    "though",
    "unless",
    "until",
    "since",
    "before",
    "after",
    "once",
}

_NEW_SENTENCE_DISCOURSE_STARTERS = {
    "so",
    "now",
    "next",
    "okay",
    "ok",
    "alright",
    "well",
    "actually",
    "basically",
    "anyway",
    "anyways",
    "first",
    "second",
    "third",
    "finally",
    "however",
    "meanwhile",
    "instead",
    "otherwise",
    "therefore",
    "here",
    "there",
    "look",
    "wait",
    "hey",
    "hi",
    "hello",
    "thanks",
    "thank",
    "welcome",
}

_DETERMINERS_POSSESSIVES = {
    "the",
    "a",
    "an",
    "this",
    "these",
    "those",
    "my",
    "your",
    "our",
    "their",
    "his",
    "her",
    "its",
    "each",
    "every",
    "another",
    "some",
    "any",
    "no",
    "such",
}

_AUX_MODAL_TO = {
    "can",
    "could",
    "will",
    "would",
    "should",
    "shall",
    "may",
    "might",
    "must",
    "can't",
    "cannot",
    "couldn't",
    "won't",
    "wouldn't",
    "shouldn't",
    "mustn't",
    "don't",
    "doesn't",
    "didn't",
    "isn't",
    "aren't",
    "wasn't",
    "weren't",
    "haven't",
    "hasn't",
    "hadn't",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "have",
    "has",
    "had",
    "do",
    "does",
    "did",
    "to",
    "gonna",
    "wanna",
    "gotta",
    "let's",
    "i'm",
    "you're",
    "we're",
    "they're",
    "it's",
    "that's",
    "there's",
    "he's",
    "she's",
    "i'll",
    "you'll",
    "we'll",
    "they'll",
    "i've",
    "you've",
    "we've",
    "they've",
    "i'd",
    "you'd",
    "we'd",
    "they'd",
}

_SEAM_REPEAT_AUX = {
    "can",
    "could",
    "will",
    "would",
    "should",
    "is",
    "are",
    "was",
    "were",
    "have",
    "has",
    "had",
    "do",
    "does",
    "did",
    "to",
}

_TO_INFINITIVE_LEADS = {
    "going",
    "want",
    "wants",
    "wanted",
    "need",
    "needs",
    "needed",
    "try",
    "tries",
    "trying",
    "tried",
    "used",
    "able",
    "about",
    "supposed",
    "likely",
    "ready",
    "willing",
    "have",
    "has",
    "had",
    "ought",
}

_MID_AUX_ADVERBS = {
    "always",
    "never",
    "really",
    "actually",
    "just",
    "probably",
    "definitely",
    "basically",
    "already",
    "still",
    "also",
    "even",
    "not",
    "often",
    "usually",
    "quickly",
    "easily",
    "simply",
    "literally",
}

_PROPER_NOUNS = {
    "i",
    "i'm",
    "i've",
    "i'll",
    "i'd",
    "claude",
    "anthropic",
    "openai",
    "chatgpt",
    "google",
    "gemini",
    "codex",
    "cursor",
    "copilot",
    "github",
    "gitlab",
    "youtube",
    "bilibili",
    "vercel",
    "nextjs",
    "react",
    "typescript",
    "javascript",
    "python",
    "rust",
    "golang",
    "docker",
    "kubernetes",
    "linux",
    "windows",
    "macos",
    "apple",
    "microsoft",
    "amazon",
    "aws",
    "meta",
    "nvidia",
    "matt",
    "pocock",
    "obsidian",
    "notion",
    "linear",
    "figma",
    "slack",
    "discord",
    "telegram",
    "english",
    "chinese",
    "japanese",
    "spanish",
    "french",
    "german",
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
    "january",
    "february",
    "march",
    "april",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
    "america",
    "china",
    "europe",
    "london",
    "tokyo",
    "california",
}

# Bare non-participle base verbs that are ungrammatical right after is/are/was/were/be/been/being
# (deliberately excludes adjectives/identical irregular participles like open, complete, cut, put, set, read, run, split, hit, let, fit, shut, cost, cast, spread)
_BARE_PASSIVE_VERBS = {
    "film",
    "record",
    "edit",
    "build",
    "create",
    "save",
    "load",
    "write",
    "call",
    "send",
    "merge",
    "sync",
    "render",
    "export",
    "install",
    "deploy",
    "design",
    "check",
    "parse",
    "store",
    "show",
    "use",
    "make",
    "take",
    "give",
    "find",
    "keep",
    "move",
    "add",
    "update",
    "delete",
    "change",
    "start",
    "stop",
    "finish",
    "define",
    "describe",
    "generate",
    "format",
    "translate",
    "transcribe",
    "publish",
    "upload",
    "download",
    "compile",
    "execute",
    "trigger",
    "pass",
    "return",
    "assign",
    "apply",
    "connect",
    "attach",
    "inject",
    "wrap",
    "strip",
    "trim",
    "slice",
    "bake",
    "pack",
    "fix",
    "solve",
    "handle",
    "catch",
    "throw",
    "print",
    "watch",
    "play",
    "hear",
    "see",
    "ask",
    "tell",
    "say",
    "think",
    "know",
    "feel",
    "break",
    "speak",
    "choose",
    "prove",
    "teach",
    "bring",
    "buy",
    "hold",
    "leave",
    "lose",
    "pay",
    "sell",
    "spend",
    "win",
    "grow",
    "draw",
    "drive",
    "eat",
    "fall",
    "fly",
    "forget",
    "forgive",
    "freeze",
    "hide",
    "ride",
    "ring",
    "rise",
    "shake",
    "sing",
    "sink",
    "steal",
    "swear",
    "swim",
    "tear",
    "wake",
    "wear",
}

_TINY_VALID_FUNCTION_WORDS = {
    "a",
    "i",
    "to",
    "in",
    "on",
    "of",
    "is",
    "at",
    "by",
    "or",
    "as",
    "so",
    "we",
    "he",
    "it",
    "be",
    "do",
    "go",
    "no",
    "up",
    "if",
    "my",
    "an",
    "us",
    "me",
    "am",
}

_NUMBER_WORDS = {
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
    "hundred",
    "thousand",
    "million",
    "billion",
    "dozen",
    "couple",
    "half",
    "quarter",
    "first",
    "second",
    "third",
    "fourth",
    "fifth",
}
_NUMERIC_TOKEN_RE = re.compile(r"^[+-]?\$?\d[\d,]*(?:\.\d+)?[%kKmMbBxX]?(?:-\d[\d,]*)?$")

_NUM_PREPS_QUANTIFIERS = {
    "about",
    "around",
    "like",
    "roughly",
    "approximately",
    "nearly",
    "almost",
    "over",
    "under",
    "above",
    "below",
    "at",
    "least",
    "most",
    "only",
    "just",
    "another",
    "every",
    "each",
    "all",
    "last",
    "next",
    "past",
    "first",
    "top",
    "for",
    "of",
    "in",
    "by",
    "to",
    "than",
    "plus",
    "minus",
    "between",
    "up",
    "down",
    "maybe",
    "probably",
    "say",
    "roughly",
    "maybe",
    "takes",
    "take",
    "spent",
    "spend",
    "got",
    "has",
    "have",
    "with",
    "within",
}

_CLAUSE_BREAK_STARTERS = {
    "and",
    "or",
    "but",
    "so",
    "because",
    "if",
    "when",
    "while",
    "where",
    "although",
    "though",
    "however",
    "then",
    "unless",
    "until",
}

_NUMBER_NON_UNIT_FOLLOWERS = _CLAUSE_BREAK_STARTERS | {
    "which",
    "that",
    "who",
    "is",
    "are",
    "was",
    "were",
    "will",
    "would",
    "can",
    "could",
    "should",
    "has",
    "have",
    "had",
    "i",
    "we",
    "you",
    "they",
    "he",
    "she",
    "it",
}

# Build phrasal verb + particle lookup table (base + inflected forms -> particles)
def _build_phrasal_verb_pairs() -> frozenset[tuple[str, str]]:
    specs: list[tuple[tuple[str, ...], tuple[str, ...]]] = [
        (("bail", "bails", "bailed", "bailing"), ("out",)),
        (("set", "sets", "setting"), ("up", "out", "off", "down", "back")),
        (("figure", "figures", "figured", "figuring"), ("out",)),
        (("walk", "walks", "walked", "walking"), ("through", "away", "back", "in", "out")),
        (("break", "breaks", "broke", "broken", "breaking"), ("down", "out", "up", "into", "off")),
        (("look", "looks", "looked", "looking"), ("back", "up", "into", "out", "over", "through", "at", "for")),
        (("end", "ends", "ended", "ending"), ("up",)),
        (("wind", "winds", "wound", "winding"), ("up", "down")),
        (("start", "starts", "started", "starting"), ("out", "up", "over", "off")),
        (("point", "points", "pointed", "pointing"), ("out", "to")),
        (("check", "checks", "checked", "checking"), ("out", "in", "up", "on")),
        (("lay", "lays", "laid", "laying"), ("out", "down", "off")),
        (("link", "links", "linked", "linking"), ("up", "to", "into")),
        (("clean", "cleans", "cleaned", "cleaning"), ("up", "out")),
        (("split", "splits", "splitting"), ("up", "out", "off", "into")),
        (("go", "goes", "went", "gone", "going"), ("through", "back", "deep", "wide", "on", "out", "in", "into", "over", "up", "down", "off", "ahead", "away")),
        (("dive", "dives", "dove", "dived", "diving"), ("in", "into", "deep")),
        (("get", "gets", "got", "gotten", "getting"), ("cracking", "started", "done", "rid", "back", "in", "into", "out", "up", "down", "over", "through", "off", "on", "away", "along", "around")),
        (("work", "works", "worked", "working"), ("out", "through", "on", "up", "around", "with")),
        (("sort", "sorts", "sorted", "sorting"), ("out",)),
        (("turn", "turns", "turned", "turning"), ("into", "on", "off", "out", "up", "down", "around", "over")),
        (("move", "moves", "moved", "moving"), ("on", "out", "in", "up", "down", "over", "back", "forward", "away")),
        (("carry", "carries", "carried", "carrying"), ("on", "out", "over")),
        (("come", "comes", "came", "coming"), ("up", "out", "in", "back", "down", "over", "across", "from", "into", "off", "on")),
        (("bring", "brings", "brought", "bringing"), ("up", "in", "out", "back", "down", "over", "about")),
        (("pick", "picks", "picked", "picking"), ("up", "out", "on")),
        (("put", "puts", "putting"), ("in", "out", "up", "down", "off", "on", "together", "away", "back")),
        (("take", "takes", "took", "taken", "taking"), ("on", "in", "out", "up", "off", "over", "away", "back", "down")),
        (("run", "runs", "ran", "running"), ("through", "out", "into", "up", "down", "over", "away")),
        (("build", "builds", "built", "building"), ("out", "up", "on", "into")),
        (("pull", "pulls", "pulled", "pulling"), ("out", "in", "up", "down", "off", "back", "over", "together")),
        (("push", "pushes", "pushed", "pushing"), ("back", "out", "up", "through", "forward")),
        (("cut", "cuts", "cutting"), ("out", "off", "down", "back", "up", "in")),
        (("paste", "pastes", "pasted", "pasting"), ("in", "into")),
        (("show", "shows", "showed", "shown", "showing"), ("off", "up")),
        (("spin", "spins", "spun", "spinning"), ("up", "out", "off")),
        (("wire", "wires", "wired", "wiring"), ("up", "in", "into")),
        (("hook", "hooks", "hooked", "hooking"), ("up", "in", "into")),
        (("stand", "stands", "stood", "standing"), ("up", "out", "by")),
        (("open", "opens", "opened", "opening"), ("up",)),
        (("shut", "shuts", "shutting"), ("down", "off", "up")),
        (("slow", "slows", "slowed", "slowing"), ("down",)),
        (("speed", "speeds", "sped", "speeding"), ("up",)),
        (("scale", "scales", "scaled", "scaling"), ("up", "down", "out")),
        (("ramp", "ramps", "ramped", "ramping"), ("up", "down")),
        (("wrap", "wraps", "wrapped", "wrapping"), ("up",)),
        (("catch", "catches", "caught", "catching"), ("up", "on", "out")),
        (("fill", "fills", "filled", "filling"), ("in", "out", "up")),
        (("hand", "hands", "handed", "handing"), ("off", "over", "out", "in")),
        (("pass", "passes", "passed", "passing"), ("in", "into", "out", "through", "on", "over", "down")),
        (("plug", "plugs", "plugged", "plugging"), ("in", "into")),
        (("log", "logs", "logged", "logging"), ("in", "out", "on", "off")),
        (("sign", "signs", "signed", "signing"), ("in", "out", "up", "off")),
        (("opt", "opts", "opted", "opting"), ("in", "out")),
        (("drop", "drops", "dropped", "dropping"), ("in", "out", "off", "down")),
        (("swap", "swaps", "swapped", "swapping"), ("out", "in")),
        (("call", "calls", "called", "calling"), ("out", "up", "in", "back", "off")),
        (("reach", "reaches", "reached", "reaching"), ("out",)),
        (("try", "tries", "tried", "trying"), ("out", "on")),
        (("test", "tests", "tested", "testing"), ("out",)),
        (("roll", "rolls", "rolled", "rolling"), ("out", "back", "over", "up")),
        (("ship", "ships", "shipped", "shipping"), ("out",)),
        (("zoom", "zooms", "zoomed", "zooming"), ("in", "out")),
        (("drill", "drills", "drilled", "drilling"), ("down", "into")),
        (("narrow", "narrows", "narrowed", "narrowing"), ("down",)),
        (("boil", "boils", "boiled", "boiling"), ("down",)),
        (("lock", "locks", "locked", "locking"), ("in", "down", "out")),
        (("dial", "dials", "dialed", "dialing"), ("in", "back", "up")),
        (("kick", "kicks", "kicked", "kickin", "kicking"), ("off", "out", "in")),
        (("pay", "pays", "paid", "paying"), ("off", "back", "out")),
        (("trade", "trades", "traded", "trading"), ("off", "in")),
        (("back", "backs", "backed", "backing"), ("up", "off", "out", "down")),
        (("follow", "follows", "followed", "following"), ("up", "through")),
        (("step", "steps", "stepped", "stepping"), ("through", "back", "up", "in", "out", "down")),
        (("read", "reads", "reading"), ("through", "out", "up")),
        (("think", "thinks", "thought", "thinking"), ("through", "about", "over", "up")),
        (("play", "plays", "played", "playing"), ("around", "out", "back")),
        (("mess", "messes", "messed", "messing"), ("up", "around", "with")),
        (("stick", "sticks", "stuck", "sticking"), ("around", "with", "to", "out")),
        (("hang", "hangs", "hung", "hanging"), ("on", "out", "up")),
        (("hold", "holds", "held", "holding"), ("on", "up", "back", "off", "out")),
        (("keep", "keeps", "kept", "keeping"), ("on", "up", "out", "in", "track")),
        (("give", "gives", "gave", "given", "giving"), ("up", "in", "out", "away", "back")),
        (("find", "finds", "found", "finding"), ("out",)),
        (("make", "makes", "made", "making"), ("up", "out", "sure", "sense")),
        (("throw", "throws", "threw", "thrown", "throwing"), ("away", "out", "in", "up")),
        (("leave", "leaves", "left", "leaving"), ("out", "off", "behind")),
        (("write", "writes", "wrote", "written", "writing"), ("down", "up", "out")),
        (("type", "types", "typed", "typing"), ("in", "out")),
        (("copy", "copies", "copied", "copying"), ("over", "in", "out")),
        (("save", "saves", "saved", "saving"), ("up",)),
        (("use", "uses", "used", "using"), ("up",)),
        (("burn", "burns", "burned", "burnt", "burning"), ("through", "out", "down")),
        (("dig", "digs", "dug", "digging"), ("in", "into", "up")),
        (("jump", "jumps", "jumped", "jumping"), ("in", "into", "out", "over", "back")),
        (("tap", "taps", "tapped", "tapping"), ("into",)),
        (("lean", "leans", "leaned", "leaning"), ("into", "on")),
        (("feed", "feeds", "fed", "feeding"), ("into", "in", "back")),
        (("blow", "blows", "blew", "blown", "blowing"), ("up", "out", "away")),
        (("screw", "screws", "screwed", "screwing"), ("up",)),
        (("level", "levels", "leveled", "leveling"), ("up",)),
        (("line", "lines", "lined", "lining"), ("up",)),
        (("pair", "pairs", "paired", "pairing"), ("up",)),
        (("sync", "syncs", "synced", "syncing"), ("up",)),
        (("team", "teams", "teamed", "teaming"), ("up",)),
        (("focus", "focuses", "focused", "focusing"), ("on",)),
        (("rely", "relies", "relied", "relying"), ("on",)),
        (("depend", "depends", "depended", "depending"), ("on",)),
        (("count", "counts", "counted", "counting"), ("on",)),
        (("based",), ("on",)),
        (("deal", "deals", "dealt", "dealing"), ("with",)),
        (("talk", "talks", "talked", "talking"), ("about", "through")),
        (("listen", "listens", "listened", "listening"), ("to",)),
        (("care", "cares", "cared", "caring"), ("about",)),
        (("worry", "worries", "worried", "worrying"), ("about",)),
    ]
    pairs: set[tuple[str, str]] = set()
    for verbs, parts in specs:
        for v in verbs:
            for p in parts:
                pairs.add((v, p))
    return frozenset(pairs)


_PHRASAL_VERB_PAIRS: frozenset[tuple[str, str]] = _build_phrasal_verb_pairs()

_PROTECTED_COMPOUND_BIGRAMS: frozenset[tuple[str, str]] = frozenset(
    {
        ("out", "of"),
        ("kind", "of"),
        ("sort", "of"),
        ("lot", "of"),
        ("lots", "of"),
        ("instead", "of"),
        ("because", "of"),
        ("at", "least"),
        ("at", "most"),
        ("at", "all"),
        ("in", "order"),
        ("as", "well"),
        ("such", "as"),
        ("more", "than"),
        ("less", "than"),
        ("rather", "than"),
        ("each", "other"),
        ("right", "now"),
        ("no", "longer"),
        ("for", "example"),
        ("in", "fact"),
    }
)

# Sentence-group continuation connectors after a period (only true subordinate/relative/predicate continuers;
# excludes new-sentence starters like 'In other words', 'And there we go', 'But actually', 'On the other hand')
_GROUP_CONTINUATION_STARTERS = {
    "which",
    "that",
    "who",
    "whom",
    "whose",
    "because",
    "although",
    "though",
    "while",
    "whereas",
    "unless",
    "until",
    "than",
    "either",
    "to",
    "of",
    "for",
    "with",
    "into",
    "out",
    "is",
    "are",
    "was",
    "were",
    "can",
    "could",
    "will",
    "would",
    "should",
    "has",
    "have",
    "had",
}


def _norm_token(word: str) -> str:
    """Normalize a word token for case/punctuation-insensitive matching."""
    return (word or "").strip().strip(_PUNCT_STRIP_CHARS).lower()


def _is_number_token(tok: str) -> bool:
    """Return True for numeric literals (560, 25,000, 3.5, 30%) or common English number words."""
    if not tok:
        return False
    return tok in _NUMBER_WORDS or bool(_NUMERIC_TOKEN_RE.fullmatch(tok))


def _is_protected_period_token(word: str) -> bool:
    """Return True if a token's dot(s) belong to a decimal, abbreviation, filename, version, or ellipsis."""
    w = (word or "").strip()
    if not w:
        return True
    core = w.strip("\"'()[]{}“”‘’")
    if not core:
        return True
    if core.endswith(".."):
        return True
    if core.lower() in _PROTECTED_ABBREVS:
        return True
    if _DECIMAL_RE.fullmatch(core) or _VERSION_RE.fullmatch(core):
        return True
    if _MULTI_DOT_ABBREV_RE.fullmatch(core) or _SINGLE_INITIAL_RE.fullmatch(core):
        return True
    if _FILENAME_EXT_RE.fullmatch(core):
        return True
    return False


def _is_trusted_strong_end(word_dict: dict[str, Any], next_word_dict: dict[str, Any] | None = None) -> bool:
    """Return True iff word_dict carries a trusted sentence-ending punctuation mark."""
    flags = word_dict.get("edge_flags") or ()
    if "revocable_punct" in flags:
        return False
    w = str(word_dict.get("word") or "").strip()
    if not w or not _STRONG_END_RE.search(w):
        return False
    # Hard terminal marks (? ! …) are always trusted unless explicitly flagged revocable
    if _HARD_TERMINAL_RE.search(w):
        return True
    # Protect mid-sentence abbreviations / decimals / filenames (e.g. "Dr.", "U.S.", "3.5", "glossary.md")
    if _is_protected_period_token(w):
        if next_word_dict is not None:
            nxt_w = str(next_word_dict.get("word") or "").strip()
            if nxt_w and nxt_w[0].islower():
                return False
            if _norm_token(nxt_w) in _RIGHT_CONTINUATION_WORDS:
                return False
        # Pure filename or decimal without trailing sentence period doesn't match _STRONG_END_RE anyway;
        # known title abbrevs like Dr./Mr./e.g./i.e. are never sentence ends.
        core_low = w.strip("\"'()[]{}“”‘’").lower()
        if core_low in {"mr.", "mrs.", "ms.", "dr.", "prof.", "vs.", "e.g.", "i.e.", "eg.", "ie.", "fig.", "no.", "st.", "approx."}:
            return False
    return True


def _append_edge_flag(word_dict: dict[str, Any], flag: str) -> None:
    flags = word_dict.setdefault("edge_flags", [])
    if flag not in flags:
        flags.append(flag)


def _should_keep_capitalized(word: str, seen_proper_mid: set[str] | None = None) -> bool:
    """Protect pronoun 'I', acronyms, mixed-case brand/tech terms, and proper nouns from lowercasing."""
    core = (word or "").strip("\"'()[]{}“”‘’.,!?;:")
    if not core:
        return True
    low = core.lower()
    if low in _PROPER_NOUNS:
        return True
    if seen_proper_mid and low in seen_proper_mid:
        return True
    # Protect all-caps acronyms (AI, API, LLM, PR, VAD) and CamelCase/mixed-case terms (GitHub, TypeScript, iOS)
    if len(core) >= 2 and any(ch.isupper() for ch in core[1:]):
        return True
    # Single uppercase letter other than 'A' (e.g. 'I', 'X', 'C')
    if len(core) == 1 and core != "A":
        return True
    return False


def _lowercase_if_safe(word: str, seen_proper_mid: set[str] | None = None) -> str:
    """Lowercase the leading capital letter of a spurious continuation word unless protected."""
    if not word or not word[0].isupper():
        return word
    if _should_keep_capitalized(word, seen_proper_mid):
        return word
    return word[0].lower() + word[1:]


def _is_unclosed_subject_np(left_words: list[dict[str, Any]]) -> bool:
    """Detect stranded subject noun phrases like '...that a clip' or '...that these definitions'."""
    if len(left_words) < 2:
        return False
    w1 = _norm_token(left_words[-1]["word"])
    w2 = _norm_token(left_words[-2]["word"])
    if not w1 or w2 not in _DETERMINERS_POSSESSIVES:
        return False
    if len(left_words) >= 3 and _norm_token(left_words[-3]["word"]) in _SUBORDINATORS:
        return True
    if w1 in {"clip", "definitions", "definition", "options", "option"}:
        return True
    return False


def _read_wav_16k_f32(wav_16k: Path) -> tuple[np.ndarray, int]:
    """Read 16kHz PCM WAV via stdlib wave into contiguous float32 mono waveform and duration_ms."""
    with wave.open(str(wav_16k), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        nframes = wf.getnframes()
        sw = wf.getsampwidth()
        if sr != 16000:
            raise ValueError(f"Expected 16kHz WAV for ASR, got {nch}ch @ {sr}Hz")
        if sw != 2:
            raise ValueError(f"Expected 16-bit PCM WAV for ASR, got {sw * 8}-bit")
        raw_pcm = wf.readframes(nframes)
    pcm = np.frombuffer(raw_pcm, dtype=np.int16).astype(np.float32) / 32768.0
    if nch > 1:
        pcm = pcm.reshape(-1, nch).mean(axis=1)
    audio_f32 = np.ascontiguousarray(pcm, dtype=np.float32)
    dur_ms = int(round(nframes * 1000.0 / max(1, sr)))
    return audio_f32, dur_ms


def _tokens_to_words(
    tokens: list[str],
    timestamps: list[float],
    logprobs: list[float] | None,
    *,
    seg_start_s: float,
    seg_end_ms: int,
    asr_segment_id: int,
) -> list[dict[str, Any]]:
    """Merge SentencePiece subword tokens into whole words with exact ms timestamps, prob, and provenance."""
    if not tokens or len(tokens) != len(timestamps):
        return []
    seg_words: list[dict[str, Any]] = []
    pending_space = True
    for idx, (tok, rel_ts) in enumerate(zip(tokens, timestamps)):
        if not tok:
            continue
        abs_ms = int(round((seg_start_s + float(rel_ts)) * 1000))
        starts_new = pending_space or tok[0].isspace() or tok[0] == "\u2581"
        piece = tok.lstrip(" \u2581")
        if not piece:
            pending_space = True
            continue
        pending_space = tok[-1].isspace() or tok[-1] == "\u2581"
        lp_val = float(logprobs[idx]) if (logprobs is not None and idx < len(logprobs)) else None
        if not seg_words or starts_new:
            seg_words.append(
                {
                    "word": piece,
                    "start_ms": abs_ms,
                    "last_tok_ms": abs_ms,
                    "logprobs": [lp_val] if lp_val is not None else [],
                }
            )
        else:
            seg_words[-1]["word"] += piece
            seg_words[-1]["last_tok_ms"] = abs_ms
            if lp_val is not None:
                seg_words[-1]["logprobs"].append(lp_val)

    out_words: list[dict[str, Any]] = []
    for idx, sw in enumerate(seg_words):
        if idx + 1 < len(seg_words):
            nxt_start = seg_words[idx + 1]["start_ms"]
            # Cap single word trailing span to 240ms past its last subword token
            # so inter-word pauses inside a VAD chunk stay visible to the DP segmenter.
            est_end = min(nxt_start, max(sw["start_ms"] + 60, sw["last_tok_ms"] + 240))
        else:
            est_end = min(seg_end_ms, max(sw["start_ms"] + 80, sw["last_tok_ms"] + 320))
        lps = sw["logprobs"]
        if lps:
            prob = round(float(np.clip(np.exp(float(np.mean(lps))), 0.0, 1.0)), 3)
        else:
            prob = 1.0
        out_words.append(
            {
                "word": sw["word"],
                "start_ms": sw["start_ms"],
                "end_ms": max(sw["start_ms"] + 40, est_end),
                "prob": prob,
                "asr_segment_id": asr_segment_id,
                "edge_flags": [],
            }
        )
    return out_words


def _segment_speech_soft_vad(
    audio_f32: np.ndarray,
    vad: Any,
    *,
    sample_rate: int = 16000,
    threshold: float = 0.5,
    neg_threshold: float = 0.35,
    min_speech_duration_ms: int = 250,
    max_speech_duration_s: float = 20.0,
    dip_window_min_s: float = 17.5,
    dip_window_max_s: float = 20.0,
    natural_silence_ms: int = 160,
    speech_pad_ms: int = 30,
) -> list[dict[str, Any]]:
    """Hybrid Silero VAD + 10ms RMS soft-dip segmenter with explicit seam cut provenance.

    Avoids onnx-asr's mechanical mid-word chopping by:
    1) Merging raw Silero blobs across silences < natural_silence_ms into true continuous runs.
    2) For any run > ~19.94s, searching [17.5s, 20.0s] for the deepest energy + VAD trough
       (tagged 'soft_dip' if a genuine dip/pause exists, else 'forced_edge').
    """
    n_samples = int(len(audio_f32))
    hop_vad = 512 if sample_rate == 16000 else 256
    ctx_vad = 64 if sample_rate == 16000 else 32
    if n_samples < hop_vad + ctx_vad:
        return []

    wf_2d = np.ascontiguousarray(audio_f32[None, :], dtype=np.float32)
    probs_list = [float(p[0]) for p in vad._encode(wf_2d, sample_rate, hop_vad, ctx_vad)]
    if not probs_list:
        return []
    probs = np.asarray(probs_list, dtype=np.float32)
    raw_blobs = [
        (max(0, min(n_samples, int(s))), max(0, min(n_samples, int(e))))
        for s, e in vad._find_segments(probs, hop_vad, threshold=threshold, neg_threshold=neg_threshold)
        if e > s
    ]
    if not raw_blobs:
        return []

    # 10ms RMS energy curve smoothed over 40ms
    hop_10ms = max(1, sample_rate // 100)
    n_10ms = max(1, n_samples // hop_10ms)
    frames_10ms = audio_f32[: n_10ms * hop_10ms].reshape(n_10ms, hop_10ms)
    rms_db = 20.0 * np.log10(np.sqrt(np.mean(frames_10ms**2, axis=1)) + 1e-8)
    if n_10ms >= 4:
        smooth_db = np.convolve(rms_db, np.full(4, 0.25, dtype=np.float32), mode="same")
    else:
        smooth_db = rms_db

    # Stage A: Merge raw Silero blobs across short silences (< natural_silence_ms)
    min_sil_samples = int(natural_silence_ms * sample_rate // 1000)
    min_speech_samples = int(min_speech_duration_ms * sample_rate // 1000)
    runs: list[list[int]] = []
    for s, e in raw_blobs:
        if runs and (s - runs[-1][1]) < min_sil_samples:
            runs[-1][1] = max(runs[-1][1], e)
        else:
            runs.append([s, e])
    filtered_runs = [(s, e) for s, e in runs if (e - s) >= min_speech_samples]
    if not filtered_runs:
        filtered_runs = [(s, e) for s, e in runs if e > s]
    if not filtered_runs:
        return []

    # Stage B: Split runs > max_core_samples by searching [17.5s, 20.0s] for lowest energy/VAD trough
    pad_samples = int(speech_pad_ms * sample_rate // 1000)
    max_core_samples = max(int(5.0 * sample_rate), int(round(max_speech_duration_s * sample_rate)) - 2 * pad_samples)
    min_dip_samples = int(round(dip_window_min_s * sample_rate))
    max_dip_samples = min(
        max_core_samples,
        int(round(dip_window_max_s * sample_rate)) - 2 * pad_samples,
    )
    min_tail_samples = int(round(0.8 * sample_rate))

    core_segs: list[dict[str, Any]] = []
    for r_idx, (run_start, run_end) in enumerate(filtered_runs):
        cur = run_start
        left_reason = "start" if r_idx == 0 else "natural_silence"
        while (run_end - cur) > max_core_samples:
            win_s = cur + min_dip_samples
            win_e = min(cur + max_dip_samples, run_end - min_tail_samples)
            if win_e <= win_s:
                win_s = max(cur + int(14.0 * sample_rate), win_e - int(2.0 * sample_rate))
            f_s = max(0, min(n_10ms - 1, win_s // hop_10ms))
            f_e = max(f_s + 1, min(n_10ms, win_e // hop_10ms + 1))

            # Reference speech energy in current run window
            ref_s = max(0, min(n_10ms - 1, cur // hop_10ms))
            ref_e = max(ref_s + 1, min(n_10ms, (cur + max_core_samples) // hop_10ms))
            ref_p75 = float(np.percentile(smooth_db[ref_s:ref_e], 75))

            cand_frames = np.arange(f_s, f_e, dtype=np.int64)
            cand_samps = cand_frames * hop_10ms
            vad_idx = np.clip(cand_samps // hop_vad, 0, len(probs) - 1)
            cand_p = probs[vad_idx]
            cand_db = smooth_db[cand_frames]

            db_norm = np.clip((cand_db - (ref_p75 - 28.0)) / 28.0, 0.0, 1.0)
            frame_score = 0.62 * db_norm + 0.38 * cand_p
            if len(frame_score) >= 3:
                trough_score = np.convolve(frame_score, np.array([0.25, 0.5, 0.25], dtype=np.float32), mode="same")
            else:
                trough_score = frame_score

            best_local = int(np.argmin(trough_score))
            best_f = int(cand_frames[best_local])
            best_db = float(cand_db[best_local])
            best_p = float(cand_p[best_local])
            cut_sample = max(cur + hop_10ms, min(run_end - hop_10ms, best_f * hop_10ms))

            is_soft_dip = (
                (best_p < 0.35 and best_db <= max(-34.0, ref_p75 - 10.0))
                or (best_db <= max(-38.0, ref_p75 - 15.0))
            )
            reason = "soft_dip" if is_soft_dip else "forced_edge"
            core_segs.append(
                {
                    "core_start": cur,
                    "core_end": cut_sample,
                    "cut_reason": reason,
                    "left_cut_reason": left_reason,
                }
            )
            cur = cut_sample
            left_reason = reason

        if run_end > cur:
            core_segs.append(
                {
                    "core_start": cur,
                    "core_end": run_end,
                    "cut_reason": "natural_silence",
                    "left_cut_reason": left_reason,
                }
            )

    if not core_segs:
        return []
    core_segs[-1]["cut_reason"] = "eof"

    # Stage C: Apply 30ms padding and convert to segment metadata
    out: list[dict[str, Any]] = []
    for k, seg in enumerate(core_segs):
        s_samp = max(0, seg["core_start"] - pad_samples)
        e_samp = min(n_samples, seg["core_end"] + pad_samples)
        if e_samp <= s_samp:
            continue
        out.append(
            {
                "asr_segment_id": len(out),
                "start_samp": s_samp,
                "end_samp": e_samp,
                "start_ms": int(round(s_samp * 1000.0 / sample_rate)),
                "end_ms": int(round(e_samp * 1000.0 / sample_rate)),
                "core_start_ms": int(round(seg["core_start"] * 1000.0 / sample_rate)),
                "core_end_ms": int(round(seg["core_end"] * 1000.0 / sample_rate)),
                "cut_reason": seg["cut_reason"],
                "left_cut_reason": seg["left_cut_reason"],
            }
        )
    if out:
        out[-1]["cut_reason"] = "eof"
    return out


def _dedup_overlap_seam(
    left_words: list[dict[str, Any]],
    right_words: list[dict[str, Any]],
    prev_seg_end_ms: int,
    next_seg_start_ms: int,
    *,
    overlap_margin_ms: int = 80,
    max_word_delta_ms: int = 180,
) -> int:
    """Delete duplicated words at same-audio overlap seams ONLY when tokens match AND timestamps overlap.

    Never deletes distinct-timestamp emphatic repeats (e.g. 'really' @ 19700ms + 'really' @ 20050ms).
    Returns number of duplicate words removed from right_words.
    """
    if not left_words or not right_words:
        return 0
    if prev_seg_end_ms < next_seg_start_ms - overlap_margin_ms:
        return 0

    max_k = min(3, len(left_words), len(right_words))
    for k in range(max_k, 0, -1):
        left_slice = left_words[-k:]
        right_slice = right_words[:k]
        matched = True
        for lw, rw in zip(left_slice, right_slice):
            lt = _norm_token(lw["word"])
            rt = _norm_token(rw["word"])
            if not lt or lt != rt:
                matched = False
                break
            # Require timestamps to fall in the same overlapping audio span (<= 180ms apart)
            if abs(int(rw["start_ms"]) - int(lw["start_ms"])) > max_word_delta_ms:
                matched = False
                break
            if int(lw["end_ms"]) < next_seg_start_ms - max_word_delta_ms:
                matched = False
                break
            if int(rw["start_ms"]) > prev_seg_end_ms + max_word_delta_ms:
                matched = False
                break
        if matched:
            last_lw = left_words[-1]
            last_rw = right_slice[-1]
            # If the right duplicate didn't have a trailing period while the forced-edge left word did,
            # remove the spurious edge period on left_words[-1] too.
            if (
                last_lw["word"].endswith(".")
                and not last_rw["word"].endswith(".")
                and not _is_protected_period_token(last_lw["word"])
            ):
                last_lw["word"] = last_lw["word"][:-1]
                _append_edge_flag(last_lw, "revocable_punct")
            last_lw["end_ms"] = max(int(last_lw["end_ms"]), int(last_rw["end_ms"]))
            _append_edge_flag(last_lw, "overlap_dedup")
            del right_words[:k]
            return k
    return 0


def _downgrade_forced_edge_punct(
    left_words: list[dict[str, Any]],
    right_words: list[dict[str, Any]],
    *,
    cut_reason: str,
    seen_proper_mid: set[str] | None = None,
    max_gap_ms: int = 280,
) -> bool:
    """Precision-first downgrade of fake trailing '.' on forced_edge/soft_dip seams.

    Protects decimals (3.5), abbreviations (U.S., Dr., etc.), filenames (glossary.md), ellipses (...),
    and genuine sentence boundaries. Tags downgraded left word with 'revocable_punct' and lowercases
    spurious capitalized continuation words (protecting 'I', acronyms, and proper nouns).
    """
    if cut_reason not in ("forced_edge", "soft_dip"):
        return False
    if not left_words or not right_words:
        return False

    lw = left_words[-1]
    rw = right_words[0]
    gap_ms = max(0, int(rw["start_ms"]) - int(lw["end_ms"]))
    if gap_ms >= max_gap_ms:
        return False

    lw_raw = str(lw.get("word") or "").strip()
    rw_raw = str(rw.get("word") or "").strip()
    if not lw_raw.endswith(".") or not rw_raw:
        return False
    if _is_protected_period_token(lw_raw):
        return False

    left_bare = _norm_token(lw_raw)
    right_bare = _norm_token(rw_raw)

    cond_a = rw_raw[0].islower() or (right_bare in _RIGHT_CONTINUATION_WORDS)
    cond_b = (left_bare in _STRICT_INCOMPLETE_TAILS) or (
        _is_unclosed_subject_np(left_words) and right_bare not in _NEW_SENTENCE_DISCOURSE_STARTERS
    )

    if not (cond_a or cond_b):
        return False

    lw["word"] = lw_raw[:-1]
    _append_edge_flag(lw, "revocable_punct")

    # Lowercase spurious capitalized continuation word while protecting I, acronyms, and proper nouns
    if rw_raw[0].isupper():
        new_rw = _lowercase_if_safe(rw_raw, seen_proper_mid)
        if new_rw != rw_raw:
            rw["word"] = new_rw
    return True


def _is_broken_lexical_seam(
    left_words: list[dict[str, Any]],
    right_words: list[dict[str, Any]],
    seg_meta_left: dict[str, Any],
    seg_meta_right: dict[str, Any],
) -> tuple[bool, str]:
    """Return (True, reason) ONLY for forced_edge/soft_dip seams still showing a broken lexical/grammatical seam."""
    if seg_meta_left.get("cut_reason") not in ("forced_edge", "soft_dip"):
        return False, ""
    if not left_words or not right_words:
        return False, ""

    lw = left_words[-1]
    rw = right_words[0]
    gap_ms = max(0, int(rw["start_ms"]) - int(lw["end_ms"]))
    if gap_ms >= 280:
        return False, ""

    lw_bare = _norm_token(lw["word"])
    rw_bare = _norm_token(rw["word"])

    # T1: Truncated <80ms edge word or single-char non-word fragment
    lw_dur = int(lw["end_ms"]) - int(lw["start_ms"])
    lw_avail = int(seg_meta_left["end_ms"]) - int(lw["start_ms"])
    rw_dur = int(rw["end_ms"]) - int(rw["start_ms"])
    if (len(lw_bare) == 1 and lw_bare not in {"a", "i"}) or (len(rw_bare) == 1 and rw_bare not in {"a", "i"}):
        return True, "single_char_fragment"
    if (lw_dur < 80 or lw_avail < 80) and lw_bare not in _TINY_VALID_FUNCTION_WORDS:
        return True, f"truncated_left:{lw_bare}"
    if rw_dur < 80 and rw_bare not in _TINY_VALID_FUNCTION_WORDS:
        return True, f"truncated_right:{rw_bare}"

    # T2: Copula/passive 'is/are/was/were/be/been/being' + bare non-participle verb straddling seam (e.g. 'clip | is film')
    window = left_words[-2:] + right_words[:2]
    for a_w, b_w in zip(window, window[1:]):
        a_tok = _norm_token(a_w["word"])
        b_tok = _norm_token(b_w["word"])
        if a_tok in {"is", "are", "was", "were", "be", "been", "being"} and b_tok in _BARE_PASSIVE_VERBS:
            return True, f"bare_passive:{a_tok}_{b_tok}"

    # T3: Repeated modal/auxiliary stutter across seam (e.g. 'options can be | can give')
    left_tail_toks = {_norm_token(w["word"]) for w in left_words[-3:]}
    right_head_toks = {_norm_token(w["word"]) for w in right_words[:2]}
    shared_aux = (left_tail_toks & right_head_toks) & _SEAM_REPEAT_AUX
    if shared_aux:
        return True, f"repeated_aux:{sorted(shared_aux)[0]}"
    if "revocable_punct" in (lw.get("edge_flags") or ()) and (
        lw_bare in {"be", "is", "are", "was", "were", "can", "will", "have", "has", "to"}
        or float(lw.get("prob", 1.0)) < 0.78
        or float(rw.get("prob", 1.0)) < 0.78
    ):
        return True, f"revocable_incomplete:{lw_bare}"

    # T4: Very low confidence edge token at forced/soft cut
    if float(lw.get("prob", 1.0)) < 0.60 or float(rw.get("prob", 1.0)) < 0.60:
        return True, "low_edge_prob"

    return False, ""


def _find_left_anchor(
    left_words: list[dict[str, Any]],
    re_words: list[dict[str, Any]],
    seam_ms: int,
) -> tuple[int, int] | None:
    """Find best clean anchor (left_idx, re_idx) strictly before the broken seam tail."""
    if len(left_words) < 2 or len(re_words) < 3:
        return None
    min_li = max(0, len(left_words) - 10)
    max_li = len(left_words) - 2  # leave at least 1 left edge word inside splice zone

    # Pass 1: 2-word bigram anchor closest to seam (strongest)
    for li in range(max_li, max(min_li, 1) - 1, -1):
        t_prev = _norm_token(left_words[li - 1]["word"])
        t_cur = _norm_token(left_words[li]["word"])
        if not t_prev or not t_cur:
            continue
        ts_cur = int(left_words[li]["start_ms"])
        best_ri: int | None = None
        best_dt = 10**9
        for ri in range(1, len(re_words) - 1):
            if _norm_token(re_words[ri - 1]["word"]) == t_prev and _norm_token(re_words[ri]["word"]) == t_cur:
                dt = abs(int(re_words[ri]["start_ms"]) - ts_cur)
                if dt <= 350 and dt < best_dt:
                    best_dt = dt
                    best_ri = ri
        if best_ri is not None:
            return li, best_ri

    # Pass 2: 1-word anchor with tight timestamp match before seam
    for li in range(max_li, min_li - 1, -1):
        t_cur = _norm_token(left_words[li]["word"])
        ts_cur = int(left_words[li]["start_ms"])
        if not t_cur or ts_cur > seam_ms - 180:
            continue
        best_ri = None
        best_dt = 10**9
        for ri in range(0, len(re_words) - 1):
            if _norm_token(re_words[ri]["word"]) == t_cur:
                dt = abs(int(re_words[ri]["start_ms"]) - ts_cur)
                if dt <= 250 and dt < best_dt:
                    best_dt = dt
                    best_ri = ri
        if best_ri is not None:
            return li, best_ri
    return None


def _find_right_anchor(
    right_words: list[dict[str, Any]],
    re_words: list[dict[str, Any]],
    seam_ms: int,
    min_ri: int,
) -> tuple[int, int] | None:
    """Find best clean anchor (right_idx, re_idx) strictly after the broken seam head."""
    if len(right_words) < 2 or len(re_words) < 3:
        return None
    max_rj = min(len(right_words) - 1, 10)

    # Pass 1: 2-word bigram anchor closest to seam (strongest)
    for rj in range(1, max_rj):
        t_cur = _norm_token(right_words[rj]["word"])
        t_nxt = _norm_token(right_words[rj + 1]["word"])
        if not t_cur or not t_nxt:
            continue
        ts_cur = int(right_words[rj]["start_ms"])
        best_ri: int | None = None
        best_dt = 10**9
        for ri in range(max(min_ri + 1, 1), len(re_words) - 1):
            if _norm_token(re_words[ri]["word"]) == t_cur and _norm_token(re_words[ri + 1]["word"]) == t_nxt:
                dt = abs(int(re_words[ri]["start_ms"]) - ts_cur)
                if dt <= 350 and dt < best_dt:
                    best_dt = dt
                    best_ri = ri
        if best_ri is not None:
            return rj, best_ri

    # Pass 2: 1-word anchor with tight timestamp match after seam
    for rj in range(1, min(len(right_words), 10)):
        t_cur = _norm_token(right_words[rj]["word"])
        ts_cur = int(right_words[rj]["start_ms"])
        if not t_cur or ts_cur < seam_ms + 180:
            continue
        best_ri = None
        best_dt = 10**9
        for ri in range(min_ri + 1, len(re_words)):
            if _norm_token(re_words[ri]["word"]) == t_cur:
                dt = abs(int(re_words[ri]["start_ms"]) - ts_cur)
                if dt <= 250 and dt < best_dt:
                    best_dt = dt
                    best_ri = ri
        if best_ri is not None:
            return rj, best_ri
    return None


def _local_re_asr_seam(
    audio_f32: np.ndarray,
    m: Any,
    left_words: list[dict[str, Any]],
    right_words: list[dict[str, Any]],
    seg_meta_left: dict[str, Any],
    seg_meta_right: dict[str, Any],
    *,
    sample_rate: int = 16000,
    half_window_ms: int = 2500,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], bool]:
    """Re-transcribe a +-2.5s (~5s) slice around a broken seam (no VAD) and splice on clean anchors."""
    from onnx_asr.utils import pad_list

    n_samples = len(audio_f32)
    dur_ms = int(round(n_samples * 1000.0 / sample_rate))
    seam_ms = int(seg_meta_left.get("core_end_ms") or ((int(left_words[-1]["end_ms"]) + int(right_words[0]["start_ms"])) // 2))
    slice_start_ms = max(0, seam_ms - half_window_ms)
    slice_end_ms = min(dur_ms, seam_ms + half_window_ms)
    if slice_end_ms - slice_start_ms < 1500:
        return left_words, right_words, False

    s_samp = int(round(slice_start_ms * sample_rate / 1000.0))
    e_samp = min(n_samples, int(round(slice_end_ms * sample_rate / 1000.0)))
    slice_f32 = np.ascontiguousarray(audio_f32[s_samp:e_samp], dtype=np.float32)

    try:
        res = next(m.asr.recognize_batch(*pad_list([slice_f32]), need_logprobs="yes"))
    except Exception:
        return left_words, right_words, False

    re_words = _tokens_to_words(
        list(res.tokens or []),
        list(res.timestamps or []),
        list(res.logprobs) if res.logprobs is not None else None,
        seg_start_s=s_samp / float(sample_rate),
        seg_end_ms=slice_end_ms,
        asr_segment_id=int(seg_meta_left["asr_segment_id"]),
    )
    if len(re_words) < 4:
        return left_words, right_words, False

    left_anchor = _find_left_anchor(left_words, re_words, seam_ms)
    if left_anchor is None:
        return left_words, right_words, False
    li, ri_l = left_anchor

    right_anchor = _find_right_anchor(right_words, re_words, seam_ms, min_ri=ri_l)
    if right_anchor is None:
        return left_words, right_words, False
    rj, ri_r = right_anchor

    if ri_r <= ri_l + 1:
        # Empty replacement bridge only valid if orig_mid was purely a tiny 1-word duplicate
        orig_mid = left_words[li + 1 :] + right_words[:rj]
        if len(orig_mid) > 1:
            return left_words, right_words, False
        new_mid: list[dict[str, Any]] = []
    else:
        orig_mid = left_words[li + 1 :] + right_words[:rj]
        new_mid = re_words[ri_l + 1 : ri_r]

    # Sanity checks so a bad match can NEVER corrupt the transcript
    if len(orig_mid) > 16 or len(new_mid) > max(12, len(orig_mid) + 6):
        return left_words, right_words, False
    if len(orig_mid) >= 6 and len(new_mid) < max(2, int(len(orig_mid) * 0.5)):
        return left_words, right_words, False
    if new_mid:
        if int(new_mid[0]["start_ms"]) < int(left_words[li]["start_ms"]) - 80:
            return left_words, right_words, False
        if int(new_mid[-1]["end_ms"]) > int(right_words[rj]["end_ms"]) + 180:
            return left_words, right_words, False

    left_seg_id = int(seg_meta_left["asr_segment_id"])
    right_seg_id = int(seg_meta_right["asr_segment_id"])
    new_left_bridge: list[dict[str, Any]] = []
    new_right_bridge: list[dict[str, Any]] = []
    for w in new_mid:
        w_copy = dict(w)
        w_copy["edge_flags"] = list(w.get("edge_flags") or [])
        _append_edge_flag(w_copy, "local_re_asr")
        if int(w_copy["start_ms"]) < seam_ms:
            w_copy["asr_segment_id"] = left_seg_id
            new_left_bridge.append(w_copy)
        else:
            w_copy["asr_segment_id"] = right_seg_id
            new_right_bridge.append(w_copy)

    # Keep anchor punctuation/casing consistent if re_asr fixed a stray cap right at the anchor
    new_right_tail = [dict(w) for w in right_words[rj:]]
    if new_right_tail:
        re_anchor_w = str(re_words[ri_r]["word"])
        orig_anchor_w = str(new_right_tail[0]["word"])
        if _norm_token(re_anchor_w) == _norm_token(orig_anchor_w) and re_anchor_w[0].islower() and orig_anchor_w[0].isupper():
            new_right_tail[0]["word"] = re_anchor_w

    spliced_left = left_words[: li + 1] + new_left_bridge
    spliced_right = new_right_bridge + new_right_tail
    return spliced_left, spliced_right, True


def build_asr_initial_prompt(meta: dict[str, Any], chunk: dict[str, Any], glossary: dict[str, Any] | None = None) -> str:
    """Build a concise domain prompt for Whisper from video metadata + glossary terms."""
    parts: list[str] = []
    if meta.get("title"):
        parts.append(f"Video: {meta['title']}.")
    if chunk.get("title") and chunk["title"] != meta.get("title"):
        parts.append(f"Section: {chunk['title']}.")
    terms: list[str] = []
    if glossary and isinstance(glossary.get("glossary"), dict):
        terms.extend(list(glossary["glossary"].keys())[:25])
    else:
        for ch in (meta.get("chapters") or [])[:12]:
            t = ch.get("title", "").strip()
            if t:
                terms.append(t)
    if terms:
        parts.append("Terms: " + ", ".join(terms[:20]) + ".")
    prompt = " ".join(parts)
    return prompt[:600]


def _select_device(requested: str) -> tuple[str, str]:
    """Select fastest reliable CTranslate2 device; fallback safely to CPU int8."""
    if requested == "cpu":
        return "cpu", "int8"
    if requested in ("auto", "cuda"):
        try:
            import ctranslate2

            if ctranslate2.get_cuda_device_count() > 0:
                return "cuda", "int8_float16"
        except Exception:
            pass
    return "cpu", "int8"


def _normalize_whisper_lang(language: str | None) -> str | None:
    if not language or language.lower() == "auto":
        return None
    base = re.split(r"[-_]", language.strip().lower())[0]
    return base if len(base) in (2, 3) and base.isalpha() else None


def _build_ort_session_options() -> Any:
    """Build bounded ONNX Runtime SessionOptions (default 3 intra-op threads per benchmark knee)."""
    import onnxruntime as ort

    raw_threads = os.environ.get("YT2BILI_ASR_THREADS", "").strip()
    try:
        intra_threads = max(1, int(raw_threads)) if raw_threads else 3
    except ValueError:
        intra_threads = 3
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = intra_threads
    opts.inter_op_num_threads = 1
    return opts


def _get_silero_vad(name: str = "silero") -> Any:
    """Load and cache Silero VAD once per process (thread-safe)."""
    with _ASR_CACHE_LOCK:
        vad = _SILERO_VAD_CACHE.get(name)
        if vad is not None:
            return vad
        import onnx_asr

        vad = onnx_asr.load_vad(name, sess_options=_build_ort_session_options())
        _SILERO_VAD_CACHE[name] = vad
        return vad


def _get_parakeet_model(
    model_name: str = "nemo-parakeet-tdt-0.6b-v3",
    quantization: str = "int8",
) -> Any:
    """Load and cache Parakeet-TDT ONNX model once per process with enc_mel 80->128 guard (thread-safe)."""
    key = (model_name, quantization)
    with _ASR_CACHE_LOCK:
        m = _PARAKEET_CACHE.get(key)
        if m is not None:
            return m
        import onnx_asr
        from onnx_asr.preprocessors.numpy_preprocessor import NemoPreprocessorNumpy

        m = onnx_asr.load_model(
            model_name,
            quantization=quantization,
            sess_options=_build_ort_session_options(),
        )
        # Guard against empty cached config.json defaulting features_size to 80 when encoder requires 128
        enc_mel = m.asr._encoder.get_inputs()[0].shape[1]
        if isinstance(enc_mel, int) and enc_mel != m.asr.config.get("features_size", 80):
            m.asr.config["features_size"] = enc_mel
            m.asr._preprocessor = NemoPreprocessorNumpy(f"nemo{enc_mel}")
        _PARAKEET_CACHE[key] = m
        return m


def _get_whisper_model(
    model_size: str,
    device: str,
    compute_type: str,
    cpu_threads: int,
) -> Any:
    """Load and cache faster-whisper WhisperModel once per process (thread-safe)."""
    key = (model_size, device, compute_type, cpu_threads)
    with _ASR_CACHE_LOCK:
        model = _WHISPER_CACHE.get(key)
        if model is not None:
            return model
        from faster_whisper import WhisperModel

        model = WhisperModel(model_size, device=device, compute_type=compute_type, cpu_threads=cpu_threads)
        _WHISPER_CACHE[key] = model
        return model


def clear_asr_model_caches() -> None:
    """Release cached in-process ASR / VAD models."""
    with _ASR_CACHE_LOCK:
        _PARAKEET_CACHE.clear()
        _SILERO_VAD_CACHE.clear()
        _WHISPER_CACHE.clear()


def transcribe_chunk_parakeet(
    wav_16k: Path,
    out_json: Path,
    *,
    model_name: str = "nemo-parakeet-tdt-0.6b-v3",
    quantization: str = "int8",
    language: str | None = None,
) -> dict[str, Any]:
    """Run local ONNX NVIDIA Parakeet-TDT-0.6B-v3 + Hybrid Soft-Dip Silero VAD with seam governance."""
    cache_tag = f"{model_name}:{quantization}"
    if out_json.exists():
        cached = read_json(out_json)
        if (
            cached.get("provider") == "onnx-asr-parakeet"
            and cached.get("model_size") == cache_tag
            and cached.get("asr_schema_v") == ASR_SCHEMA_V
            and cached.get("vad_profile") == VAD_PROFILE
            and cached.get("words")
        ):
            return cached

    from onnx_asr.utils import pad_list

    t0 = time.time()
    audio_f32, dur_ms = _read_wav_16k_f32(wav_16k)
    vad = _get_silero_vad("silero")
    m = _get_parakeet_model(model_name=model_name, quantization=quantization)

    seg_plan = _segment_speech_soft_vad(audio_f32, vad, sample_rate=16000)

    # Batch-recognize speech segments (batch size 8 matches onnx-asr throughput ~6x RT)
    batch_size = 8
    raw_segments: list[dict[str, Any]] = []
    seg_word_lists: list[list[dict[str, Any]]] = []

    for b_start in range(0, len(seg_plan), batch_size):
        batch_meta = seg_plan[b_start : b_start + batch_size]
        slices = [audio_f32[sm["start_samp"] : sm["end_samp"]] for sm in batch_meta]
        results = list(m.asr.recognize_batch(*pad_list(slices), need_logprobs="yes"))
        for sm, res in zip(batch_meta, results, strict=True):
            seg_id = int(sm["asr_segment_id"])
            seg_text = (res.text or "").strip()
            raw_segments.append(
                {
                    "asr_segment_id": seg_id,
                    "start_ms": int(sm["start_ms"]),
                    "end_ms": int(sm["end_ms"]),
                    "core_start_ms": int(sm["core_start_ms"]),
                    "core_end_ms": int(sm["core_end_ms"]),
                    "cut_reason": str(sm["cut_reason"]),
                    "left_cut_reason": str(sm["left_cut_reason"]),
                    "text": seg_text,
                }
            )
            seg_words = _tokens_to_words(
                list(res.tokens or []),
                list(res.timestamps or []),
                list(res.logprobs) if res.logprobs is not None else None,
                seg_start_s=sm["start_samp"] / 16000.0,
                seg_end_ms=int(sm["end_ms"]),
                asr_segment_id=seg_id,
            )
            seg_word_lists.append(seg_words)

    # Collect mid-sentence capitalized proper nouns across this chunk to protect them from lowercasing
    seen_proper_mid: set[str] = set()
    for sw_list in seg_word_lists:
        for idx in range(1, len(sw_list)):
            w_str = str(sw_list[idx]["word"])
            prev_str = str(sw_list[idx - 1]["word"])
            if w_str and w_str[0].isupper() and not _STRONG_END_RE.search(prev_str):
                bare = _norm_token(w_str)
                if bare and bare not in _VAD_LOWERCASE_OK and bare != "a":
                    seen_proper_mid.add(bare)

    # Seam governance pass across consecutive non-empty segments:
    # (1) Overlap dedup -> (2) Forced-edge fake '.' downgrade -> (3) Targeted +-2.5s Re-ASR on broken seams -> (4) VAD cap fix
    overlap_dedup_count = 0
    revocable_punct_count = 0
    local_re_asr_count = 0
    max_re_asr_per_chunk = 6

    non_empty_indices = [idx for idx, wl in enumerate(seg_word_lists) if wl]
    for pos in range(len(non_empty_indices) - 1):
        s_left = non_empty_indices[pos]
        s_right = non_empty_indices[pos + 1]
        left_w = seg_word_lists[s_left]
        right_w = seg_word_lists[s_right]
        meta_left = raw_segments[s_left]
        meta_right = raw_segments[s_right]
        if not left_w or not right_w:
            continue

        # Step 1: Same-audio overlap word deduplication
        removed = _dedup_overlap_seam(
            left_w,
            right_w,
            prev_seg_end_ms=int(meta_left["end_ms"]),
            next_seg_start_ms=int(meta_right["start_ms"]),
        )
        overlap_dedup_count += removed
        if not right_w:
            continue

        # Step 2: Forced-edge / soft-dip fake trailing '.' downgrade
        if _downgrade_forced_edge_punct(
            left_w,
            right_w,
            cut_reason=str(meta_left["cut_reason"]),
            seen_proper_mid=seen_proper_mid,
        ):
            revocable_punct_count += 1

        # Step 3: Targeted 5s local Re-ASR ONLY on still-broken lexical/grammatical seams
        if local_re_asr_count < max_re_asr_per_chunk:
            broken, broken_reason = _is_broken_lexical_seam(left_w, right_w, meta_left, meta_right)
            if broken:
                new_left, new_right, applied = _local_re_asr_seam(
                    audio_f32,
                    m,
                    left_w,
                    right_w,
                    meta_left,
                    meta_right,
                    sample_rate=16000,
                )
                if applied:
                    seg_word_lists[s_left] = new_left
                    seg_word_lists[s_right] = new_right
                    left_w = new_left
                    right_w = new_right
                    meta_left["re_asr_applied"] = True
                    meta_left["re_asr_reason"] = broken_reason
                    local_re_asr_count += 1

        # Step 4: Fix accidental mid-sentence capitalization on non-strong VAD seams
        if left_w and right_w:
            prev_trusted_strong = _is_trusted_strong_end(left_w[-1], right_w[0])
            gap_ms = int(right_w[0]["start_ms"]) - int(left_w[-1]["end_ms"])
            if not prev_trusted_strong and gap_ms <= 700:
                first_w = str(right_w[0]["word"])
                bare = _norm_token(first_w)
                is_soft_or_forced = meta_left.get("cut_reason") in ("soft_dip", "forced_edge")
                if first_w and first_w[0].isupper() and (is_soft_or_forced or bare in _VAD_LOWERCASE_OK):
                    right_w[0]["word"] = _lowercase_if_safe(first_w, seen_proper_mid)

    # Flatten words and ensure strictly monotonic word boundaries
    words: list[dict[str, Any]] = []
    for wl in seg_word_lists:
        words.extend(wl)

    for idx in range(1, len(words)):
        if words[idx]["start_ms"] < words[idx - 1]["end_ms"]:
            mid = (words[idx]["start_ms"] + words[idx - 1]["end_ms"]) // 2
            words[idx - 1]["end_ms"] = max(words[idx - 1]["start_ms"] + 30, mid)
            words[idx]["start_ms"] = words[idx - 1]["end_ms"]
            if words[idx]["end_ms"] <= words[idx]["start_ms"]:
                words[idx]["end_ms"] = words[idx]["start_ms"] + 40

    elapsed_s = round(time.time() - t0, 2)
    cut_counts: dict[str, int] = {}
    for seg in raw_segments:
        cr = str(seg.get("cut_reason") or "unknown")
        cut_counts[cr] = cut_counts.get(cr, 0) + 1

    result = {
        "asr_schema_v": ASR_SCHEMA_V,
        "vad_profile": VAD_PROFILE,
        "provider": "onnx-asr-parakeet",
        "model_size": cache_tag,
        "detected_language": _normalize_whisper_lang(language) or "en",
        "language_probability": 1.0,
        "duration_ms": dur_ms,
        "device_used": "cpu",
        "compute_type": f"onnx-{quantization}",
        "elapsed_s": elapsed_s,
        "seam_stats": {
            "segment_count": len(raw_segments),
            "cut_reasons": cut_counts,
            "overlap_dedup_words": overlap_dedup_count,
            "revocable_punct_downgrades": revocable_punct_count,
            "local_re_asr_splices": local_re_asr_count,
        },
        "raw_segments": raw_segments,
        "words": words,
    }
    write_json(out_json, result)
    return result


def transcribe_chunk_whisper(
    wav_16k: Path,
    out_json: Path,
    *,
    model_size: str = "small",
    language: str | None = None,
    initial_prompt: str = "",
    device: str = "auto",
) -> dict[str, Any]:
    """Run local faster-whisper with VAD + word-level timestamps."""
    if out_json.exists():
        cached = read_json(out_json)
        if (
            cached.get("provider") == "faster-whisper"
            and cached.get("model_size") == model_size
            and cached.get("asr_schema_v") == ASR_SCHEMA_V
            and cached.get("words")
        ):
            return cached

    audio_f32, _ = _read_wav_16k_f32(wav_16k)

    dev, compute_type = _select_device(device)
    cpu_threads = max(2, min(8, (os.cpu_count() or 4) - 2))

    def _run_on(d: str, ct: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        t0 = time.time()
        model = _get_whisper_model(model_size, d, ct, cpu_threads)
        lang_arg = _normalize_whisper_lang(language)
        segments, info = model.transcribe(
            audio_f32,
            language=lang_arg,
            initial_prompt=initial_prompt or None,
            beam_size=5,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 300},
            word_timestamps=True,
            condition_on_previous_text=True,
        )
        words: list[dict[str, Any]] = []
        raw_segments: list[dict[str, Any]] = []
        for seg_idx, seg in enumerate(segments):
            s_seg_ms = int(round(seg.start * 1000))
            e_seg_ms = int(round(seg.end * 1000))
            raw_segments.append(
                {
                    "asr_segment_id": seg_idx,
                    "start_ms": s_seg_ms,
                    "end_ms": e_seg_ms,
                    "core_start_ms": s_seg_ms,
                    "core_end_ms": e_seg_ms,
                    "cut_reason": "natural_silence",
                    "left_cut_reason": "start" if seg_idx == 0 else "natural_silence",
                    "text": seg.text.strip(),
                }
            )
            if seg.words:
                for w in seg.words:
                    token = (w.word or "").strip()
                    if not token:
                        continue
                    s_ms = int(round(w.start * 1000))
                    e_ms = max(s_ms + 20, int(round(w.end * 1000)))
                    words.append(
                        {
                            "word": token,
                            "start_ms": s_ms,
                            "end_ms": e_ms,
                            "prob": round(float(getattr(w, "probability", 1.0)), 3),
                            "asr_segment_id": seg_idx,
                            "edge_flags": [],
                        }
                    )
        if raw_segments:
            raw_segments[-1]["cut_reason"] = "eof"
        meta_info = {
            "detected_language": getattr(info, "language", lang_arg or "en"),
            "language_probability": round(float(getattr(info, "language_probability", 1.0)), 3),
            "duration_ms": int(round(float(getattr(info, "duration", 0.0)) * 1000)),
            "device_used": d,
            "compute_type": ct,
            "elapsed_s": round(time.time() - t0, 2),
            "raw_segments": raw_segments,
        }
        return words, meta_info

    try:
        words, meta_info = _run_on(dev, compute_type)
    except Exception as exc:
        if dev == "cuda":
            with _ASR_CACHE_LOCK:
                _WHISPER_CACHE.pop((model_size, dev, compute_type, cpu_threads), None)
            words, meta_info = _run_on("cpu", "int8")
            meta_info["cuda_fallback_reason"] = str(exc)[:300]
        else:
            raise

    result = {
        "asr_schema_v": ASR_SCHEMA_V,
        "vad_profile": "whisper_silero_v1",
        "provider": "faster-whisper",
        "model_size": model_size,
        "initial_prompt": initial_prompt,
        **meta_info,
        "words": words,
    }
    write_json(out_json, result)
    return result


def transcribe_chunk_auto(
    wav_16k: Path,
    out_json: Path,
    *,
    engine: str = "auto",
    model_size: str = "turbo",
    language: str | None = None,
    initial_prompt: str = "",
    device: str = "auto",
) -> dict[str, Any]:
    """Dual-engine ASR router: Parakeet-TDT ONNX (fast, crisp TDT timestamps) for EN/EU, faster-whisper for CJK/other."""
    norm_lang = _normalize_whisper_lang(language)
    use_parakeet = engine == "parakeet" or (
        engine == "auto" and (norm_lang is None or norm_lang in _PARAKEET_V3_LANGS)
    )
    if use_parakeet:
        try:
            return transcribe_chunk_parakeet(wav_16k, out_json, language=norm_lang)
        except Exception as exc:
            if engine == "parakeet":
                raise
            # Graceful fallback to faster-whisper when auto-routing
            res = transcribe_chunk_whisper(
                wav_16k,
                out_json,
                model_size=model_size,
                language=language,
                initial_prompt=initial_prompt,
                device=device,
            )
            res["parakeet_fallback_reason"] = str(exc)[:300]
            write_json(out_json, res)
            return res

    return transcribe_chunk_whisper(
        wav_16k,
        out_json,
        model_size=model_size,
        language=language,
        initial_prompt=initial_prompt,
        device=device,
    )


def _join_words(words: list[dict[str, Any]]) -> str:
    text = " ".join(w["word"] for w in words)
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    # Fix space before thousands comma e.g. "25 ,000" -> "25,000"
    text = re.sub(r"(\d)\s+(,\d{3})\b", r"\1\2", text)
    return text.strip()


def _recompute_cue_windows(
    cues: list[dict[str, Any]],
    *,
    chunk_duration_ms: int,
    scenes: list[int],
    safe_guard_ms: int = 110,
    max_borrow_slack_ms: int = 450,
) -> list[dict[str, Any]]:
    def _has_scene_between(a_ms: int, b_ms: int) -> int | None:
        for sc in scenes:
            if a_ms < sc < b_ms:
                return sc
        return None

    for i, cue in enumerate(cues):
        cue["base_window_ms"] = max(250, cue["end_ms"] - cue["start_ms"])
        next_start = cues[i + 1]["start_ms"] if i + 1 < len(cues) else chunk_duration_ms
        gap_after = max(0, next_start - cue["end_ms"])
        scene_cut = _has_scene_between(cue["end_ms"], next_start)
        if scene_cut is not None:
            usable_gap = max(0, scene_cut - cue["end_ms"] - 80)
        else:
            usable_gap = max(0, gap_after - safe_guard_ms)
        borrow_ms = min(usable_gap, max_borrow_slack_ms)
        allowed_end = min(chunk_duration_ms, cue["end_ms"] + borrow_ms)
        cue["gap_after_ms"] = gap_after
        cue["borrow_slack_ms"] = borrow_ms
        cue["allowed_end_ms"] = allowed_end
        cue["allowed_window_ms"] = max(300, allowed_end - cue["start_ms"])
    return cues


def tighten_cue_acoustic_edges(
    cues: list[dict[str, Any]],
    wav_16k: Path | None,
    *,
    chunk_duration_ms: int,
    scene_cuts_ms: list[int] | None = None,
    safe_guard_ms: int = 110,
    max_borrow_slack_ms: int = 450,
) -> list[dict[str, Any]]:
    """Trim leading/trailing silence smear on each cue using 10ms RMS energy from audio_16k.wav."""
    if not cues or not wav_16k or not wav_16k.exists():
        return cues

    with wave.open(str(wav_16k), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if nch > 1:
        pcm = pcm.reshape(-1, nch).mean(axis=1)

    hop = max(1, sr // 100)  # 10ms frame
    n_frames = len(pcm) // hop
    if n_frames <= 0:
        return cues
    frames = pcm[: n_frames * hop].reshape(n_frames, hop)
    rms_db = 20.0 * np.log10(np.sqrt(np.mean(frames**2, axis=1)) + 1e-8)

    prev_end = 0
    for cue in cues:
        s_ms = int(cue["start_ms"])
        e_ms = int(cue["end_ms"])
        s_f = max(0, min(n_frames - 1, s_ms // 10))
        e_f = max(s_f + 1, min(n_frames, (e_ms + 9) // 10))
        seg = rms_db[s_f:e_f]
        if len(seg) < 10:
            prev_end = e_ms
            continue

        # Adaptive threshold: relative to speech energy in this cue, floored at -38 dBFS
        p85 = float(np.percentile(seg, 85))
        thresh = max(-38.0, min(-26.0, p85 - 24.0))
        active = np.where(seg > thresh)[0]
        if len(active) == 0:
            prev_end = e_ms
            continue

        lead_smear = int(active[0] * 10)
        trail_smear = int((len(seg) - 1 - active[-1]) * 10)
        new_s = s_ms
        new_e = e_ms

        if lead_smear >= 70:
            cand_s = s_ms + max(0, lead_smear - 35)
            if e_ms - cand_s >= 350:
                new_s = max(prev_end, cand_s)
        if trail_smear >= 120:
            cand_e = e_ms - max(0, trail_smear - 45)
            if cand_e - new_s >= 350:
                new_e = cand_e

        cue["acoustic_lead_trim_ms"] = new_s - s_ms
        cue["acoustic_trail_trim_ms"] = e_ms - new_e
        cue["start_ms"] = new_s
        cue["end_ms"] = new_e
        prev_end = new_e

    return _recompute_cue_windows(
        cues,
        chunk_duration_ms=chunk_duration_ms,
        scenes=sorted(scene_cuts_ms or []),
        safe_guard_ms=safe_guard_ms,
        max_borrow_slack_ms=max_borrow_slack_ms,
    )


def _build_protected_cuts(
    words: list[dict[str, Any]],
    *,
    raw_segments: list[dict[str, Any]] | None = None,
    scenes: list[int] | None = None,
) -> set[int]:
    """Build deterministic set of hard-forbidden DP split indices j in 1..len(words)-1.

    Protects:
    1) Phrasal verbs / verb + particle & fixed compound expressions (bail|out, set|up, figure|out, ...)
    2) Prep/quantifier + number & number + unit/noun (about|560, 560|lines, 25,000|line, 30|sessions, two|skills)
    3) Determiner / possessive + head noun (these|definitions, a|clip, the|agent, this|video, my|skills)
    4) Aux / modal / 'to' + verb & aux + mid-adverb + verb (can|be, can|give, is|filmed, to|build, going|to, won't|really)
    5) Subject NP + verb across a forced_edge/soft_dip seam when gap < 260ms
    """
    n = len(words)
    if n <= 1:
        return set()

    seg_cut_by_id: dict[int, str] = {}
    for idx, seg in enumerate(raw_segments or ()):
        sid = int(seg.get("asr_segment_id", idx))
        seg_cut_by_id[sid] = str(seg.get("cut_reason") or "")

    sorted_scenes = sorted(scenes or [])

    def _has_scene_between(a_ms: int, b_ms: int) -> bool:
        for sc in sorted_scenes:
            if a_ms < sc < b_ms:
                return True
        return False

    protected: set[int] = set()
    for j in range(1, n):
        prev_w = words[j - 1]
        next_w = words[j]
        gap = max(0, int(next_w["start_ms"]) - int(prev_w["end_ms"]))

        # Never protect across trusted sentence-ending punctuation or >= 1s silence
        if _is_trusted_strong_end(prev_w, next_w):
            continue
        if gap >= 1000:
            continue
        if gap >= 300 and _has_scene_between(int(prev_w["end_ms"]), int(next_w["start_ms"])):
            continue

        prev_str = str(prev_w.get("word") or "")
        next_str = str(next_w.get("word") or "")
        clause_end = bool(_CLAUSE_END_RE.search(prev_str))
        if clause_end and gap >= 350:
            continue

        prev_tok = _norm_token(prev_str)
        next_tok = _norm_token(next_str)
        if not prev_tok or not next_tok:
            continue

        # Rule P1: Phrasal verbs / verb + particle & tight compound expressions
        if not clause_end and gap < 450:
            if (prev_tok, next_tok) in _PHRASAL_VERB_PAIRS or (prev_tok, next_tok) in _PROTECTED_COMPOUND_BIGRAMS:
                protected.add(j)
                continue

        # Rule P2: Prep/quantifier + number & number + unit/noun
        if not clause_end and gap < 450:
            if prev_tok in _NUM_PREPS_QUANTIFIERS and _is_number_token(next_tok):
                protected.add(j)
                continue
            if _is_number_token(prev_tok) and next_tok not in _NUMBER_NON_UNIT_FOLLOWERS and gap < 350:
                protected.add(j)
                continue

        # Rule P3: Determiner / possessive + head noun
        if not clause_end and gap < 400 and prev_tok in _DETERMINERS_POSSESSIVES:
            protected.add(j)
            continue

        # Rule P4: Aux / modal / 'to' + verb (plus 'going|to', aux + mid-adverb, relative pronoun + aux)
        if not clause_end and gap < 350:
            if prev_tok in _AUX_MODAL_TO and next_tok not in _CLAUSE_BREAK_STARTERS:
                protected.add(j)
                continue
            if prev_tok in _TO_INFINITIVE_LEADS and next_tok == "to":
                protected.add(j)
                continue
            if prev_tok in {"which", "who", "whom", "whose"} and next_tok in _AUX_MODAL_TO and gap < 250:
                protected.add(j)
                continue
            if (
                j >= 2
                and prev_tok in _MID_AUX_ADVERBS
                and _norm_token(words[j - 2]["word"]) in _AUX_MODAL_TO
                and next_tok not in _CLAUSE_BREAK_STARTERS
                and gap < 250
            ):
                protected.add(j)
                continue

        # Rule P5: Subject NP + verb across forced_edge / soft_dip seam (or revocable_punct) when gap < 260ms
        prev_flags = prev_w.get("edge_flags") or ()
        prev_sid = prev_w.get("asr_segment_id")
        next_sid = next_w.get("asr_segment_id")
        seam_reason = ""
        if prev_sid is not None and next_sid is not None and prev_sid != next_sid:
            seam_reason = seg_cut_by_id.get(int(prev_sid), "")
        is_forced_seam = seam_reason in ("forced_edge", "soft_dip") or ("revocable_punct" in prev_flags)
        if is_forced_seam and gap < 260 and not clause_end:
            prev2_tok = _norm_token(words[j - 2]["word"]) if j >= 2 else ""
            if (
                "revocable_punct" in prev_flags
                or next_tok in _RIGHT_CONTINUATION_WORDS
                or (next_str and next_str[0].islower())
                or prev2_tok in _DETERMINERS_POSSESSIVES
            ):
                protected.add(j)
                continue

    return protected


def _assign_sentence_groups(
    cues: list[dict[str, Any]],
    *,
    scenes: list[int] | None = None,
    max_gap_ms: int = 600,
    max_group_dur_ms: int = 18000,
    max_group_size: int = 4,
) -> list[dict[str, Any]]:
    """Assign deterministic sentence_id, group_index, group_size, group_start_ms, group_end_ms, boundary_movable_after."""
    if not cues:
        return cues

    sorted_scenes = sorted(scenes or [])

    def _has_scene_between(a_ms: int, b_ms: int) -> bool:
        for sc in sorted_scenes:
            if a_ms < sc < b_ms:
                return True
        return False

    def _cue_has_trusted_terminal(cue: dict[str, Any], next_cue: dict[str, Any]) -> bool:
        c_words = cue.get("words") or []
        n_words = next_cue.get("words") or []
        if c_words:
            last_w = c_words[-1]
            first_next = n_words[0] if n_words else None
            return _is_trusted_strong_end(last_w, first_next)
        txt = str(cue.get("text_en") or "").strip()
        return bool(_STRONG_END_RE.search(txt))

    def _cue_ends_hard_terminal(cue: dict[str, Any]) -> bool:
        c_words = cue.get("words") or []
        if c_words:
            if "revocable_punct" in (c_words[-1].get("edge_flags") or ()):
                return False
            return bool(_HARD_TERMINAL_RE.search(str(c_words[-1].get("word") or "")))
        return bool(_HARD_TERMINAL_RE.search(str(cue.get("text_en") or "").strip()))

    groups: list[list[dict[str, Any]]] = [[cues[0]]]
    for nxt in cues[1:]:
        cur_grp = groups[-1]
        prev = cur_grp[-1]

        gap_ms = max(0, int(nxt["start_ms"]) - int(prev["end_ms"]))
        has_scene = _has_scene_between(int(prev["end_ms"]), int(nxt["start_ms"]))
        combined_dur = int(nxt["end_ms"]) - int(cur_grp[0]["start_ms"])

        nxt_text = str(nxt.get("text_en") or "").strip()
        nxt_first_word = (nxt.get("words") or [{}])[0].get("word") if nxt.get("words") else (nxt_text.split()[0] if nxt_text else "")
        nxt_first_str = str(nxt_first_word or "").strip()
        nxt_starts_lower = bool(nxt_first_str and nxt_first_str[0].islower())
        nxt_first_tok = _norm_token(nxt_first_str)

        prev_trusted_terminal = _cue_has_trusted_terminal(prev, nxt)
        prev_hard_terminal = _cue_ends_hard_terminal(prev)

        # Continue sentence group when prev lacks trusted terminal .!? OR next starts lowercase / subordinate continuer
        semantic_continue = (
            (not prev_trusted_terminal)
            or nxt_starts_lower
            or (not prev_hard_terminal and nxt_first_tok in _GROUP_CONTINUATION_STARTERS and gap_ms < 300)
        )

        can_group = (
            semantic_continue
            and gap_ms < max_gap_ms
            and not has_scene
            and combined_dur <= max_group_dur_ms
            and len(cur_grp) < max_group_size
        )
        if can_group:
            cur_grp.append(nxt)
        else:
            groups.append([nxt])

    for sid, grp in enumerate(groups, start=1):
        g_size = len(grp)
        g_start = int(grp[0]["start_ms"])
        g_end = int(grp[-1]["end_ms"])
        for g_idx, cue in enumerate(grp):
            cue["sentence_id"] = sid
            cue["group_index"] = g_idx
            cue["group_size"] = g_size
            cue["group_start_ms"] = g_start
            cue["group_end_ms"] = g_end
            if g_idx + 1 < g_size:
                nxt_cue = grp[g_idx + 1]
                gap_after = max(0, int(nxt_cue["start_ms"]) - int(cue["end_ms"]))
                cue["boundary_movable_after"] = bool(
                    gap_after < max_gap_ms and not _has_scene_between(int(cue["end_ms"]), int(nxt_cue["start_ms"]))
                )
            else:
                cue["boundary_movable_after"] = False

    return cues


def build_canonical_cues(
    asr_data: dict[str, Any],
    *,
    chunk_duration_ms: int,
    scene_cuts_ms: list[int] | None = None,
    wav_16k: Path | None = None,
    min_cue_ms: int = 1600,
    max_cue_ms: int = 8000,
    max_words: int = 36,
    pause_break_ms: int = 450,
    safe_guard_ms: int = 110,
    max_borrow_slack_ms: int = 450,
) -> list[dict[str, Any]]:
    """Global Viterbi/DP semantic-prosodic cue segmentation with hard protected spans & sentence_id grouping.

    Zero LLM calls: globally optimizes sentence completeness, prosodic pauses, and speaking duration
    sweet spot across the full word stream while enforcing hard protected syntactic spans, optionally
    tightening acoustic speech edges via RMS, and assigning deterministic sentence groups.
    """
    words = asr_data.get("words") or []
    raw_segments = asr_data.get("raw_segments") or []
    scenes = sorted(scene_cuts_ms or [])
    n = len(words)
    if n == 0:
        return []

    def _has_scene_between(a_ms: int, b_ms: int) -> int | None:
        for sc in scenes:
            if a_ms < sc < b_ms:
                return sc
        return None

    protected_cuts = _build_protected_cuts(words, raw_segments=raw_segments, scenes=scenes)

    # Precompute boundary break cost at every position j in 1..n-1 (lower is better!)
    boundary_cost = [0.0] * (n + 1)
    for j in range(1, n):
        prev_w = words[j - 1]
        next_w = words[j]
        gap = max(0, int(next_w["start_ms"]) - int(prev_w["end_ms"]))
        # NEVER grant -950 strong_end reward to a word tagged 'revocable_punct'
        strong_end = _is_trusted_strong_end(prev_w, next_w)
        clause_end = bool(_CLAUSE_END_RE.search(prev_w["word"]))
        scene_cut = _has_scene_between(int(prev_w["end_ms"]), int(next_w["start_ms"])) is not None
        prev_tok = _norm_token(prev_w["word"])
        next_tok = _norm_token(next_w["word"])

        c = 0.0
        if strong_end:
            c -= 950.0
        elif clause_end:
            c -= 260.0
        if gap >= pause_break_ms:
            c -= 620.0
        elif gap >= 220:
            c -= 300.0
        elif gap >= 120:
            c -= 90.0
        if scene_cut:
            c -= 350.0
        if next_tok in _CONJUNCTIONS and (gap >= 120 or clause_end or strong_end):
            c -= 150.0

        # Syntactic guards: avoid mid-clause splits unless forced by huge pause (> 1800ms)
        if not strong_end and gap < 1800:
            if prev_tok in _DANGLING_TAIL_WORDS:
                c += 2600.0
            if next_tok in _CLAUSE_CONTINUERS:
                c += 2300.0
            if not clause_end and gap < 160 and not scene_cut:
                c += 1300.0
        boundary_cost[j] = c

    # Global DP: first pass strictly forbids protected_cuts; fallback pass relaxes only as absolute last resort
    inf = 1e18
    hard_max_ms = max_cue_ms + 1200
    hard_max_words = max_words + 6

    def _solve_dp(forbid_protected: bool) -> tuple[float, list[int]]:
        dp = [inf] * (n + 1)
        back = [-1] * (n + 1)
        dp[0] = 0.0

        for i in range(n):
            if dp[i] >= inf * 0.5:
                continue
            start_i = int(words[i]["start_ms"])
            max_j = min(n, i + hard_max_words)
            big_gap_count = 0
            for j in range(i + 1, max_j + 1):
                end_j = int(words[j - 1]["end_ms"])
                dur = max(100, end_j - start_i)
                wc = j - i

                if j - 1 > i:
                    inner_gap = max(0, int(words[j - 1]["start_ms"]) - int(words[j - 2]["end_ms"]))
                    if inner_gap >= 900:
                        big_gap_count += 1

                if wc > 1 and dur > hard_max_ms:
                    break

                is_prot = j < n and (j in protected_cuts)
                if is_prot and forbid_protected:
                    continue

                # Base cue cost + smooth duration sweet spot (2.2s..6.2s ideal)
                seg_cost = 420.0
                if dur < min_cue_ms:
                    nxt_w_for_end = words[j] if j < n else None
                    is_complete = _is_trusted_strong_end(words[j - 1], nxt_w_for_end) and (
                        j == n or boundary_cost[j] < -500
                    )
                    if dur < 950 and not is_complete:
                        seg_cost += 1400.0 + (950 - dur) * 0.8
                    else:
                        seg_cost += ((min_cue_ms - dur) / 400.0) ** 2 * 90.0
                elif dur > 6200:
                    seg_cost += ((dur - 6200) / 700.0) ** 2 * 140.0
                    if dur > max_cue_ms:
                        seg_cost += (dur - max_cue_ms) * 1.2

                if wc > max_words:
                    seg_cost += (wc - max_words) * 180.0

                if big_gap_count > 0:
                    seg_cost += 1800.0 * big_gap_count

                if is_prot:
                    seg_cost += 50000.0

                total = dp[i] + seg_cost + (boundary_cost[j] if j < n else 0.0)
                if total < dp[j]:
                    dp[j] = total
                    back[j] = i
        return dp[n], back

    best_cost, back = _solve_dp(forbid_protected=True)
    if best_cost >= inf * 0.5:
        _, back = _solve_dp(forbid_protected=False)

    # Reconstruct optimal cue spans
    groups: list[list[dict[str, Any]]] = []
    cur = n
    while cur > 0:
        prev_i = back[cur]
        if prev_i < 0:
            prev_i = max(0, cur - max_words)
        groups.append(words[prev_i:cur])
        cur = prev_i
    groups.reverse()

    cues: list[dict[str, Any]] = []
    for i, g in enumerate(groups):
        start_ms = max(0, min(chunk_duration_ms, int(g[0]["start_ms"])))
        end_ms = min(chunk_duration_ms, max(start_ms + 250, int(g[-1]["end_ms"])))
        cue_words: list[dict[str, Any]] = []
        low_conf: list[str] = []
        for w in g:
            ws = max(0, min(chunk_duration_ms, int(w["start_ms"])))
            we = max(ws, min(chunk_duration_ms, int(w["end_ms"])))
            prob = round(float(w.get("prob", 1.0)), 3)
            w_item: dict[str, Any] = {"word": w["word"], "start_ms": ws, "end_ms": we, "prob": prob}
            if "speaker_id" in w:
                if w["speaker_id"] is not None and not isinstance(w["speaker_id"], str):
                    raise ValueError("ASR speaker_id must be a string or null")
                w_item["speaker_id"] = w["speaker_id"]
            w_flags = list(w.get("edge_flags") or [])
            if w_flags:
                w_item["edge_flags"] = w_flags
            cue_words.append(w_item)
            if prob < 0.72:
                low_conf.append(w["word"])
        cues.append(
            {
                "id": i + 1,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "base_window_ms": end_ms - start_ms,
                "text_en": _join_words(g),
                "speaker_id": (g[0].get("speaker_id") if all(w.get("speaker_id") == g[0].get("speaker_id") for w in g)
                               else None),
                "word_count": len(g),
                "low_conf_words": low_conf,
                "words": cue_words,
            }
        )

    cues = _recompute_cue_windows(
        cues,
        chunk_duration_ms=chunk_duration_ms,
        scenes=scenes,
        safe_guard_ms=safe_guard_ms,
        max_borrow_slack_ms=max_borrow_slack_ms,
    )

    if wav_16k is not None:
        cues = tighten_cue_acoustic_edges(
            cues,
            wav_16k,
            chunk_duration_ms=chunk_duration_ms,
            scene_cuts_ms=scenes,
            safe_guard_ms=safe_guard_ms,
            max_borrow_slack_ms=max_borrow_slack_ms,
        )

    cues = _assign_sentence_groups(cues, scenes=scenes)
    return cues


def compute_rms_envelope_10ms(audio_f32: np.ndarray, sample_rate: int = 16000) -> list[float]:
    """Return 10ms-frame RMS energy in dBFS (clamped at -80.0 dB)."""
    hop = max(1, int(sample_rate * 0.01))
    n = int(len(audio_f32))
    if n <= 0:
        return []
    out: list[float] = []
    for pos in range(0, n, hop):
        frame = audio_f32[pos : pos + hop]
        if len(frame) == 0:
            break
        rms = float(np.sqrt(float(np.mean(frame * frame)) + 1e-12))
        db = max(-80.0, 20.0 * float(np.log10(max(rms, 1e-4))))
        out.append(round(db, 2))
    return out


def probe_boundary_window(
    wav_16k: Path,
    *,
    engine: str = "auto",
    language: str | None = None,
    model_size: str = "turbo",
    device: str = "auto",
    parakeet_model_name: str = "nemo-parakeet-tdt-0.6b-v3",
    quantization: str = "int8",
) -> dict[str, Any]:
    """Run continuous single-pass word-level ASR + 10ms RMS envelope on a short (~9-12s) boundary audio window.

    Because the window is continuous (no VAD slicing inside the window), words straddling the
    nominal chapter hint timestamp stay intact and receive accurate punctuation and timestamps.
    """
    audio_f32, dur_ms = _read_wav_16k_f32(wav_16k)
    rms_db_10ms = compute_rms_envelope_10ms(audio_f32, sample_rate=16000)

    norm_lang = _normalize_whisper_lang(language)
    use_parakeet = engine == "parakeet" or (
        engine == "auto" and (norm_lang is None or norm_lang in _PARAKEET_V3_LANGS)
    )
    words: list[dict[str, Any]] = []
    used_engine = "parakeet"
    fallback_reason: str | None = None

    if use_parakeet:
        try:
            from onnx_asr.utils import pad_list

            m = _get_parakeet_model(model_name=parakeet_model_name, quantization=quantization)
            results = list(m.asr.recognize_batch(*pad_list([audio_f32]), need_logprobs="yes"))
            if results:
                res = results[0]
                words = _tokens_to_words(
                    list(res.tokens or []),
                    list(res.timestamps or []),
                    list(res.logprobs) if res.logprobs is not None else None,
                    seg_start_s=0.0,
                    seg_end_ms=dur_ms,
                    asr_segment_id=0,
                )
        except Exception as exc:
            if engine == "parakeet":
                raise
            fallback_reason = str(exc)[:240]
            use_parakeet = False

    if not use_parakeet:
        used_engine = "whisper"
        tmp_json = wav_16k.with_suffix(".probe.json")
        wres = transcribe_chunk_whisper(
            wav_16k,
            tmp_json,
            model_size=model_size,
            language=language,
            device=device,
        )
        words = list(wres.get("words") or [])
        try:
            tmp_json.unlink(missing_ok=True)
        except Exception:
            pass

    # Ensure monotonic timestamps
    for idx in range(1, len(words)):
        if int(words[idx]["start_ms"]) < int(words[idx - 1]["end_ms"]):
            mid = (int(words[idx - 1]["end_ms"]) + int(words[idx]["start_ms"])) // 2
            words[idx - 1]["end_ms"] = max(int(words[idx - 1]["start_ms"]), mid)
            words[idx]["start_ms"] = words[idx - 1]["end_ms"]

    protected = _build_protected_cuts(words)
    return {
        "engine": used_engine,
        "fallback_reason": fallback_reason,
        "duration_ms": dur_ms,
        "words": words,
        "protected_cuts": sorted(protected),
        "rms_db_10ms": rms_db_10ms,
    }


def select_best_boundary_cut(
    words: list[dict[str, Any]],
    *,
    rms_db_10ms: list[float],
    window_start_ms: int,
    hint_ms: int,
    lo_ms: int,
    hi_ms: int,
    max_shift_ms: int = 3800,
    visual_cuts_ms: list[int] | None = None,
    protected_cuts: set[int] | None = None,
) -> dict[str, Any]:
    """Select the safest legal word-gap boundary near ``hint_ms`` using ASR + RMS trough + optional visual cuts.

    Guarantees:
    - Never cuts inside a spoken word (only between words or before first / after last word).
    - Respects ``_build_protected_cuts`` (phrasal verbs, determiner+noun, aux+verb, etc.).
    - Prioritizes trusted sentence-ending punctuation with low acoustic energy trough
      (and rewards alignment with an original video hard cut when available).
    - Explicitly marks ``status='needs_review'`` if no clean sentence-end or pause exists.
    """
    n = len(words)
    if n == 0:
        return {
            "selected_ms": hint_ms,
            "delta_ms": 0,
            "status": "needs_review",
            "reason": "no_asr_words_in_window",
            "left_words": "",
            "right_words": "",
            "gap_ms": None,
            "gap_min_rms_db": None,
            "visual_cut_aligned": False,
        }

    prot = protected_cuts if protected_cuts is not None else _build_protected_cuts(words)
    vcuts = sorted(int(v) for v in (visual_cuts_ms or []))

    def _window_rms_trough(abs_a_ms: int, abs_b_ms: int) -> tuple[int, float]:
        """Find the timestamp (abs ms) and dBFS of the minimum 10ms RMS energy in [abs_a_ms, abs_b_ms]."""
        if not rms_db_10ms:
            return (abs_a_ms + abs_b_ms) // 2, -40.0
        rel_a = max(0, (abs_a_ms - window_start_ms) // 10)
        rel_b = min(len(rms_db_10ms) - 1, max(rel_a, (abs_b_ms - window_start_ms) // 10))
        best_idx = rel_a
        best_db = rms_db_10ms[rel_a]
        for idx in range(rel_a, rel_b + 1):
            db = rms_db_10ms[idx]
            if db < best_db:
                best_db = db
                best_idx = idx
        t_ms = window_start_ms + best_idx * 10 + 5
        t_ms = max(abs_a_ms, min(abs_b_ms, t_ms))
        return t_ms, float(best_db)

    def _nearest_visual_cut(t_ms: int) -> int | None:
        if not vcuts:
            return None
        best_v = min(vcuts, key=lambda v: abs(v - t_ms))
        return best_v if abs(best_v - t_ms) <= 220 else None

    eff_lo = max(lo_ms, hint_ms - max_shift_ms)
    eff_hi = min(hi_ms, hint_ms + max_shift_ms)

    candidates: list[dict[str, Any]] = []
    for j in range(1, n):
        left_w = words[j - 1]
        right_w = words[j]
        left_end_abs = window_start_ms + int(left_w["end_ms"])
        right_start_abs = window_start_ms + int(right_w["start_ms"])
        gap_ms = max(0, right_start_abs - left_end_abs)

        # Search for RMS trough inside the inter-word gap (with ±120ms tolerance on zero/tiny ASR gaps
        # to accommodate Parakeet-TDT's 80ms acoustic frame quantization and locate the true silence valley).
        search_a = min(left_end_abs, right_start_abs)
        search_b = max(left_end_abs, right_start_abs)
        if search_b - search_a < 20:
            trough_ms, min_db = _window_rms_trough(search_a - 120, search_b + 120)
            # Only slide cut_ms to the true acoustic valley when it is genuinely quiet (<= -35 dBFS)
            # and stays within the neighboring word bounds.
            if min_db <= -35.0:
                cut_ms = trough_ms
            else:
                cut_ms = (left_end_abs + right_start_abs) // 2
        else:
            trough_ms, min_db = _window_rms_trough(search_a, search_b)
            cut_ms = trough_ms

        if cut_ms < eff_lo or cut_ms > eff_hi:
            continue

        is_prot = j in prot
        is_strong_end = _is_trusted_strong_end(left_w, right_w)
        left_str = str(left_w.get("word") or "")
        right_str = str(right_w.get("word") or "")
        left_tok = _norm_token(left_str)
        right_tok = _norm_token(right_str)
        is_clause_end = bool(_CLAUSE_END_RE.search(left_str))
        is_dangling_tail = (left_tok in _STRICT_INCOMPLETE_TAILS) and not is_strong_end
        is_discourse_start = right_tok in _NEW_SENTENCE_DISCOURSE_STARTERS

        near_vcut = _nearest_visual_cut(cut_ms)
        # If an original hard visual cut falls cleanly inside a non-protected gap — or within Parakeet's
        # quantization tolerance (±140ms) while sitting in a quiet acoustic trough (<= -32 dBFS) —
        # snap directly to the visual cut timestamp so the next chunk has 0 leftover tail frames!
        if near_vcut is not None and not is_prot and eff_lo <= near_vcut <= eff_hi:
            in_tight_gap = (left_end_abs - 60) <= near_vcut <= (right_start_abs + 60)
            in_quant_window = (left_end_abs - 120) <= near_vcut <= (right_start_abs + 140)
            if in_tight_gap:
                cut_ms = near_vcut
            elif in_quant_window:
                _, vcut_db = _window_rms_trough(near_vcut - 20, near_vcut + 20)
                if vcut_db <= -32.0:
                    cut_ms = near_vcut
                    min_db = min(min_db, vcut_db)

        dist_ms = abs(cut_ms - hint_ms)
        is_deep_trough = min_db <= -36.0
        is_quiet_trough = min_db <= -28.0

        # Tier classification (lower tier = strongly preferred):
        # 0: Trusted strong sentence end + (quiet/deep trough OR pause >= 120ms OR aligned visual cut)
        # 1: Trusted strong sentence end (even fast breath transition)
        # 2: Clear pause (>= 280ms) or deep trough (<= -38dB) at non-protected, non-dangling boundary
        # 3: Clause punctuation (comma/semicolon) + pause >= 150ms or deep trough, non-protected
        # 4: Non-protected, non-dangling word gap
        # 5: Fallback (dangling/protected) -> needs_review
        if is_strong_end and not is_prot and (is_quiet_trough or gap_ms >= 120 or near_vcut is not None):
            tier = 0
            status = "safe_sentence_end"
        elif is_strong_end and not is_prot:
            tier = 1
            status = "safe_sentence_end"
        elif not is_prot and not is_dangling_tail and (gap_ms >= 280 or (is_deep_trough and gap_ms >= 80) or (near_vcut is not None and is_quiet_trough)):
            tier = 2
            status = "safe_pause"
        elif not is_prot and not is_dangling_tail and is_clause_end and (gap_ms >= 150 or is_deep_trough):
            tier = 3
            status = "safe_clause_pause"
        elif not is_prot and not is_dangling_tail:
            tier = 4
            status = "needs_review"
        else:
            tier = 5
            status = "needs_review"

        # Penalty score inside each tier (lower is better)
        score = float(dist_ms)
        if near_vcut is not None:
            score -= 650.0
        if is_deep_trough:
            score -= 320.0
        elif is_quiet_trough:
            score -= 140.0
        if gap_ms >= 250:
            score -= min(400.0, gap_ms * 0.5)
        if is_discourse_start and is_strong_end:
            score -= 180.0
        # Slight penalty for shifting more than 2.2s away when closer safe cut exists
        if dist_ms > 2200:
            score += (dist_ms - 2200) * 0.4

        left_ctx = " ".join(str(w.get("word") or "") for w in words[max(0, j - 5) : j])
        right_ctx = " ".join(str(w.get("word") or "") for w in words[j : min(n, j + 6)])
        candidates.append(
            {
                "j": j,
                "tier": tier,
                "score": round(score, 2),
                "selected_ms": int(cut_ms),
                "delta_ms": int(cut_ms - hint_ms),
                "status": status,
                "is_strong_end": is_strong_end,
                "is_protected": is_prot,
                "gap_ms": int(gap_ms),
                "gap_min_rms_db": round(min_db, 2),
                "visual_cut_aligned": near_vcut is not None,
                "visual_cut_ms": near_vcut,
                "left_words": left_ctx,
                "right_words": right_ctx,
            }
        )

    if not candidates:
        return {
            "selected_ms": hint_ms,
            "delta_ms": 0,
            "status": "needs_review",
            "reason": "no_legal_word_gap_in_window",
            "left_words": _join_words(words[-5:]),
            "right_words": "",
            "gap_ms": None,
            "gap_min_rms_db": None,
            "visual_cut_aligned": False,
        }

    candidates.sort(key=lambda c: (c["tier"], c["score"], abs(c["delta_ms"])))
    best = candidates[0]
    reason_parts = [best["status"]]
    if best["is_strong_end"]:
        reason_parts.append("terminal_punct")
    if best["visual_cut_aligned"]:
        reason_parts.append(f"visual_cut@{best['visual_cut_ms']}ms")
    reason_parts.append(f"gap={best['gap_ms']}ms")
    reason_parts.append(f"rms={best['gap_min_rms_db']}dB")

    return {
        "selected_ms": best["selected_ms"],
        "delta_ms": best["delta_ms"],
        "status": best["status"],
        "reason": ",".join(reason_parts),
        "left_words": best["left_words"],
        "right_words": best["right_words"],
        "gap_ms": best["gap_ms"],
        "gap_min_rms_db": best["gap_min_rms_db"],
        "visual_cut_aligned": best["visual_cut_aligned"],
        "visual_cut_ms": best["visual_cut_ms"],
        "candidate_count": len(candidates),
    }

