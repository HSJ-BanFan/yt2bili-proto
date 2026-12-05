"""Linguistic tables, syntactic protected spans, acoustic edge tightening, and global DP Cue segmentation."""

from __future__ import annotations

import re
import wave
from pathlib import Path
from typing import Any

import numpy as np
from ..source_captions import VerifiedSourceCaption, caption_boundary_weights, attach_source_caption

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
    source_caption: VerifiedSourceCaption | None = None,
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
    caption_weights = caption_boundary_weights(source_caption, words) if source_caption is not None else {}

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
        if j not in protected_cuts and prev_tok not in _DANGLING_TAIL_WORDS and next_tok not in _CLAUSE_CONTINUERS:
            c -= caption_weights.get(j, 0.0)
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
    if source_caption is not None:
        cues = attach_source_caption(cues, source_caption)
    return cues
