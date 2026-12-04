"""Optional speaker attribution on the Cue clock, independent of translation."""

from __future__ import annotations

import copy
import math
import os
import wave
from dataclasses import dataclass
from pathlib import Path

from .config import ConfigError


@dataclass(frozen=True)
class SpeakerSegment:
    start_ms: int
    end_ms: int
    speaker_id: str

    def __post_init__(self):
        if (type(self.start_ms) is not int or type(self.end_ms) is not int
                or self.start_ms < 0 or self.end_ms <= self.start_ms
                or not isinstance(self.speaker_id, str) or not self.speaker_id.strip()):
            raise ValueError("Speaker segments require positive intervals and a nonempty speaker ID.")


def assign_speakers_to_cues(cues: list[dict], segments: list[SpeakerSegment], *,
                            min_overlap_ratio: float = 0.5) -> list[dict]:
    """Choose the speaker covering most of each interval; ties favor the first turn.

    Overlapping segments for one speaker are unioned so they never count twice.
    Word intervals are assigned independently, including words across a turn.
    """
    if not math.isfinite(min_overlap_ratio) or not 0 <= min_overlap_ratio <= 1:
        raise ValueError("min_overlap_ratio must be between 0 and 1.")
    speakers: dict[str, list[tuple[int, int]]] = {}
    for segment in sorted(segments, key=lambda s: (s.start_ms, s.end_ms)):
        intervals = speakers.setdefault(segment.speaker_id, [])
        if intervals and segment.start_ms <= intervals[-1][1]:
            intervals[-1] = (intervals[-1][0], max(intervals[-1][1], segment.end_ms))
        else:
            intervals.append((segment.start_ms, segment.end_ms))

    def assign(item):
        start, end = item.get("start_ms", 0), item.get("end_ms", 0)
        best, best_overlap = None, 0
        if end > start:
            for speaker, intervals in speakers.items():
                overlap = sum(max(0, min(end, b) - max(start, a)) for a, b in intervals)
                if overlap > best_overlap and overlap / (end - start) >= min_overlap_ratio:
                    best, best_overlap = speaker, overlap
        item["speaker_id"] = best

    result = copy.deepcopy(cues)
    for cue in result:
        assign(cue)
        for word in cue.get("words", []):
            assign(word)
    return result


class PauseTurnDiarizer:
    """Deterministic pause-based fallback, not an acoustic speaker recognizer.

    Consecutive utterances share a turn until a pause of ``pause_ms``; turns
    alternate through ``num_speakers`` labels. Cue inputs avoid all audio I/O.
    """

    def __init__(self, *, pause_ms: int = 700, num_speakers: int = 2):
        if pause_ms <= 0 or num_speakers <= 0:
            raise ValueError("pause_ms and num_speakers must be positive.")
        self.pause_ms, self.num_speakers = pause_ms, num_speakers

    def diarize(self, audio_path: Path | None = None, *, cues: list[dict] | None = None) -> list[SpeakerSegment]:
        if cues is None:
            if audio_path is None:
                raise ValueError("Provide Cue intervals or a PCM WAV file.")
            import numpy as np
            with wave.open(str(audio_path), "rb") as stream:
                if stream.getsampwidth() != 2:
                    raise ValueError("PauseTurnDiarizer requires 16-bit PCM WAV audio.")
                rate, channels = stream.getframerate(), stream.getnchannels()
                samples = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")
            mono = samples.reshape(-1, channels).astype(float).mean(axis=1) / 32768
            frame = max(1, rate // 50)
            cues = []
            for start in range(0, len(mono), frame):
                if np.sqrt(np.mean(mono[start:start + frame] ** 2)) >= 0.01:
                    a, b = round(start * 1000 / rate), round(min(start + frame, len(mono)) * 1000 / rate)
                    if cues and cues[-1]["end_ms"] == a:
                        cues[-1]["end_ms"] = b
                    else:
                        cues.append({"start_ms": a, "end_ms": b})
        segments = []
        turn, previous_end = 0, None
        for cue in sorted(cues, key=lambda c: (c["start_ms"], c["end_ms"])):
            start, end = int(cue["start_ms"]), int(cue["end_ms"])
            if end <= start:
                continue
            if previous_end is not None and start - previous_end >= self.pause_ms:
                turn += 1
            segments.append(SpeakerSegment(start, end, f"SPEAKER_{turn % self.num_speakers:02d}"))
            previous_end = max(previous_end or 0, end)
        return segments


class PyannoteDiarizer:
    """Lazily load the optional community-1 pipeline; a pipeline can be injected."""

    def __init__(self, *, model: str = "pyannote/speaker-diarization-community-1", pipeline=None):
        self.model, self.pipeline = model, pipeline

    def diarize(self, audio_path: Path, *, cues: list[dict] | None = None) -> list[SpeakerSegment]:
        if self.pipeline is None:
            try:
                from pyannote.audio import Pipeline
            except ImportError:
                raise ConfigError("Install pyannote.audio with uv add pyannote.audio, accept the community-1 model terms, and set HF_TOKEN; or use pause_turn offline.") from None
            try:
                self.pipeline = Pipeline.from_pretrained(self.model, token=os.environ.get("HF_TOKEN"))
            except Exception:
                raise ConfigError("Could not load the diarization model; check its local cache, accepted model terms, and HF_TOKEN.") from None
        output = self.pipeline(str(audio_path))
        annotation = getattr(output, "speaker_diarization", output)
        turns = ((turn, speaker) for turn, _, speaker in annotation.itertracks(yield_label=True)) if hasattr(annotation, "itertracks") else annotation
        return [SpeakerSegment(max(0, round(turn.start * 1000)), round(turn.end * 1000), str(speaker))
                for turn, speaker in turns if round(turn.end * 1000) > max(0, round(turn.start * 1000))]
