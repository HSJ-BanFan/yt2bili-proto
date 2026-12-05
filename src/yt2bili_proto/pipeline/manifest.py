"""Job Manifest lifecycle records, with freshness established from disk."""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from ..utils import read_json

StageState = Literal[
    "blocked",
    "pending",
    "running",
    "succeeded",
    "needs_review",
    "awaiting_human",
    "uncertain",
    "failed",
]
STAGE_STATES = frozenset(
    (
        "blocked",
        "pending",
        "running",
        "succeeded",
        "needs_review",
        "awaiting_human",
        "uncertain",
        "failed",
    )
)
SCHEMA_VERSION = 1
PIPELINE_VERSION = "1b.1"
_WRITE_LOCK = threading.RLock()


def content_digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


def input_fingerprint(paths: tuple[Path, ...] | list[Path], config: Any = None) -> str:
    """Hash bytes rather than mtimes; missing inputs are represented explicitly."""
    digests = []
    for path in paths:
        digest = hashlib.sha256()
        if path.is_file():
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            digests.append(digest.hexdigest())
        else:
            digests.append(None)
    return content_digest({"inputs": digests, "config": config})


@dataclass(frozen=True)
class StageSpec:
    key: str
    inputs: tuple[Path, ...] = ()
    outputs: tuple[Path, ...] = ()
    config: Any = None
    dependencies: tuple[str, ...] = ()

    def fingerprint(self) -> str:
        return input_fingerprint(
            self.inputs, {"pipeline_version": PIPELINE_VERSION, "config": self.config}
        )


@dataclass
class JobManifest:
    job_dir: Path
    data: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, job_dir: Path) -> JobManifest:
        job_dir = Path(job_dir)
        path = job_dir / "job_manifest.json"
        if path.exists():
            data = read_json(path)
            if (
                not isinstance(data, dict)
                or data.get("schema_version") != SCHEMA_VERSION
            ):
                raise ValueError("Unsupported Job Manifest schema_version")
            if not isinstance(data.get("stages"), dict):
                raise ValueError("Job Manifest stages must be an object")
            for stage in data["stages"].values():
                if (
                    not isinstance(stage, dict)
                    or stage.get("status") not in STAGE_STATES
                ):
                    raise ValueError("Invalid Job Manifest stage state")
                if stage["status"] == "running":
                    stage["status"] = "uncertain"
            return cls(job_dir, data)
        manifest = cls(
            job_dir,
            {
                "schema_version": SCHEMA_VERSION,
                "job_id": job_dir.name,
                "pipeline_version": PIPELINE_VERSION,
                "style_profile": "tech_walkthrough",
                "channel": None,
                "config_digest": None,
                "stages": {},
            },
        )
        manifest.infer_legacy()
        return manifest

    def infer_legacy(self) -> None:
        """Infer history lazily, without claiming a verified input fingerprint."""
        for key, name in (
            ("S0", "meta.json"),
            ("S1", "chunks.json"),
            ("glossary", "glossary.json"),
        ):
            self.set_state(
                key,
                "succeeded" if (self.job_dir / name).is_file() else "pending",
                metadata={"inferred_from_disk": True},
            )
        directories = list((self.job_dir / "chunks").glob("chunk_*")) + list(
            self.job_dir.glob("chunk_*")
        )
        for directory in directories:
            has_s2_media = (directory / "source.mp4").is_file() or (
                directory / "source_meta.json"
            ).is_file()
            self.set_state(
                f"{directory.name}:S2",
                "succeeded" if has_s2_media else "pending",
                metadata={"inferred_from_disk": True},
            )
            for suffix, files in (
                ("S3", ("audio_16k.wav",)),
                ("S4", ("asr_words.json",)),
                ("S5", ("cues.json", "bgm_profile.json")),
                ("S6", ("translated_cues.json", "polished_cues.json")),
                ("S7_dub", ("synced_cues.json", "dub_master.wav")),
                ("S7_mix", ("mix_final.wav",)),
            ):
                self.set_state(
                    f"{directory.name}:{suffix}",
                    "succeeded"
                    if all((directory / name).is_file() for name in files)
                    else "pending",
                    metadata={"inferred_from_disk": True},
                )
            path = directory / "sync_report.json"
            if path.is_file():
                report = read_json(path)
                metrics = report.get("sync_metrics", {})
                state = (
                    "needs_review"
                    if any(
                        metrics.get(k, 0)
                        for k in (
                            "needs_review_cues",
                            "overflow_cues",
                            "truncated_tail_cues",
                        )
                    )
                    else "succeeded"
                )
                self.set_state(
                    f"{directory.name}:S8", state, metadata={"inferred_from_disk": True}
                )
        self.set_state(
            "S9",
            "succeeded"
            if (self.job_dir / "stitch_report.json").is_file()
            else "pending",
            metadata={"inferred_from_disk": True},
        )

    def configure(
        self, *, style_profile: str, channel: str | None, config: Any
    ) -> None:
        self.data.update(
            style_profile=style_profile,
            channel=channel,
            pipeline_version=PIPELINE_VERSION,
            config_digest=content_digest(config),
        )

    def set_state(
        self,
        key: str,
        status: StageState,
        *,
        input_fp: str | None = None,
        substeps: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if status not in STAGE_STATES:
            raise ValueError(f"Invalid stage state: {status}")
        entry = {
            "status": status,
            "input_fp": input_fp,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        if substeps is not None:
            entry["substeps"] = substeps
        if metadata is not None:
            entry["metadata"] = metadata
        self.data["stages"][key] = entry

    def is_fresh(self, spec: StageSpec) -> bool:
        stage = self.data["stages"].get(spec.key, {})
        return (
            stage.get("status") in ("succeeded", "needs_review")
            and bool(spec.outputs)
            and all(path.is_file() for path in (*spec.inputs, *spec.outputs))
            and stage.get("input_fp") == spec.fingerprint()
            and stage.get("metadata", {}).get("output_fp")
            == input_fingerprint(spec.outputs)
        )

    def record_success(self, spec: StageSpec, *, needs_review: bool = False) -> None:
        self.set_state(
            spec.key,
            "needs_review" if needs_review else "succeeded",
            input_fp=spec.fingerprint(),
            metadata={
                "output_fp": input_fingerprint(spec.outputs),
                "config": spec.config,
            },
        )

    def stale_stages(self, specs: list[StageSpec]) -> list[str]:
        stale: set[str] = set()
        for spec in specs:
            if not self.is_fresh(spec) or stale.intersection(spec.dependencies):
                stale.add(spec.key)
        return [spec.key for spec in specs if spec.key in stale]

    def save(self) -> Path:
        """Merge independent Chunk stage updates before an atomic replacement."""
        path = self.job_dir / "job_manifest.json"
        self.job_dir.mkdir(parents=True, exist_ok=True)
        with _WRITE_LOCK:
            if path.exists():
                previous = read_json(path)
                identities = self.data.setdefault("chunk_identities", {})
                for key, record in previous.get("chunk_identities", {}).items():
                    if key not in identities or record.get("updated_at", "") > identities[key].get("updated_at", ""):
                        identities[key] = record
                stages = previous.get("stages", {})
                for key, entry in stages.items():
                    current = self.data["stages"].get(key)
                    if current is None or entry.get("updated_at", "") > current.get(
                        "updated_at", ""
                    ):
                        self.data["stages"][key] = entry
            temporary = path.with_suffix(".json.tmp")
            temporary.write_text(
                json.dumps(self.data, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            temporary.replace(path)
        return path
