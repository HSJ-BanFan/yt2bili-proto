"""One download worker with private staging and publication only at the video join."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
import tempfile
import time
from typing import Any, TYPE_CHECKING

from .manifest import JobManifest, StageSpec, input_fingerprint

if TYPE_CHECKING:
    from .deps import PipelineDependencies


class FullSourceDownload:
    def __init__(
        self,
        meta: dict[str, Any],
        job_dir: Path,
        *,
        max_height: int,
        enabled: bool,
        parallel: bool,
        deps: PipelineDependencies,
    ) -> None:
        self.meta, self.job_dir, self.deps = meta, job_dir, deps
        self.max_height, self.enabled, self.parallel = max_height, enabled, parallel
        self.path = None
        self.elapsed_s = self.wait_s = self.hidden_wait_s = 0.0
        self.executor: ThreadPoolExecutor | None = None
        self.future: Future[tuple[Path, float]] | None = None
        self.staging: tempfile.TemporaryDirectory | None = None

    def __enter__(self) -> FullSourceDownload:
        if not self.enabled:
            return self
        if self.meta.get("source_type") == "local":
            self.path = self.deps.download_full_source(
                self.meta, self.job_dir, max_height=self.max_height
            )
            return self
        cached = self.job_dir / "full_source.mp4"
        if cached.is_file() and cached.stat().st_size > 100000:
            recorded = (
                JobManifest.load(self.job_dir)
                .data["stages"]
                .get("full_source", {})
                .get("metadata", {})
                .get("media_digest")
            )
            if recorded and recorded != input_fingerprint((cached,)):
                raise RuntimeError(
                    "Cached full source changed since its verified download"
                )
            self._validate(cached)
            self.path = cached
            return self
        self.staging = tempfile.TemporaryDirectory(
            prefix=".full-source-", dir=self.job_dir
        )
        if self.parallel:
            self.executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="full-source"
            )
            self.future = self.executor.submit(self._download)
        else:
            try:
                path, elapsed = self._download()
                self._publish(path, elapsed)
            except BaseException:
                self.staging.cleanup()
                raise
        return self

    def _download(self) -> tuple[Path, float]:
        start = time.perf_counter()
        path = self.deps.download_full_source(
            self.meta, Path(self.staging.name), max_height=self.max_height
        )
        # A dependency must return its own completed staging artifact, never another job's file.
        if Path(path).resolve().parent != Path(self.staging.name).resolve():
            raise ValueError("Download artifact escaped its staging directory")
        self._validate(path)
        return path, time.perf_counter() - start

    def _validate(self, path: Path) -> None:
        if not Path(path).is_file() or Path(path).stat().st_size <= 100000:
            raise RuntimeError("Incomplete full source video")
        info = self.deps.ffprobe_media(path)
        if (
            not info.get("has_video")
            or not info.get("has_audio")
            or int(info.get("duration_ms", 0)) <= 0
        ):
            raise RuntimeError("Full source lacks complete audio/video streams")
        expected = int(self.meta.get("duration_ms") or 0)
        if expected and abs(int(info["duration_ms"]) - expected) > max(
            1000, expected // 100
        ):
            raise RuntimeError("Full source duration does not match metadata")

    def _publish(self, path: Path, elapsed: float) -> None:
        destination = self.job_dir / "full_source.mp4"
        Path(path).replace(destination)
        self.path, self.elapsed_s = destination, elapsed
        spec = StageSpec(
            "full_source",
            outputs=(destination,),
            config={
                "max_height": self.max_height,
                "video_id": self.meta.get("video_id"),
            },
        )
        manifest = JobManifest.load(self.job_dir)
        manifest.record_success(spec)
        manifest.data["stages"][spec.key]["metadata"]["media_digest"] = (
            input_fingerprint((destination,))
        )
        manifest.save()

    def join(self) -> Path | None:
        if self.future is not None:
            start = time.perf_counter()
            path, elapsed = self.future.result()
            self.wait_s = time.perf_counter() - start
            self.hidden_wait_s = max(0.0, elapsed - self.wait_s)
            self._publish(path, elapsed)
            self.future = None
        return self.path

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.executor:
            self.executor.shutdown(wait=True, cancel_futures=True)
        if self.staging:
            self.staging.cleanup()
