"""Standalone 3-layer cover production for a Job: sample, build, then gate."""

from .builders import (
    CoverBuilder, CoverBuilderRegistry, ExternalGenCoverAdapter,
    HtmlPlaywrightCoverBuilder, PillowTemplateCoverBuilder, render_html,
)
from .gate import CoverGateResult, CoverPostGate
from .sampler import FrameCandidate, KeyframeSampler, format_timestamp, pick_timestamps
from .spec import (
    CoverBackendUnavailableError, CoverBuildResult, CoverManifest, CoverSpec,
    CoverValidationError, read_cover_manifest, read_cover_spec,
    write_cover_manifest, write_cover_spec,
)

__all__ = [
    "CoverBackendUnavailableError", "CoverBuilder", "CoverBuilderRegistry", "CoverBuildResult",
    "CoverGateResult", "CoverManifest", "CoverPostGate", "CoverSpec", "CoverValidationError",
    "ExternalGenCoverAdapter", "FrameCandidate", "HtmlPlaywrightCoverBuilder", "KeyframeSampler",
    "PillowTemplateCoverBuilder", "format_timestamp", "pick_timestamps", "read_cover_manifest",
    "read_cover_spec", "render_html", "write_cover_manifest", "write_cover_spec",
]
