"""JSON-first CLI adapters for Agent repair and production acceptance."""
from pathlib import Path

from ..config import load_app_config, resolve_runtime_config
from ..utils import read_json, write_json
from .gate import validate_production
from .repair import import_repair, prepare_repair


def execute_quality(args) -> dict:
    job_dir = (Path(args.jobs_dir) / args.job).resolve()
    if not job_dir.is_relative_to(Path(args.jobs_dir).resolve()) or not job_dir.is_dir():
        raise ValueError("Invalid Job directory")
    if args.cmd == "quality-validate":
        return validate_production(job_dir)
    chunks = read_json(job_dir / "chunks.json")
    if args.chunk < 0 or args.chunk >= len(chunks):
        raise ValueError("Unknown Chunk index")
    chunk_id = chunks[args.chunk]["chunk_id"]
    runtime = resolve_runtime_config(load_app_config(getattr(args, "config", None)), profile=getattr(args, "profile", None))
    limit = min(350, runtime.style_profile.sync.max_slide_ms)
    if args.cmd == "quality-prepare":
        packet = prepare_repair(job_dir, chunk_id, max_slide_ms=limit)
        if args.output:
            output = Path(args.output).resolve()
            if output.is_relative_to(job_dir):
                raise ValueError("Save review packets outside the production Job")
            if output.exists():
                raise ValueError("Review packet output already exists; choose a new scratch file")
            write_json(output, packet)
        return {"ok": True, "command": args.cmd, "status": "prepared", "packet": packet,
            "next_action": "Review all groups, edit response_template, then quality-import --input FILE."}
    return import_repair(job_dir, chunk_id, read_json(Path(args.input).resolve()), max_slide_ms=limit)
