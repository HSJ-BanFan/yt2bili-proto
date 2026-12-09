"""Agent repair's public file/CLI seam; synthetic inputs, no live services."""
from copy import deepcopy
from pathlib import Path

import pytest

from yt2bili_proto.utils import read_json, write_json


def repair_job(root: Path):
    chunk = root / "chunks" / "chunk_000"
    chunk.mkdir(parents=True)
    write_json(root / "meta.json", {"source": "synthetic", "source_type": "local"})
    write_json(root / "chunks.json", [{"chunk_id": "chunk_000", "chunk_index": 0,
        "source_start_ms": 0, "source_end_ms": 2000, "title": "Synthetic"}])
    write_json(root / "glossary.json", {})
    cues = [{"id": 1, "sentence_id": 10, "text_en": "Do not delete the file.",
        "en_clean": "Do not delete the file.", "zh_initial": "删除这个文件。",
        "start_ms": 0, "end_ms": 1000, "boundary_movable_after": True},
        {"id": 2, "sentence_id": 10, "text_en": "Keep it here.",
         "en_clean": "Keep it here.", "zh_initial": "留在这里。", "start_ms": 1000, "end_ms": 2000}]
    write_json(chunk / "polished_cues.json", {"cues": cues})
    write_json(chunk / "synced_cues.json", [dict(c, final_zh=c["zh_initial"]) for c in cues])
    write_json(chunk / "cues_editable.json", [dict(id=c["id"], zh=c["zh_initial"], en_clean=c["en_clean"],
        locked=False, human_locked=False, speaker_id=None) for c in cues])
    (chunk / "source.mp4").write_bytes(b"synthetic source")
    return chunk


def response(packet, status="pass"):
    result = deepcopy(packet["response_template"])
    result["reviewer"] = "synthetic reviewer"
    for group in result["groups"]:
        group.update(status=status, reason="Compared the complete source sentence.")
    return result


def test_prepare_import_binds_current_complete_group(tmp_path):
    from yt2bili_proto.quality.repair import prepare_repair, import_repair
    chunk = repair_job(tmp_path)
    packet = prepare_repair(tmp_path, "chunk_000")
    assert packet["groups"][0]["group_id"] == "1:2"
    assert len(packet["groups"][0]["cues"]) == 2
    result = import_repair(tmp_path, "chunk_000", response(packet))
    assert result["ok"] and result["status"] == "imported"
    assert (chunk / "agent_repair.json").is_file()
    changed = read_json(chunk / "cues_editable.json")
    changed[0]["zh"] = "用户新编辑。"
    write_json(chunk / "cues_editable.json", changed)
    with pytest.raises(ValueError, match="[Ss]tale"):
        import_repair(tmp_path, "chunk_000", response(packet))


def test_correction_stays_pending_and_does_not_masquerade_as_human_lock(tmp_path):
    from yt2bili_proto.quality.repair import prepare_repair, import_repair, apply_repair
    chunk = repair_job(tmp_path)
    packet = prepare_repair(tmp_path, "chunk_000")
    answer = response(packet, "corrected")
    answer["groups"][0]["corrections"] = [{"cue_id": 1, "source_quote": "Do not delete",
        "original_target": "删除这个文件。", "target": "不要删除这个文件。", "error_category": "negation", "reason": "Preserve negation."}]
    result = import_repair(tmp_path, "chunk_000", answer)
    assert result["pending_corrections"] == 1
    changed, _, record = apply_repair(tmp_path, chunk, read_json(chunk / "polished_cues.json")["cues"])
    assert changed[0]["zh_initial"] == "不要删除这个文件。"
    assert changed[0]["agent_repaired"]
    assert not changed[0].get("human_locked")
    assert record["accepted_groups"] == {}


@pytest.mark.parametrize("quote,accepted", [("Do not delete", True), ("Keep it here.", False)])
def test_agent_import_binds_quote_to_named_cue_without_partial_writes(tmp_path, quote, accepted):
    from yt2bili_proto.quality.repair import prepare_repair, import_repair
    chunk = repair_job(tmp_path)
    packet = prepare_repair(tmp_path, "chunk_000")
    answer = response(packet, "corrected")
    answer["groups"][0]["corrections"] = [{"cue_id": 1, "source_quote": quote,
        "original_target": "删除这个文件。", "target": "不要删除这个文件。",
        "error_category": "negation", "reason": "Preserve negation."}]
    before = {p.name: p.read_bytes() for p in chunk.iterdir() if p.is_file()}
    if accepted:
        assert import_repair(tmp_path, "chunk_000", answer)["pending_corrections"] == 1
    else:
        with pytest.raises(ValueError, match="evidence-bound semantic validation"):
            import_repair(tmp_path, "chunk_000", answer)
        assert not (chunk / "agent_repair.json").exists()
    assert {name: (chunk / name).read_bytes() for name in before} == before


def test_agent_import_supports_explicit_complete_group_redistribution(tmp_path):
    from yt2bili_proto.quality.repair import prepare_repair, import_repair, apply_repair
    chunk = repair_job(tmp_path)
    packet = prepare_repair(tmp_path, "chunk_000")
    answer = response(packet, "corrected")
    row = answer["groups"][0]
    row["correction_scope"] = "group_redistribution"
    row["corrections"] = [dict(cue_id=c["cue_id"], source_quote=packet["groups"][0]["raw_en"],
        original_target=c["target"], target=target, error_category="meaning",
        reason="Redistribute the complete sentence and preserve negation.")
        for c, target in zip(packet["groups"][0]["cues"], ("不要删除", "这个文件，留在这里。"))]
    assert import_repair(tmp_path, "chunk_000", answer)["pending_corrections"] == 1
    changed, _, record = apply_repair(tmp_path, chunk, read_json(chunk / "polished_cues.json")["cues"])
    assert "".join(c["zh_initial"] for c in changed) == "不要删除这个文件，留在这里。"
    assert not any(c.get("human_locked") for c in changed)
    assert record["accepted_groups"] == {}


@pytest.mark.parametrize("existing_record", [False, True])
@pytest.mark.parametrize("fault", ["duplicate", "unknown", "extra_unknown", "missing", "stale", "auto_confirmed", "locked"])
def test_invalid_agent_import_never_changes_inputs(tmp_path, fault, existing_record):
    from yt2bili_proto.quality.repair import prepare_repair, import_repair
    chunk = repair_job(tmp_path)
    if existing_record:
        import_repair(tmp_path, "chunk_000", response(prepare_repair(tmp_path, "chunk_000")))
    if fault == "locked":
        edits = read_json(chunk / "cues_editable.json"); edits[0]["human_locked"] = True
        write_json(chunk / "cues_editable.json", edits)
    packet = prepare_repair(tmp_path, "chunk_000")
    answer = response(packet)
    if fault == "duplicate": answer["groups"] *= 2
    if fault == "unknown": answer["groups"][0]["group_id"] = "unknown"
    if fault == "extra_unknown": answer["groups"].append(dict(answer["groups"][0], group_id="unknown"))
    if fault == "missing": answer["groups"] = []
    if fault == "stale": answer["packet_hash"] = "old"
    if fault == "auto_confirmed":
        answer["source_evidence"] = [{"cue_id": 1, "text": "Do not delete the file.", "source": "caption",
            "provenance": "auto_caption", "confirmed": True, "reason": "It looks right."}]
    if fault == "locked":
        answer["groups"][0]["status"] = "corrected"
        answer["groups"][0]["corrections"] = [{"cue_id": 1, "source_quote": "Do not delete", "original_target": "删除这个文件。",
            "target": "不要删除这个文件。", "error_category": "negation", "reason": "Negation."}]
    before = (chunk / "cues_editable.json").read_bytes()
    record_path = chunk / "agent_repair.json"
    record_before = record_path.read_bytes() if existing_record else None
    with pytest.raises(ValueError): import_repair(tmp_path, "chunk_000", answer)
    assert (record_path.read_bytes() if record_path.exists() else None) == record_before
    assert (chunk / "cues_editable.json").read_bytes() == before


@pytest.mark.parametrize("fault", ["excess", "outer", "minimum", "scene", "locked"])
def test_boundary_proposals_respect_acoustic_constraints(tmp_path, fault):
    from yt2bili_proto.quality.repair import prepare_repair, import_repair
    chunk = repair_job(tmp_path)
    if fault == "locked":
        entries = read_json(chunk / "cues_editable.json"); entries[0]["locked"] = True
        write_json(chunk / "cues_editable.json", entries)
    if fault == "scene": write_json(chunk / "scenes.json", [1050])
    packet = prepare_repair(tmp_path, "chunk_000")
    answer = response(packet)
    answer["boundaries"] = [{"after_cue_id": 2 if fault == "outer" else 1,
        "delta_ms": 700 if fault in ("excess", "minimum") else 100, "reason": "Fit the source phrase."}]
    with pytest.raises(ValueError): import_repair(tmp_path, "chunk_000", answer)


def test_source_replacement_cannot_be_resealed_by_normal_resume(tmp_path):
    from test_phase1b_pipeline import OfflinePipeline
    pipeline = OfflinePipeline(tmp_path)
    pipeline.run()
    (tmp_path / "chunks" / "chunk_000" / "source.mp4").write_bytes(b"replacement source")
    with pytest.raises(ValueError, match="[Ss]ource.*changed"):
        pipeline.run()


def test_generated_repair_record_rejects_direct_mutation(tmp_path):
    from yt2bili_proto.quality.repair import prepare_repair, import_repair, apply_repair
    chunk = repair_job(tmp_path)
    import_repair(tmp_path, "chunk_000", response(prepare_repair(tmp_path, "chunk_000")))
    record = read_json(chunk / "agent_repair.json")
    record["accepted_groups"]["1:2"]["reason"] = "Edited generated state"
    write_json(chunk / "agent_repair.json", record)
    with pytest.raises(ValueError, match="[Ii]ntegrity"):
        apply_repair(tmp_path, chunk, read_json(chunk / "polished_cues.json")["cues"])


def test_added_source_evidence_preserves_existing_evidence_and_acceptance(tmp_path):
    from yt2bili_proto.quality.repair import prepare_repair, import_repair, apply_repair
    from yt2bili_proto.translation.semantic import review_cues
    chunk = repair_job(tmp_path)
    old = {"cue_id": 1, "text": "Do not delete the file.", "source": "manual caption",
        "provenance": "verified_manual_caption", "confirmed": True, "reason": "Verified source."}
    data = read_json(chunk / "polished_cues.json")
    data["cues"][0]["confirmed_source_evidence"] = [old]
    write_json(chunk / "polished_cues.json", data)
    synced = read_json(chunk / "synced_cues.json"); synced[0]["confirmed_source_evidence"] = [old]
    write_json(chunk / "synced_cues.json", synced)
    answer = response(prepare_repair(tmp_path, "chunk_000"))
    new = dict(old, source="audio", provenance="direct_audio_review")
    answer["source_evidence"] = [new]
    import_repair(tmp_path, "chunk_000", answer)
    cues, _, record = apply_repair(tmp_path, chunk, data["cues"])
    assert cues[0]["confirmed_source_evidence"] == [old, new]
    assert review_cues(cues, glossary_data={}, llm_config=None, context={"agent_review": record}).accepted


def test_adjacent_context_edit_invalidates_prior_agent_acceptance(tmp_path):
    from yt2bili_proto.quality.repair import prepare_repair, import_repair, apply_repair
    from yt2bili_proto.translation.semantic import review_cues
    chunk = repair_job(tmp_path)
    data = read_json(chunk / "polished_cues.json")
    data["cues"][1]["sentence_id"] = 20
    write_json(chunk / "polished_cues.json", data)
    import_repair(tmp_path, "chunk_000", response(prepare_repair(tmp_path, "chunk_000")))
    edits = read_json(chunk / "cues_editable.json")
    edits[1]["zh"] = "请保留在这里。"
    write_json(chunk / "cues_editable.json", edits)
    effective, _, record = apply_repair(tmp_path, chunk, data["cues"])
    effective[1]["zh_initial"] = edits[1]["zh"]
    review = review_cues(effective, glossary_data={}, llm_config=None, context={"agent_review": record})
    assert not review.accepted
    assert review.outcomes[0].status != "pass"


def test_intrinsic_human_lock_survives_without_editable_file(tmp_path):
    from yt2bili_proto.quality.repair import prepare_repair, import_repair
    chunk = repair_job(tmp_path)
    (chunk / "cues_editable.json").unlink()
    cues = read_json(chunk / "polished_cues.json")
    cues["cues"][0]["human_locked"] = True
    write_json(chunk / "polished_cues.json", cues)
    packet = prepare_repair(tmp_path, "chunk_000")
    assert packet["groups"][0]["cues"][0]["locked"] is True
    answer = response(packet, "corrected")
    answer["groups"][0]["corrections"] = [{"cue_id": 1, "source_quote": "Do not delete",
        "original_target": "删除这个文件。", "target": "不要删除这个文件。", "error_category": "negation", "reason": "Negation."}]
    with pytest.raises(ValueError):
        import_repair(tmp_path, "chunk_000", answer)


def test_explicit_empty_boundaries_clear_prior_timing_proposal(tmp_path):
    from yt2bili_proto.quality.repair import prepare_repair, import_repair
    chunk = repair_job(tmp_path)
    answer = response(prepare_repair(tmp_path, "chunk_000"))
    answer["boundaries"] = [{"after_cue_id": 1, "delta_ms": 100, "reason": "Internal split."}]
    import_repair(tmp_path, "chunk_000", answer)
    import_repair(tmp_path, "chunk_000", response(prepare_repair(tmp_path, "chunk_000")))
    assert read_json(chunk / "agent_repair.json")["boundaries"] == []


def test_packet_rejects_mutated_direct_local_source(tmp_path):
    from yt2bili_proto.quality.repair import prepare_repair, import_repair
    repair_job(tmp_path)
    source = tmp_path.parent / (tmp_path.name + "-direct.mp4")
    source.write_bytes(b"original")
    write_json(tmp_path / "meta.json", {"source_type": "local", "source": str(source)})
    packet = prepare_repair(tmp_path, "chunk_000")
    source.write_bytes(b"mutated")
    with pytest.raises(ValueError, match="[Ss]tale"):
        import_repair(tmp_path, "chunk_000", response(packet))


@pytest.mark.parametrize("caption_file", ["source_caption_track.json", "chunks/chunk_000/source_caption_audit.json"])
def test_caption_changes_invalidate_packet_and_require_upstream_reanalysis(tmp_path, caption_file):
    from yt2bili_proto.quality.repair import prepare_repair, import_repair
    from yt2bili_proto.quality.gate import seal_chunk
    chunk = repair_job(tmp_path)
    path = tmp_path / caption_file
    write_json(path, {"status": "verified_manual", "raw_digest": "original"})
    packet = prepare_repair(tmp_path, "chunk_000")
    write_json(path, {"status": "missing", "raw_digest": ""})
    with pytest.raises(ValueError, match="[Ss]tale"):
        import_repair(tmp_path, "chunk_000", response(packet))
    import_repair(tmp_path, "chunk_000", response(prepare_repair(tmp_path, "chunk_000")))
    seal_chunk(tmp_path, chunk, variants=("zh_single",))
    write_json(path, {"status": "verified_auto", "raw_digest": "replacement"})
    with pytest.raises(ValueError, match="[Cc]aption.*changed"):
        prepare_repair(tmp_path, "chunk_000")


def test_caption_identity_change_cannot_reuse_accepted_agent_judgment(tmp_path):
    from yt2bili_proto.quality.repair import prepare_repair, import_repair, apply_repair
    from yt2bili_proto.translation.semantic import review_cues
    chunk = repair_job(tmp_path)
    import_repair(tmp_path, "chunk_000", response(prepare_repair(tmp_path, "chunk_000")))
    cues, _, record = apply_repair(tmp_path, chunk, read_json(chunk / "polished_cues.json")["cues"])
    cues[0].update(source_caption_status="missing", source_caption_digest="changed")
    assert not review_cues(cues, glossary_data={}, llm_config=None, context={"agent_review": record}).accepted


@pytest.mark.parametrize("valid_local_reference", [False, True])
def test_import_respects_local_caption_verification(tmp_path, valid_local_reference):
    from yt2bili_proto.quality.repair import prepare_repair, import_repair
    chunk = repair_job(tmp_path)
    ref = {"text": "Do not delete the file.", "source": "verified_manual", "provenance": "manual",
        "confirmed": True, "locally_verified": True, "start_ms": 0, "end_ms": 1000,
        "raw_digest": "current" if valid_local_reference else "stale"}
    for name in ("polished_cues.json", "synced_cues.json"):
        data = read_json(chunk / name)
        cues = data["cues"] if isinstance(data, dict) else data
        cues[0].update(source_uncertain=True, source_caption_status="verified_manual",
            source_caption_digest="current", source_caption_references=[deepcopy(ref)],
            confirmed_source_evidence=[deepcopy(ref)], words=[
                {"word": word, "start_ms": index * 200, "end_ms": (index + 1) * 200}
                for index, word in enumerate(("Do", "not", "delete", "the", "file."))])
        write_json(chunk / name, data)
    packet = prepare_repair(tmp_path, "chunk_000")
    assert bool(packet["groups"][0]["cues"][0]["confirmed_source_evidence"]) is valid_local_reference
    if valid_local_reference:
        assert import_repair(tmp_path, "chunk_000", response(packet))["ok"]
    else:
        with pytest.raises(ValueError, match="evidence-bound"):
            import_repair(tmp_path, "chunk_000", response(packet))
        assert not (chunk / "agent_repair.json").exists()


def test_imported_timing_is_consumed_without_cumulative_drift(tmp_path):
    from yt2bili_proto.quality.repair import prepare_repair, import_repair, apply_repair
    from yt2bili_proto.dubbing import sync_cues_and_assemble
    from test_dubbing_subpackage import InMemoryTTSAdapter
    chunk = repair_job(tmp_path)
    packet = prepare_repair(tmp_path, "chunk_000")
    answer = response(packet)
    answer["boundaries"] = [{"after_cue_id": 1, "delta_ms": 100, "reason": "Move the internal sentence split."}]
    import_repair(tmp_path, "chunk_000", answer)
    adapter = InMemoryTTSAdapter({"删除这个文件。": 1050, "留在这里。": 850})
    intervals = []
    for _ in range(2):
        cues, overrides, record = apply_repair(tmp_path, chunk, read_json(chunk / "polished_cues.json")["cues"])
        result, _ = sync_cues_and_assemble(cues, chunk_dir=chunk, chunk_duration_ms=2000, glossary={}, glossary_data={},
            tts_adapter=adapter, max_rewrites=0, editable_overrides=overrides, semantic_context={"agent_review": record})
        intervals.append([(c["start_ms"], c["end_ms"]) for c in result])
        assert all(c["agent_timing_repaired"] for c in result)
        assert all(c["semantic_review"]["status"] == "pass" for c in result)
    assert intervals == [[(0, 1100), (1100, 2000)], [(0, 1100), (1100, 2000)]]


def test_confirmed_audio_evidence_can_resolve_source_uncertainty(tmp_path):
    from yt2bili_proto.quality.repair import prepare_repair, import_repair, apply_repair
    chunk = repair_job(tmp_path)
    items = read_json(chunk / "polished_cues.json"); items["cues"][0]["source_uncertain"] = True
    write_json(chunk / "polished_cues.json", items)
    packet = prepare_repair(tmp_path, "chunk_000")
    answer = response(packet)
    with pytest.raises(ValueError): import_repair(tmp_path, "chunk_000", answer)
    answer["source_evidence"] = [{"cue_id": 1, "text": "Do not delete the file.", "source": "source.mp4 at 0..1s",
        "provenance": "direct_audio_review", "confirmed": True, "reason": "Audibly checked the negation."}]
    import_repair(tmp_path, "chunk_000", answer)
    changed, _, record = apply_repair(tmp_path, chunk, items["cues"])
    assert changed[0]["confirmed_source_evidence"][0]["confirmed"] is True
    assert record["accepted_groups"]["1:2"]["reviewer"] == "synthetic reviewer"
    from yt2bili_proto.translation.semantic import review_cues
    from yt2bili_proto.config import LLMConfig
    import json
    def audio_evidence_reviewer(prompt, **kwargs):
        payload = json.loads(prompt)["groups"][0]
        assert payload["cues"][0]["confirmed_source_evidence"][0]["provenance"] == "direct_audio_review"
        return json.dumps({"groups": [{"group_id": payload["group_id"], "draft_hash": payload["draft_hash"],
            "status": "pass", "reason": "Direct audio evidence checked.", "corrections": []}]})
    assert review_cues(changed, glossary_data={}, llm_config=LLMConfig(), llm_client=audio_evidence_reviewer).accepted
    # A subsequent current packet reuses the confirmed evidence even before regeneration.
    followup = prepare_repair(tmp_path, "chunk_000")
    import_repair(tmp_path, "chunk_000", response(followup))
    changed, _, record = apply_repair(tmp_path, chunk, items["cues"])
    from yt2bili_proto.translation.semantic import review_cues
    assert review_cues(changed, glossary_data={}, llm_config=None, context={"agent_review": record}).accepted
