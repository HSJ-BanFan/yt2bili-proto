# Issue 25 glossary integrity verification

The goal is to preserve source entity identity and freeze only complete, reproducible Pass-0 glossary builds.

The implementation starts from PR #30's merge commit `64e0c13dffe9e2ea7b2e6642c2b62dc36d7f91ef`, which matched `origin/main` after fetch. It extends the existing glossary, translation and pipeline packages.

## Executed acceptance

All new Jobs are synthetic temporary fixtures. Model responses use injected transports. The final full-suite run also blocks socket connections through a temporary pytest plugin.

| Run | Actual result |
| --- | --- |
| Original full suite at the base | 923 passed, 505 subtests passed |
| Initial Issue 25 regression tests before implementation | 15 failed, 1 passed |
| Final full suite | 951 passed, 505 subtests passed in 60.36s |

The initial failures include `assert 2 == 4` for completed batches, `assert not True` for filename identity and cache checks, and `KeyError: 'Manual'` after a forced rebuild.

The final command is `uv run --with pytest pytest tests/ -q`. To reproduce the network block, place this plugin in an external temporary directory, set `PYTHONPATH` to that directory and set `PYTEST_PLUGINS=issue25_offline` before running the command.

```python
# issue25_offline.py
import socket
import pytest

@pytest.fixture(autouse=True)
def no_live_network(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError("Issue25 offline acceptance blocked a live socket connection")
    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)
```

## Nine defect checks

These tests are in `tests/test_glossary_pass0_integrity.py`.

| Reproduced defect | Regression check |
| --- | --- |
| Selected candidates after the second batch disappear | `test_all_selected_batches_are_completed` |
| Long examples omit the hit | `test_hit_centered_definition_and_cross_chapter_evidence`, `test_shared_evidence_has_references_and_complete_hits` |
| Early generic examples displace definitions | `test_hit_centered_definition_and_cross_chapter_evidence` |
| Model inserts an unrequested source | `test_invalid_decisions_never_replace_old_file` |
| Aliases impersonate missing candidates | `test_invalid_decisions_never_replace_old_file` |
| Duplicate conflicting decisions freeze | `test_invalid_decisions_never_replace_old_file` |
| Changed ASR reuses a stale table | `test_asr_change_invalidates_cache` |
| `glossary.md` becomes `术语表.md` or loses its suffix | `test_source_literal_identity_cannot_be_dropped`, `test_source_identity_validation_uses_original_asr_and_accepts_adjacent_chinese` |
| Short `grill` damages `Grill with Docs` | `test_protected_names_have_independent_recall_and_mask_short_aliases` |

Additional checks cover activated product names and ordinary `code`, unrelated packs, source paths and commands, cross-chapter evidence sharing, output budgets, later-batch failure, model routing and overrides, mutual alias rejection, manual and pack-locked preservation, legacy cache rejection, title seeds, alias serialization and fallback data. The existing failure-protection tests continue to pass with `candidate_id` responses.

The added-line secret and machine-path scan found no matches. `git diff --check` passed, and the tracked diff contains no `jobs/` changes.

## Behavioral boundaries

Pass-0 uses resolved Tier-2 when supplied and enabled, otherwise Tier-1. Every requested candidate requires its own stable ID decision. Missing, duplicate, extra, unresolved or conflicting decisions fail before the atomic write. The freeze gate calls `build_publish_expression_table` and checks unique entity ownership.

`run-all` obtains current Cue inputs through the existing audio-first preparation entry point before cache verification. An exact `build_identity` can reuse the frozen table without model calls. This adds preparation/cache-check work on resume; a separate resume optimization belongs to Issue 27.

Source identity checks cover literal files, paths, code symbols, explicit commands and names with naming evidence. They enforce literal preservation rather than semantic translation quality. Real model quality and media acceptance are not verified by this task.

One old Pipeline fixture initially relied on the removed early-return cache path rather than an injected transport. During integration testing it attempted one real model endpoint request, which was rejected with HTTP 400. The fixture now injects an offline transport, and subsequent full-suite runs used the socket block. No successful live inference, TTS or publishing operation was observed. No real cookie or credential file was read, and the repository's `jobs/` and existing media were not modified.

Boundary Discipline placed response and cache validation before freeze. Prove It Works required execution of the regression tests and the actual full suite. Delegated reviews were skipped because the dispatch explicitly requires this worker to complete the task itself and sets offline acceptance plus the full suite as the delivery bar.

Jarvis native item #98 has UID `8f757356-64a0-4234-8dc4-a6a571fbe967` and dispatch `ctx_5bd534e13580`. Orca workspace metadata links Issue #25 and the resulting PR to that dispatch.
