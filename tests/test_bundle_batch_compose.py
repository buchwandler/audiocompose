from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from _bundle_fixtures import two_chapter_book

import audiocompose.bundle_batch as bundle_batch
from audiocompose.bundle import BundleComposeResult
from audiocompose.bundle_batch import compose_bundle_batch
from audiocompose.variants import (
    BundleVariant,
    BundleVariantsResult,
    _inspect_bundle_variants,
    list_bundle_variants,
)


def _variant(
    name: str,
    state: str = "ready",
    *,
    ready: bool = True,
    plan_status: str | None = None,
    compose_status: str | None = None,
    validation_error: str | None = None,
    render_status: str | None = None,
    render_error: str | None = None,
    compose_error: str | None = None,
) -> BundleVariant:
    inferred_plan = "invalid" if state == "invalid" else "valid"
    inferred_compose = {
        "ready": "not_composed",
        "compose_partial": "partial",
        "compose_failed": "failed",
        "stale": "stale",
        "unknown": "unknown",
        "complete": "complete",
    }.get(state, "not_composed")
    inferred_render = {
        "not_rendered": "not_rendered",
        "render_partial": "partial",
        "render_failed": "failed",
    }.get(state, "complete")
    return BundleVariant(
        name=name,
        profile_id="profile-1",
        plan_status=plan_status or inferred_plan,
        render_status=render_status or inferred_render,
        compose_status=compose_status or inferred_compose,
        state=state,
        unit_kind="chapters",
        total_units=1,
        rendered_units=1 if ready else 0,
        composed_units=1 if state == "complete" else 0,
        planned_speech=1,
        available_speech=1 if ready else 0,
        ready_to_compose=ready,
        validation_error=validation_error,
        render_error=render_error,
        compose_error=compose_error,
    )


def _listing(tmp_path: Path, variants=(), *, kind: str = "book") -> BundleVariantsResult:
    root = tmp_path / "story.ssmd-bundle"
    return BundleVariantsResult(
        bundle=root,
        kind=kind,
        renderplan_root=root / "renderplan",
        voicerender_root=root / "voicerender",
        output_root=root / "audiocompose",
        variants=tuple(variants),
    )


def _result(exit_code: int = 0, *, value=None, kind: str = "book") -> BundleComposeResult:
    if value is None:
        value = SimpleNamespace(exit_code=exit_code, to_dict=lambda: {"exit_code": exit_code})
    return BundleComposeResult(kind=kind, value=value)


def _install_listing(monkeypatch, *listings):
    listing = Mock(side_effect=listings)
    monkeypatch.setattr(bundle_batch, "_inspect_bundle_variants", listing)
    return listing


def test_default_selection_uses_validity_readiness_and_open_composition_state(
    tmp_path: Path, monkeypatch
) -> None:
    initial = _listing(
        tmp_path,
        (
            _variant("invalid", "invalid", ready=True, validation_error="bad plan"),
            _variant("not-rendered", "not_rendered", ready=False),
            _variant("render-partial", "render_partial", ready=False),
            _variant("render-failed", "render_failed", ready=False),
            _variant("ready"),
            _variant("compose-partial", "compose_partial"),
            _variant("compose-failed", "compose_failed"),
            _variant("stale", "stale"),
            _variant("unknown", "unknown"),
            _variant("complete", "complete"),
        ),
    )
    _install_listing(monkeypatch, initial, initial)
    compose = Mock(return_value=_result())
    monkeypatch.setattr(bundle_batch, "compose_bundle", compose)

    result = compose_bundle_batch(initial.bundle)

    assert [call.kwargs["variant"] for call in compose.call_args_list] == [
        "ready",
        "compose-partial",
        "compose-failed",
        "stale",
        "unknown",
    ]
    by_name = {variant.name: variant for variant in result.variants}
    assert by_name["invalid"].status == "invalid"
    assert by_name["invalid"].validation_error == "bad plan"
    assert by_name["not-rendered"].status == "skipped_not_ready"
    assert by_name["complete"].status == "skipped_complete"
    assert result.summary.discovered == 10
    assert result.summary.scheduled == 5
    assert result.summary.attempted == 5
    assert result.exit_code == 1


def test_bundle_batch_forwards_terminal_padding_policy(tmp_path: Path, monkeypatch) -> None:
    listing = _listing(tmp_path, (_variant("ready"),))
    inspected = _install_listing(monkeypatch, listing, listing)
    compose = Mock(return_value=_result())
    monkeypatch.setattr(bundle_batch, "compose_bundle", compose)

    result = compose_bundle_batch(
        listing.bundle, terminal_padding_policy="retain_exact_zero_suffix"
    )

    assert compose.call_args.kwargs["options"].terminal_padding_policy == (
        "retain_exact_zero_suffix"
    )
    assert inspected.call_args_list[0].kwargs["terminal_padding_policy"] == (
        "retain_exact_zero_suffix"
    )
    assert result.to_dict()["terminal_padding_policy"] == "retain_exact_zero_suffix"


def test_batch_readiness_tracks_terminal_padding_policy(tmp_path: Path) -> None:
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib

    workspace, variant = two_chapter_book(tmp_path)
    initial = compose_bundle_batch(workspace, chapters="5", terminal_padding_policy="preserve")
    assert initial.summary.completed == 1

    selected = list_bundle_variants(
        workspace, terminal_padding_policy="retain_exact_zero_suffix"
    ).variants[0]
    assert selected.compose_status == "stale"
    assert "AudioCompose terminal-padding policy differs" in selected.compose_error

    forced = compose_bundle_batch(
        workspace,
        chapters="5",
        terminal_padding_policy="retain_exact_zero_suffix",
        force=True,
    )
    assert forced.summary.completed == 1
    assert forced.to_dict()["terminal_padding_policy"] == "retain_exact_zero_suffix"
    report = tomllib.loads(
        (workspace / "audiocompose" / variant / "compose-report.toml").read_text(encoding="utf-8")
    )
    assert report["terminal_padding_policy"] == "retain_exact_zero_suffix"

    report_path = workspace / "audiocompose" / variant / "compose-report.toml"
    report_text = report_path.read_text(encoding="utf-8")
    report_path.write_text(
        report_text.replace(
            'pause_credit_policy_id = "audiocompose.pause-tail-credit.v3"',
            'pause_credit_policy_id = "audiocompose.pause-tail-credit.wrong"',
        ),
        encoding="utf-8",
    )
    credit_stale = list_bundle_variants(
        workspace, terminal_padding_policy="retain_exact_zero_suffix"
    ).variants[0]
    assert credit_stale.compose_status == "stale"
    assert "AudioCompose pause-credit policy differs" in credit_stale.compose_error


def test_force_selects_complete_variants_and_forwards_force_without_selecting_blocked(
    tmp_path: Path, monkeypatch
) -> None:
    initial = _listing(
        tmp_path,
        (
            _variant("ready"),
            _variant("complete", "complete"),
            _variant("invalid", "invalid", ready=True),
            _variant("upstream", "render_partial", ready=False),
        ),
    )
    _install_listing(monkeypatch, initial, initial)
    compose = Mock(return_value=_result())
    monkeypatch.setattr(bundle_batch, "compose_bundle", compose)

    result = compose_bundle_batch(initial.bundle, force=True)

    assert [call.kwargs["variant"] for call in compose.call_args_list] == ["ready", "complete"]
    assert all(call.kwargs["options"].force is True for call in compose.call_args_list)
    assert result.summary.invalid == 1
    assert result.summary.skipped_not_ready == 1
    assert result.exit_code == 1


def test_forwards_all_options_and_namespaces_audiojobs(tmp_path: Path, monkeypatch) -> None:
    initial = _listing(tmp_path, (_variant("profile-a"),))
    _install_listing(monkeypatch, initial, initial)
    compose = Mock(return_value=_result())
    monkeypatch.setattr(bundle_batch, "compose_bundle", compose)
    callback = Mock()

    compose_bundle_batch(
        initial.bundle,
        chapters="2-3",
        pauses="pause.toml",
        renderplan_root="plans",
        voicerender_root="voice",
        output_root="audio",
        media_root="media",
        emphasis_policy="strict",
        sample_rate=48_000,
        clip_policy="warn",
        target_lufs=-18.0,
        true_peak_ceiling_dbtp=-1.0,
        peak_policy="reduce_gain",
        collect_metrics=True,
        save_audiojobs=tmp_path / "jobs",
        force=True,
        fail_fast=True,
        on_progress=callback,
    )

    call = compose.call_args
    options = call.kwargs["options"]
    assert call.kwargs["on_progress"] is callback
    assert options.chapters == "2-3"
    assert options.pauses == "pause.toml"
    assert options.renderplan_root == "plans"
    assert options.voicerender_root == "voice"
    assert options.output_root == "audio"
    assert options.media_root == "media"
    assert options.emphasis_policy == "strict"
    assert options.sample_rate == 48_000
    assert options.clip_policy == "warn"
    assert options.target_lufs == -18.0
    assert options.true_peak_ceiling_dbtp == -1.0
    assert options.peak_policy == "reduce_gain"
    assert options.collect_metrics is True
    assert options.save_audiojobs == tmp_path / "jobs" / "profile-a"
    assert options.force is True
    assert options.fail_fast is True


@pytest.mark.parametrize("kind", ["book", "document"])
def test_save_audiojobs_namespace_applies_to_both_bundle_kinds(
    tmp_path: Path, monkeypatch, kind: str
) -> None:
    initial = _listing(tmp_path, (_variant("variant-a"),), kind=kind)
    _install_listing(monkeypatch, initial, initial)
    compose = Mock(return_value=_result(kind=kind))
    monkeypatch.setattr(bundle_batch, "compose_bundle", compose)

    compose_bundle_batch(initial.bundle, save_audiojobs=tmp_path / "saved", chapters="all")

    assert compose.call_args.kwargs["options"].save_audiojobs == tmp_path / "saved" / "variant-a"


def test_noop_cases_do_not_call_single_variant_composer(tmp_path: Path, monkeypatch) -> None:
    for variants in (
        (),
        (_variant("complete", "complete"),),
        (_variant("waiting", "render_partial", ready=False),),
    ):
        initial = _listing(tmp_path, variants)
        _install_listing(monkeypatch, initial, initial)
        compose = Mock()
        monkeypatch.setattr(bundle_batch, "compose_bundle", compose)

        result = compose_bundle_batch(initial.bundle)

        compose.assert_not_called()
        assert result.exit_code == 0


@pytest.mark.parametrize(
    ("state", "render_status"),
    [("unknown", "unknown"), ("render_failed", "failed")],
)
def test_error_render_blockers_return_nonzero_without_bypassing_readiness(
    tmp_path: Path, monkeypatch, state: str, render_status: str
) -> None:
    broken = _variant(
        "broken",
        state,
        ready=False,
        render_status=render_status,
        render_error="bad diagnostics",
    )
    initial = _listing(tmp_path, (broken,))
    _install_listing(monkeypatch, initial, initial)
    compose = Mock()
    monkeypatch.setattr(bundle_batch, "compose_bundle", compose)

    result = compose_bundle_batch(initial.bundle, force=True)

    compose.assert_not_called()
    assert result.summary.scheduled == 0
    assert result.summary.attempted == 0
    assert result.summary.skipped_not_ready == 1
    assert result.variants[0].render_error == "bad diagnostics"
    assert result.force is True
    assert result.exit_code == 1


def test_invalid_variant_is_reported_while_valid_sibling_runs(tmp_path: Path, monkeypatch) -> None:
    initial = _listing(
        tmp_path,
        (
            _variant("bad", "invalid", validation_error="invalid candidate"),
            _variant("ready"),
        ),
    )
    _install_listing(monkeypatch, initial, initial)
    compose = Mock(return_value=_result())
    monkeypatch.setattr(bundle_batch, "compose_bundle", compose)

    result = compose_bundle_batch(initial.bundle)

    compose.assert_called_once()
    assert compose.call_args.kwargs["variant"] == "ready"
    assert result.variants[0].validation_error == "invalid candidate"
    assert result.summary.invalid == 1
    assert result.exit_code == 1


@pytest.mark.parametrize("fail_fast", [False, True])
def test_failure_isolation_and_fail_fast_leave_unattempted_selected_variants(
    tmp_path: Path, monkeypatch, fail_fast: bool
) -> None:
    initial = _listing(tmp_path, tuple(_variant(name) for name in ("a", "b", "c")))
    _install_listing(monkeypatch, initial, initial)
    compose = Mock(side_effect=[RuntimeError("first failed"), _result(), _result()])
    monkeypatch.setattr(bundle_batch, "compose_bundle", compose)

    result = compose_bundle_batch(initial.bundle, fail_fast=fail_fast)

    assert compose.call_count == (1 if fail_fast else 3)
    assert result.variants[0].status == "failed"
    assert result.variants[0].error_message == "first failed"
    assert result.exit_code == 1
    if fail_fast:
        for outcome in result.variants[1:]:
            assert outcome.selected is True
            assert outcome.status == "not_attempted"
            assert outcome.attempt_status is None
        assert result.summary.not_attempted == 2
    else:
        assert [outcome.attempt_status for outcome in result.variants] == [
            "failed",
            "complete",
            "complete",
        ]


def test_result_error_prefers_report_then_failed_chapter_details(
    tmp_path: Path, monkeypatch
) -> None:
    initial = _listing(tmp_path, (_variant("a"),))
    _install_listing(monkeypatch, initial, initial)
    chapter = SimpleNamespace(
        status="failed", error_code="chapter.failed", error_message="bad chapter"
    )
    value = SimpleNamespace(exit_code=2, report_error=None, outcomes=(chapter,), to_dict=lambda: {})
    monkeypatch.setattr(bundle_batch, "compose_bundle", Mock(return_value=_result(2, value=value)))

    result = compose_bundle_batch(initial.bundle)

    outcome = result.variants[0]
    assert outcome.attempt_status == "failed"
    assert outcome.error_code == "chapter.failed"
    assert outcome.error_message == "bad chapter"

    _install_listing(monkeypatch, initial, initial)
    value.report_error = {"code": "report.failed", "message": "report could not be saved"}
    monkeypatch.setattr(bundle_batch, "compose_bundle", Mock(return_value=_result(2, value=value)))
    report_result = compose_bundle_batch(initial.bundle)
    assert report_result.variants[0].error_code == "report.failed"
    assert report_result.variants[0].error_message == "report could not be saved"


def test_final_reinspection_derives_complete_and_partial_states(
    tmp_path: Path, monkeypatch
) -> None:
    initial = _listing(tmp_path, (_variant("complete-me"), _variant("subset")))
    final = _listing(
        tmp_path,
        (_variant("complete-me", "complete"), _variant("subset", "compose_partial")),
    )
    _install_listing(monkeypatch, initial, final)
    monkeypatch.setattr(bundle_batch, "compose_bundle", Mock(return_value=_result()))

    result = compose_bundle_batch(initial.bundle)

    outcomes = {outcome.name: outcome for outcome in result.variants}
    assert outcomes["complete-me"].status == "complete"
    assert outcomes["complete-me"].final_state == "complete"
    assert outcomes["subset"].attempt_status == "complete"
    assert outcomes["subset"].status == "partial"
    assert outcomes["subset"].final_state == "compose_partial"
    assert result.summary.completed == 1
    assert result.summary.partial == 1


def test_final_inspection_failure_preserves_attempt_and_uses_batch_exit_code_two(
    tmp_path: Path, monkeypatch
) -> None:
    initial = _listing(tmp_path, (_variant("a"),))
    _install_listing(monkeypatch, initial, RuntimeError("inspection failed"))
    monkeypatch.setattr(bundle_batch, "compose_bundle", Mock(return_value=_result()))

    result = compose_bundle_batch(initial.bundle)

    assert result.exit_code == 2
    assert result.error_code == "bundle.invalid"
    assert result.error_message == "inspection failed"
    assert result.variants[0].attempt_status == "complete"
    assert result.variants[0].result is not None
    assert result.summary.attempted == 1


def test_document_chapter_subset_is_a_batch_contract_error(tmp_path: Path, monkeypatch) -> None:
    initial = _listing(tmp_path, (_variant("a"),), kind="document")
    listing = _install_listing(monkeypatch, initial)
    compose = Mock()
    monkeypatch.setattr(bundle_batch, "compose_bundle", compose)

    result = compose_bundle_batch(initial.bundle, chapters="2")

    listing.assert_called_once()
    compose.assert_not_called()
    assert result.exit_code == 2
    assert result.error_code == "bundle.chapters_invalid"


def test_stale_output_never_auto_forces_overwrite(tmp_path: Path, monkeypatch) -> None:
    initial = _listing(tmp_path, (_variant("stale", "stale"),))
    _install_listing(monkeypatch, initial, initial)

    class OutputExistsError(Exception):
        code = "output.exists"

    compose = Mock(side_effect=OutputExistsError("use --force to replace unverified output"))
    monkeypatch.setattr(bundle_batch, "compose_bundle", compose)
    result = compose_bundle_batch(initial.bundle)

    assert compose.call_args.kwargs["options"].force is False
    assert result.variants[0].error_code == "output.exists"
    assert "use --force" in result.variants[0].error_message

    _install_listing(monkeypatch, initial, initial)
    compose = Mock(return_value=_result())
    monkeypatch.setattr(bundle_batch, "compose_bundle", compose)
    compose_bundle_batch(initial.bundle, force=True)
    assert compose.call_args.kwargs["options"].force is True


def test_batch_json_dict_has_stable_envelope_and_invalid_root_is_exit_two(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(
        bundle_batch,
        "_inspect_bundle_variants",
        Mock(side_effect=ValueError("not a bundle")),
    )

    result = compose_bundle_batch(tmp_path / "bad.ssmd-bundle")

    payload = result.to_dict()
    assert payload["format"] == "audiocompose-bundle-batch-result"
    assert payload["version"] == 1
    assert payload["kind"] is None
    assert payload["error_code"] == "bundle.invalid"
    assert payload["exit_code"] == 2


def test_empty_bundle_discovery_does_not_create_stage_directories(tmp_path: Path) -> None:
    root = tmp_path / "empty.ssmd-bundle"
    root.mkdir()
    (root / "manifest.json").write_text(
        '{"format":"ssmdconvert.book","schema_version":1}', encoding="utf-8"
    )

    result = compose_bundle_batch(root)

    assert result.exit_code == 0
    assert result.summary.discovered == 0
    assert not (root / "renderplan").exists()
    assert not (root / "voicerender").exists()
    assert not (root / "audiocompose").exists()


def test_batch_sets_and_clears_variant_progress_context(tmp_path: Path, monkeypatch) -> None:
    from unittest.mock import call

    initial = _listing(tmp_path, (_variant("a"), _variant("b")))
    _install_listing(monkeypatch, initial, initial)
    monkeypatch.setattr(bundle_batch, "compose_bundle", Mock(return_value=_result()))
    callback = Mock()

    compose_bundle_batch(initial.bundle, on_progress=callback)

    assert callback.set_context.call_args_list == [call("1/2 a"), call("2/2 b"), call(None)]


def test_real_selection_composes_one_rendered_chapter_and_keeps_global_state(
    tmp_path: Path,
) -> None:
    workspace, variant = two_chapter_book(tmp_path)
    scoped = _inspect_bundle_variants(workspace, chapter_selector="5").variants[0]
    assert scoped.total_units == 1
    assert scoped.rendered_units == 1
    assert scoped.render_status == "complete"
    assert scoped.ready_to_compose

    result = compose_bundle_batch(workspace, chapters="5")

    assert result.exit_code == 0
    assert result.summary.discovered == 1
    assert result.summary.compose_ready == 1
    assert result.summary.scheduled == 1
    assert result.summary.attempted == 1
    assert result.summary.completed == 1
    assert result.summary.skipped_not_ready == 0
    outcome = result.variants[0]
    assert outcome.status == "complete"
    assert outcome.final_state == "complete"
    assert (workspace / "audiocompose" / variant / "chapter-0005.wav").is_file()
    assert not (workspace / "audiocompose" / variant / "chapter-0006.wav").exists()

    global_variant = list_bundle_variants(workspace).variants[0]
    assert global_variant.render_status == "partial"
    assert global_variant.state == "render_partial"


def test_real_multiselection_waits_for_every_requested_chapter(tmp_path: Path) -> None:
    workspace, variant = two_chapter_book(tmp_path)

    result = compose_bundle_batch(workspace, chapters="5-6")

    assert result.exit_code == 0
    assert result.summary.scheduled == 0
    assert result.summary.attempted == 0
    assert result.summary.skipped_not_ready == 1
    assert not (workspace / "audiocompose" / variant / "chapter-0005.wav").exists()


@pytest.mark.parametrize("chapters", ["all", "all-default"])
def test_real_whole_variant_selection_still_waits_for_missing_chapter(
    tmp_path: Path, chapters: str
) -> None:
    workspace, variant = two_chapter_book(tmp_path)

    result = compose_bundle_batch(
        workspace, **({} if chapters == "all-default" else {"chapters": chapters})
    )

    assert result.summary.scheduled == 0
    assert result.summary.skipped_not_ready == 1
    assert not (workspace / "audiocompose" / variant / "chapter-0005.wav").exists()


def test_real_selection_ignores_malformed_unselected_render_and_plan(tmp_path: Path) -> None:
    workspace, variant = two_chapter_book(tmp_path)
    plan6 = workspace / "renderplan" / variant / "chapter-0006.renderplan.toml"
    plan6.write_text("malformed = [", encoding="utf-8")
    sibling_render = workspace / "voicerender" / variant / "chapter-0006"
    sibling_render.mkdir()
    (sibling_render / "render-manifest.toml").write_text("malformed = [", encoding="utf-8")

    result = compose_bundle_batch(workspace, chapters="5")

    assert result.exit_code == 0
    assert result.summary.completed == 1
    assert result.variants[0].status == "complete"
    assert (workspace / "audiocompose" / variant / "chapter-0005.wav").is_file()


@pytest.mark.parametrize("artifact", ["diagnostics", "manifest"])
def test_real_selection_still_requires_valid_selected_render_handoff(
    tmp_path: Path, artifact: str
) -> None:
    workspace, variant = two_chapter_book(tmp_path)
    render_dir = workspace / "voicerender" / variant / "chapter-0005"
    artifact_path = render_dir / (
        "render-diagnostics.json" if artifact == "diagnostics" else "render-manifest.toml"
    )
    if artifact == "diagnostics":
        artifact_path.unlink()
    else:
        artifact_path.write_text("malformed = [", encoding="utf-8")

    result = compose_bundle_batch(workspace, chapters="5")

    assert result.summary.scheduled == 0
    assert result.summary.skipped_not_ready == 1
    assert not (workspace / "audiocompose" / variant / "chapter-0005.wav").exists()


def test_real_selected_current_report_ignores_unselected_failure_and_force_stays_scoped(
    tmp_path: Path,
) -> None:
    workspace, variant = two_chapter_book(tmp_path)
    output_dir = workspace / "audiocompose" / variant
    first = compose_bundle_batch(workspace, chapters="5")
    assert first.summary.completed == 1
    report = output_dir / "compose-report.toml"
    report.write_text(
        report.read_text(encoding="utf-8").replace(
            "failed = 0", 'failed = 1\nprogress_error = "old sibling failure"'
        )
        + '\n[[item]]\nid = "chapter-0006"\nstatus = "failed"\n',
        encoding="utf-8",
    )

    skipped = compose_bundle_batch(workspace, chapters="5")
    assert skipped.summary.scheduled == 0
    assert skipped.summary.skipped_complete == 1
    assert skipped.variants[0].final_compose_status == "complete"

    forced = compose_bundle_batch(workspace, chapters="5", force=True)
    assert forced.summary.scheduled == 1
    assert forced.summary.attempted == 1
    assert forced.summary.completed == 1
    assert forced.variants[0].status == "complete"
    assert (output_dir / "chapter-0005.wav").is_file()
    assert not (output_dir / "chapter-0006.wav").exists()


def test_real_invalid_selector_is_not_hidden_by_global_partial_readiness(tmp_path: Path) -> None:
    workspace, _ = two_chapter_book(tmp_path)

    result = compose_bundle_batch(workspace, chapters="999")

    assert result.exit_code == 2
    assert result.error_code == "selection.invalid"
    assert "unknown selected chapter number: 999" in (result.error_message or "")


def test_real_selected_renderplan_failure_blocks_selection(tmp_path: Path) -> None:
    workspace, variant = two_chapter_book(tmp_path)
    (workspace / "renderplan" / variant / "chapter-0005.renderplan.toml").write_text(
        "malformed = [", encoding="utf-8"
    )

    result = compose_bundle_batch(workspace, chapters="5")

    assert result.summary.scheduled == 0
    assert result.summary.invalid == 1
    assert result.variants[0].status == "invalid"
    assert not (workspace / "audiocompose" / variant / "chapter-0005.wav").exists()


def test_real_scoped_render_readiness_ignores_voice_report_for_another_run(
    tmp_path: Path,
) -> None:
    workspace, variant = two_chapter_book(tmp_path)
    report = workspace / "voicerender" / variant / "voicerender-report.toml"
    report.write_text('status = "failed"\nfailed = 1\n', encoding="utf-8")

    result = compose_bundle_batch(workspace, chapters="5")

    assert result.exit_code == 0
    assert result.summary.completed == 1
    assert result.variants[0].status == "complete"


def test_real_scoped_compose_status_ignores_unselected_stale_item(tmp_path: Path) -> None:
    workspace, variant = two_chapter_book(tmp_path)
    first = compose_bundle_batch(workspace, chapters="5")
    assert first.summary.completed == 1
    report = workspace / "audiocompose" / variant / "compose-report.toml"
    report.write_text(
        report.read_text(encoding="utf-8").replace(
            "failed = 0", 'failed = 0\nprogress_error = "older report issue"'
        )
        + '\n[[item]]\nid = "chapter-0006"\nstatus = "written"\n'
        + 'output = "chapter-0006.wav"\nrender_plan_id = "sha256:'
        + "0" * 64
        + '"\n',
        encoding="utf-8",
    )

    result = compose_bundle_batch(workspace, chapters="5")

    assert result.summary.skipped_complete == 1
    assert result.variants[0].final_compose_status == "complete"
    assert result.variants[0].status == "skipped_complete"


def test_batch_compose_resumes_matching_outputs_with_oversized_voice_report(
    tmp_path: Path,
) -> None:
    import hashlib
    import json

    import numpy as np
    from renderplan import (
        Producer,
        RenderManifest,
        SpeechArtifact,
        load_plan,
        load_renderplan_set,
        save_manifest,
    )

    from audiocompose.variants import MAX_METADATA_BYTES
    from audiocompose.wav import write_wav

    workspace, variant = two_chapter_book(tmp_path)
    variant_dir = workspace / "renderplan" / variant
    plan_set = load_renderplan_set(variant_dir / "renderplan-set.toml")
    chapter = next(item for item in plan_set.chapters if item.id == "chapter-0006")
    plan = load_plan(variant_dir / chapter.renderplan)
    render_dir = workspace / "voicerender" / variant / chapter.id
    render_dir.mkdir(parents=True)
    speech_artifacts = []
    for speech in plan.speech:
        wav_path = render_dir / speech.wav
        write_wav(wav_path, np.zeros(32, dtype=np.float32), 16_000)
        speech_artifacts.append(
            SpeechArtifact(
                segment_number=speech.number,
                segment_id=speech.segment_id or speech.computed_id(),
                wav=speech.wav,
                sha256="sha256:" + hashlib.sha256(wav_path.read_bytes()).hexdigest(),
                frames=32,
                sample_rate=16_000,
                channels=1,
            )
        )
    manifest = RenderManifest(
        render_plan_id=plan.plan_id or plan.computed_id(),
        speech=tuple(speech_artifacts),
        complete=True,
        producer=Producer(name="voicerender", version="0.2.12"),
    ).with_identity()
    save_manifest(manifest, render_dir / "render-manifest.toml")
    (render_dir / "render-diagnostics.json").write_text(
        json.dumps(
            {
                "schema": "voicerender.render-diagnostics.v1",
                "audio_artifact_policy": "voicerender.preserve-silence.v3",
                "render_plan_id": plan.plan_id or plan.computed_id(),
                "emphasis_policy": "reject",
                "pending_composition": False,
                "deferred_controls": [],
                "warnings": [],
            }
        ),
        encoding="utf-8",
    )

    first = compose_bundle_batch(workspace, chapters="5")
    assert first.summary.completed == 1
    report = workspace / "voicerender" / variant / "voicerender-report.toml"
    report.write_bytes(b"x" * (MAX_METADATA_BYTES + 1))

    resumed = compose_bundle_batch(workspace)

    assert resumed.exit_code == 0
    assert resumed.summary.completed == 1
    assert resumed.variants[0].status == "complete"
    assert resumed.variants[0].initial_render_status == "complete"
    assert resumed.variants[0].render_error is None
    assert resumed.variants[0].render_warning is not None
    assert "ignored because all selected RenderManifests and diagnostics" in (
        resumed.variants[0].render_warning or ""
    )
    compose_report = workspace / "audiocompose" / variant / "compose-report.toml"
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib

    report_items = {
        item["id"]: item for item in tomllib.loads(compose_report.read_text()).get("item", [])
    }
    assert report_items["chapter-0005"]["status"] == "reused"
    assert report_items["chapter-0006"]["status"] == "written"
    assert (workspace / "audiocompose" / variant / "chapter-0006.wav").is_file()


def test_batch_converges_after_real_voicerender_handoff_repair(tmp_path: Path, capsys) -> None:
    import hashlib
    import json
    from dataclasses import replace

    import numpy as np
    from renderplan import Producer, load_manifest, save_manifest

    from audiocompose import compose_book
    from audiocompose.cli import main
    from audiocompose.variants import _inspect_bundle_variants
    from audiocompose.wav import write_wav

    workspace, variant = two_chapter_book(tmp_path)
    render_dir = workspace / "voicerender" / variant / "chapter-0005"
    manifest_path = render_dir / "render-manifest.toml"
    diagnostics_path = render_dir / "render-diagnostics.json"
    diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
    diagnostics["audio_artifact_policy"] = "voicerender.raw-synthesis.v2"
    diagnostics_path.write_text(json.dumps(diagnostics), encoding="utf-8")

    failed = compose_book(workspace, variant=variant, chapters="5")
    assert failed.exit_code == 2
    assert failed.outcomes[0].error_code == "handoff.voicerender_rerender_required"
    output_dir = workspace / "audiocompose" / variant
    assert not (output_dir / "chapter-0005.wav").exists()
    assert not (output_dir / "chapter-0005.audiojob").exists()

    command = ["bundle", "compose", str(workspace), "--chapters", "5"]
    assert main(command) == 0
    human_output = capsys.readouterr().out
    assert "recovery: rerender" in human_output
    assert "required audio policy: voicerender.preserve-silence.v3" in human_output
    assert "required VoiceRender: >=0.2.12,<0.3" in human_output

    assert main([*command, "--json"]) == 0
    blocked = json.loads(capsys.readouterr().out)
    blocked_variant = blocked["variants"][0]
    assert blocked_variant["status"] == "skipped_not_ready"
    assert blocked_variant["recovery_action"] == "rerender"
    assert blocked_variant["automatic_convergence_safe"]
    assert blocked_variant["required_audio_artifact_policy"] == "voicerender.preserve-silence.v3"
    assert blocked_variant["required_voicerender"] == ">=0.2.12,<0.3"
    assert blocked_variant["initial_render_status"] == "incompatible"
    assert not (output_dir / "chapter-0005.wav").exists()

    old_manifest = load_manifest(manifest_path)
    artifact = old_manifest.speech[0]
    wav_path = render_dir / artifact.wav
    samples = np.full(1600, 0.05, dtype=np.float32)
    write_wav(wav_path, samples, 16_000)
    rerendered_artifact = replace(
        artifact,
        sha256="sha256:" + hashlib.sha256(wav_path.read_bytes()).hexdigest(),
        frames=len(samples),
        sample_rate=16_000,
        channels=1,
    )
    rerendered_manifest = replace(
        old_manifest,
        speech=(rerendered_artifact,),
        producer=Producer(name="voicerender", version="0.2.12"),
        manifest_id=None,
    ).with_identity()
    save_manifest(rerendered_manifest, manifest_path)
    diagnostics["audio_artifact_policy"] = "voicerender.preserve-silence.v3"
    diagnostics_path.write_text(json.dumps(diagnostics), encoding="utf-8")

    repaired = _inspect_bundle_variants(workspace, chapter_selector="5").variants[0]
    assert repaired.render_status == "complete"
    assert repaired.compose_status == "stale"
    assert repaired.recovery_action == "recompose"
    assert repaired.automatic_convergence_safe
    assert repaired.ready_to_compose

    assert main([*command, "--json"]) == 0
    converged = json.loads(capsys.readouterr().out)
    converged_variant = converged["variants"][0]
    assert converged["force"] is False
    assert converged["summary"]["completed"] == 1
    assert converged_variant["initial_state"] == "stale"
    assert converged_variant["initial_recovery_action"] == "recompose"
    assert converged_variant["status"] == "complete"
    assert converged_variant["final_state"] == "complete"
    assert converged_variant["recovery_action"] is None
    assert not converged_variant["automatic_convergence_safe"]
    assert (output_dir / "chapter-0005.wav").is_file()
    assert (output_dir / "chapter-0005.audiojob").is_dir()
    final_variant = _inspect_bundle_variants(workspace, chapter_selector="5").variants[0]
    assert final_variant.state == "complete"
    assert final_variant.recovery_action is None


@pytest.mark.parametrize("kind", ["book", "document"])
@pytest.mark.parametrize(
    ("requested", "expected"),
    [(None, False), (True, True), (False, False)],
)
def test_bundle_facade_routes_collect_metrics_with_off_default(
    tmp_path: Path, monkeypatch, kind: str, requested: bool | None, expected: bool
) -> None:
    import audiocompose.book as book_module
    import audiocompose.bundle as bundle_module
    import audiocompose.document as document_module
    from audiocompose.bundle import BundleComposeOptions, compose_bundle

    captured = {}
    monkeypatch.setattr(
        bundle_module,
        "load_bundle_identity",
        lambda _: SimpleNamespace(kind=kind, root=tmp_path),
    )

    def fake_compose(*args, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(exit_code=0)

    monkeypatch.setattr(book_module, "compose_book", fake_compose)
    monkeypatch.setattr(document_module, "compose_document", fake_compose)
    compose_bundle(
        tmp_path,
        variant="variant-a",
        options=BundleComposeOptions(
            collect_metrics=requested,
            terminal_padding_policy="retain_exact_zero_suffix",
        ),
    )
    assert captured["options"].collect_metrics is expected
    assert captured["terminal_padding_policy"] == "retain_exact_zero_suffix"
