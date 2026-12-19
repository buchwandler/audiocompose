from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path
from typing import Any

from ._cli_progress import CliProgressRenderer
from ._version import __version__
from .analysis import ActivityConfig, ActivityReport, analyze_activity, measure_gap_near
from .composer import Composer
from .errors import AudioComposeError
from .job import validate_clip_geometry
from .model import AudioClip, AudioJob, CompositionResult, OutputPolicy, Silence
from .wav import _write_prepared_wav, read_wav, wav_info


def _add_json(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--json", action="store_true", help="write machine-readable JSON")


def _add_progress(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--progress",
        choices=("auto", "always", "never"),
        default="auto",
        help="render progress to stderr (default: auto)",
    )


def _add_collect_metrics(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--collect-metrics",
        dest="collect_metrics",
        action="store_true",
        help="collect optional loudness diagnostics",
    )
    group.add_argument(
        "--no-collect-metrics",
        dest="collect_metrics",
        action="store_false",
        help="skip optional loudness diagnostics",
    )
    parser.set_defaults(collect_metrics=None)


def _add_analysis_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--frame-ms", type=float, default=20.0)
    parser.add_argument("--hop-ms", type=float, default=5.0)
    parser.add_argument("--active-threshold-dbfs", type=float, default=-40.0)
    parser.add_argument("--release-threshold-dbfs", type=float, default=-45.0)
    parser.add_argument("--min-active-ms", type=float, default=30.0)
    parser.add_argument("--min-gap-ms", type=float, default=60.0)
    parser.add_argument("--near-marker")
    parser.add_argument("--window-ms", type=float, default=500.0)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="audiocompose", description="Compose declarative AudioJob bundles"
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate")
    validate.add_argument("manifest")
    _add_json(validate)

    inspect = subparsers.add_parser("inspect")
    inspect.add_argument("manifest")
    _add_json(inspect)

    compose = subparsers.add_parser("compose")
    compose.add_argument("manifest")
    compose.add_argument("output")
    _add_json(compose)
    _add_progress(compose)

    timeline = subparsers.add_parser("timeline")
    timeline.add_argument("manifest")
    _add_json(timeline)

    compose_renderplan = subparsers.add_parser(
        "compose-renderplan", help="verify and directly compose a RenderPlan and RenderManifest"
    )
    compose_renderplan.add_argument("plan", help="shared RenderPlan TOML file")
    compose_renderplan.add_argument(
        "--manifest", help="RenderManifest TOML (defaults inside render-dir)"
    )
    compose_renderplan.add_argument(
        "--render-dir", required=True, help="directory containing speech WAVs"
    )
    compose_renderplan.add_argument(
        "--media-root", help="base directory for relative external AudioItems"
    )
    compose_renderplan.add_argument("--output", required=True, help="final output WAV path")
    compose_renderplan.add_argument(
        "--emphasis-policy",
        choices=("segment_fallback", "strict"),
        default="segment_fallback",
        help="partial-span emphasis policy (default: segment_fallback)",
    )
    compose_renderplan.add_argument(
        "--terminal-padding-policy",
        choices=("preserve", "remove_exact_zero_suffix", "retain_exact_zero_suffix"),
        default="retain_exact_zero_suffix",
        help="terminal zero-suffix policy (default: retain_exact_zero_suffix)",
    )
    compose_renderplan.add_argument(
        "--save-audiojob", help="optional directory for saving the intermediate AudioJob"
    )
    compose_renderplan.add_argument("--sample-rate", type=int)
    compose_renderplan.add_argument("--clip-policy", choices=("clamp", "warn", "error"))
    compose_renderplan.add_argument("--target-lufs", type=float)
    compose_renderplan.add_argument("--true-peak-ceiling-dbtp", type=float)
    compose_renderplan.add_argument("--peak-policy", choices=("reduce_gain", "error"))
    _add_collect_metrics(compose_renderplan)
    compose_renderplan.add_argument(
        "--explain", action="store_true", help="print ordered RenderPlan provenance"
    )
    _add_json(compose_renderplan)

    _add_progress(compose_renderplan)
    bundle = subparsers.add_parser("bundle", help="Compose an SSMD bundle")
    bundle_commands = bundle.add_subparsers(dest="bundle_command", required=True)
    bundle_compose = bundle_commands.add_parser(
        "compose", help="Compose a rendered SSMD bundle variant"
    )
    bundle_compose.add_argument("bundle", help=".ssmd-bundle workspace root")
    bundle_compose.add_argument(
        "--variant",
        default=None,
        help=(
            "exact variant to compose alone; omit for state-aware batch composition of "
            "compose-ready variants with open work (batch --force includes complete variants)"
        ),
    )
    bundle_compose.add_argument("--chapters", default="all")
    bundle_compose.add_argument("--pauses")
    bundle_compose.add_argument("--renderplan-root")
    bundle_compose.add_argument("--voicerender-root")
    bundle_compose.add_argument("--output-root")
    bundle_compose.add_argument("--media-root")
    bundle_compose.add_argument(
        "--emphasis-policy", choices=("segment_fallback", "strict"), default="segment_fallback"
    )
    bundle_compose.add_argument(
        "--terminal-padding-policy",
        choices=("preserve", "remove_exact_zero_suffix", "retain_exact_zero_suffix"),
        default="retain_exact_zero_suffix",
        help="terminal zero-suffix policy (default: retain_exact_zero_suffix)",
    )
    bundle_compose.add_argument("--sample-rate", type=int)
    bundle_compose.add_argument("--clip-policy", choices=("clamp", "warn", "error"))
    bundle_compose.add_argument("--target-lufs", type=float)
    bundle_compose.add_argument("--true-peak-ceiling-dbtp", type=float)
    bundle_compose.add_argument("--peak-policy", choices=("reduce_gain", "error"))
    _add_collect_metrics(bundle_compose)
    bundle_compose.add_argument(
        "--save-audiojobs",
        help="save intermediate AudioJobs (batch mode namespaces this root by variant)",
    )
    bundle_compose.add_argument("--force", action="store_true")
    bundle_compose.add_argument("--fail-fast", action="store_true")
    _add_json(bundle_compose)
    _add_progress(bundle_compose)

    bundle_variants = bundle_commands.add_parser(
        "variants",
        help="Discover existing bundle variants and their render/composition state",
        description=(
            "List RenderPlan variant directories without rendering, composing, or modifying the bundle."
        ),
    )
    bundle_variants.add_argument("bundle", help=".ssmd-bundle workspace root")
    bundle_variants.add_argument("--renderplan-root", help="override RenderPlan variants root")
    bundle_variants.add_argument("--voicerender-root", help="override VoiceRender output root")
    bundle_variants.add_argument("--output-root", help="override AudioCompose output root")
    bundle_variants.add_argument(
        "--terminal-padding-policy",
        choices=("preserve", "remove_exact_zero_suffix", "retain_exact_zero_suffix"),
        help="compare composition readiness against this terminal zero-suffix policy",
    )
    _add_json(bundle_variants)
    analyze = subparsers.add_parser("analyze")
    analyze.add_argument("input")
    _add_analysis_options(analyze)
    _add_json(analyze)

    report = subparsers.add_parser("report")
    report.add_argument("input")
    report.add_argument("-o", "--output", required=True)
    _add_analysis_options(report)

    return parser


def _analysis_config(args: argparse.Namespace) -> ActivityConfig:
    return ActivityConfig(
        frame_ms=args.frame_ms,
        hop_ms=args.hop_ms,
        active_threshold_dbfs=args.active_threshold_dbfs,
        release_threshold_dbfs=args.release_threshold_dbfs,
        min_active_ms=args.min_active_ms,
        min_gap_ms=args.min_gap_ms,
    )


def _report_dict(report: ActivityReport) -> dict[str, Any]:
    def gap_dict(gap: Any) -> dict[str, Any]:
        return {
            "start_sample": gap.start_sample,
            "end_sample": gap.end_sample,
            "duration_samples": gap.duration_samples,
            "duration_seconds": report.seconds(gap.duration_samples),
        }

    return {
        "sample_rate": report.sample_rate,
        "frames": report.frames,
        "duration_seconds": report.duration_seconds,
        "activity": [
            {
                "start_sample": region.start_sample,
                "end_sample": region.end_sample,
                "duration_samples": region.duration_samples,
                "rms_dbfs": region.rms_dbfs,
                "peak_dbfs": region.peak_dbfs,
            }
            for region in report.activity
        ],
        "gaps": [gap_dict(gap) for gap in report.gaps],
        "leading_gap": gap_dict(report.leading_gap) if report.leading_gap else None,
        "trailing_gap": gap_dict(report.trailing_gap) if report.trailing_gap else None,
    }


def _load_input(
    path: str,
) -> tuple[Any, int, AudioJob | None, CompositionResult | None]:
    if Path(path).suffix.lower() == ".wav":
        audio, sample_rate = read_wav(path)
        return audio, sample_rate, None, None
    job = AudioJob.load(path, verify_sources=False)
    result = Composer().compose(job)
    return result.audio, result.sample_rate, job, result


def _inspect(job: AudioJob) -> dict[str, Any]:
    clips = [item for item in job.items if isinstance(item, AudioClip)]
    silence = [item for item in job.items if isinstance(item, Silence)]
    loaded = [(item, *item.source.load()) for item in clips]
    for item, audio, _ in loaded:
        validate_clip_geometry(item, audio)
    rates = sorted({rate for _, _, rate in loaded})
    operations = sorted({operation.type for item in clips for operation in item.operations})
    raw_duration = sum(len(audio) / rate for _, audio, rate in loaded) + sum(
        item.seconds for item in silence
    )
    return {
        "job_id": job.job_id,
        "producer": dict(job.producer),
        "clips": len(clips),
        "silence": len(silence),
        "source_sample_rates": rates,
        "operations": operations,
        "expected_output_rate": job.output.sample_rate,
        "total_raw_duration": raw_duration,
        "loudness": {
            "target_lufs": job.output.loudness.target_lufs,
            "true_peak_ceiling_dbtp": job.output.loudness.true_peak_ceiling_dbtp,
        },
    }


def _timeline(job: AudioJob) -> dict[str, Any]:
    result = Composer().compose(job)
    return {
        "sample_rate": result.sample_rate,
        "items": [
            {
                "id": item.item_id,
                "kind": item.kind,
                "start_sample": item.start_sample,
                "end_sample": item.end_sample,
            }
            for item in result.items
        ],
        "markers": [
            {
                "id": marker.id,
                "item_id": marker.item_id,
                "sample_offset": marker.sample_offset,
                "name": marker.name,
            }
            for marker in result.markers
        ],
        "spans": [
            {
                "item_id": span.item_id,
                "source_start": span.source_start,
                "source_end": span.source_end,
                "sample_start": span.sample_start,
                "sample_end": span.sample_end,
            }
            for span in result.spans
        ],
    }


def _output_policy_from_args(args: argparse.Namespace) -> OutputPolicy:
    from .book import BookComposeOptions, default_book_output_policy

    return default_book_output_policy(
        BookComposeOptions(
            sample_rate=args.sample_rate,
            clip_policy=args.clip_policy,
            target_lufs=args.target_lufs,
            true_peak_ceiling_dbtp=args.true_peak_ceiling_dbtp,
            peak_policy=args.peak_policy,
            collect_metrics=args.collect_metrics,
        )
    )


def _renderplan_diagnostic_dict(diagnostic: Any) -> dict[str, Any]:
    return {
        "code": diagnostic.code,
        "severity": diagnostic.severity.value,
        **dict(diagnostic.context),
        "message": diagnostic.message,
    }


def _print_renderplan_explanation(
    plan_id: str, manifest_id: str, timeline: list[dict[str, Any]]
) -> None:
    print(f"RenderPlan: {plan_id}")
    print(f"RenderManifest: {manifest_id}")
    for index, item in enumerate(timeline, start=1):
        kind = item["kind"]
        duration = item["duration_seconds"]
        label = item.get("render_manifest.wav", item.get("renderplan.audio.src", ""))
        print(f"{index:06d} {kind:<12} {duration:.3f}s  {label}")
        if "renderplan.segment_id" in item:
            print(f"       segment: {item['renderplan.segment_id']}")
        if "renderplan.source" in item:
            spans = item["renderplan.source"]
            rendered = ", ".join(
                f"{span['locator']}[{span['start']}:{span['end']}]" for span in spans
            )
            print(f"       source:  {rendered}")
        if "renderplan.pause_reason" in item:
            print(f"       reason:  {item['renderplan.pause_reason']}")
        if "renderplan.audio.options" in item and item["renderplan.audio.options"]:
            print(f"       options: {item['renderplan.audio.options']}")


def _svg_report(audio: Any, report: ActivityReport, job: AudioJob | None) -> str:
    width = 1000
    height = 260
    scale = width / max(1, len(audio))
    lines: list[str] = [f'<svg viewBox="0 0 {width} {height}" role="img">']
    lines.append('<rect width="100%" height="100%" fill="white"/>')
    for gap in report.gaps:
        x = gap.start_sample * scale
        w = max(1.0, gap.duration_samples * scale)
        lines.append(f'<rect x="{x:.2f}" y="20" width="{w:.2f}" height="180" fill="#fee2e2"/>')
    if len(audio):
        step = max(1, len(audio) // width)
        points = []
        for index in range(0, len(audio), step):
            values = audio[index : index + step]
            points.append(f"{index * scale:.2f},{130 - float(max(abs(values))) * 100:.2f}")
        lines.append(
            f'<polyline points="{" ".join(points)}" fill="none" stroke="#1d4ed8" stroke-width="1"/>'
        )
    for region in report.activity:
        x = region.start_sample * scale
        w = max(1.0, region.duration_samples * scale)
        lines.append(f'<rect x="{x:.2f}" y="205" width="{w:.2f}" height="20" fill="#86efac"/>')
    lines.append("</svg>")
    payload = json.dumps(_report_dict(report), indent=2, sort_keys=True)
    title = "AudioCompose activity report"
    if job is not None:
        title += f" ({job.job_id})"
    return (
        '<!doctype html><html><head><meta charset="utf-8"><title>'
        + html.escape(title)
        + "</title></head><body>"
        + f"<h1>{html.escape(title)}</h1>"
        + "<p>Green regions are detected audio activity. Red regions are acoustic gaps.</p>"
        + "<section>"
        + "".join(lines)
        + "</section><pre>"
        + html.escape(payload)
        + "</pre></body></html>\n"
    )


def _print_bundle_variants(result: Any) -> None:
    print("AudioCompose bundle variants")
    print(f"  bundle:       {result.bundle}")
    print(f"  kind:         {result.kind}")
    print(f"  renderplans:  {result.renderplan_root}")
    print(f"  voicerender:  {result.voicerender_root}")
    print(f"  output:       {result.output_root}")
    print(f"  variants:     {len(result.variants)}")
    if not result.variants:
        print("No RenderPlan variants found.")
        return

    name_width = max(32, max(len(variant.name) for variant in result.variants))
    print()
    print(f"{'VARIANT':<{name_width}}  {'PLAN':<7}  {'RENDER':<12}  {'COMPOSE':<13}  STATE")
    for variant in result.variants:
        print(
            f"{variant.name:<{name_width}}  {variant.plan_status:<7}  "
            f"{variant.render_status:<12}  {variant.compose_status:<13}  {variant.state}"
        )
        if variant.render_warning:
            print(f"  render warning: {variant.render_warning}")
        if variant.total_units:
            print(
                f"  {variant.name}: render {variant.rendered_units}/{variant.total_units} "
                f"{variant.unit_kind}; compose {variant.composed_units}/{variant.total_units} "
                f"{variant.unit_kind}"
            )
        for label, error in (
            ("Invalid variant", variant.validation_error),
            ("Render status", variant.render_error),
            ("Composition status", variant.compose_error),
        ):
            if error:
                print(f"  {label}: {variant.name}")
                print(f"    error: {error}")

        if variant.recovery_action:
            print(f"  recovery: {variant.recovery_action}")
            if variant.recovery_reason:
                print(f"    reason: {variant.recovery_reason}")
            if variant.automatic_convergence_safe:
                print("    automatic convergence: safe")
            if variant.required_audio_artifact_policy:
                print(f"    required audio policy: {variant.required_audio_artifact_policy}")
            if variant.required_voicerender:
                print(f"    required VoiceRender: {variant.required_voicerender}")


class _BundleProgressAdapter:
    """Route unchanged progress events and expose batch variant context."""

    def __init__(self, renderer: CliProgressRenderer, kind: str) -> None:
        self.renderer = renderer
        self.kind = kind

    def set_context(self, context: str | None) -> None:
        self.renderer.set_context(context)

    def __call__(self, event: Any) -> None:
        if self.kind == "book":
            self.renderer.on_book_progress(event)
        else:
            self.renderer.on_composition_progress(event)


def _print_bundle_batch_result(result: Any) -> None:
    summary = result.summary
    print("AudioCompose bundle compose")
    print("  mode:          batch")
    print(f"  bundle:        {result.bundle}")
    print(f"  kind:          {result.kind or 'unknown'}")
    if result.renderplan_root is not None:
        print(f"  renderplans:   {result.renderplan_root}")
    if result.voicerender_root is not None:
        print(f"  voicerender:   {result.voicerender_root}")
    if result.output_root is not None:
        print(f"  output:        {result.output_root}")
    print(f"  discovered:    {summary.discovered}")
    print(f"  compose-ready: {summary.compose_ready}")
    print(f"  scheduled:     {summary.scheduled}")
    print(f"  attempted:     {summary.attempted}")
    print(f"  skipped:       {summary.skipped_complete} complete")
    print(f"  blocked:       {summary.skipped_not_ready} not ready")

    blocked_with_errors = any(
        outcome.status == "skipped_not_ready"
        and (
            outcome.validation_error
            or outcome.render_error
            or outcome.compose_error
            or outcome.initial_render_status in {"unknown", "failed"}
        )
        for outcome in result.variants
    )
    if summary.discovered == 0 and result.error_message is None:
        print("No variants found; nothing to do.")
    elif (
        summary.scheduled == 0
        and summary.compose_ready > 0
        and summary.skipped_complete == summary.compose_ready
        and summary.invalid == 0
    ):
        print("All compose-ready variants are already complete; nothing to do.")
    elif summary.compose_ready == 0 and summary.discovered > 0:
        if blocked_with_errors:
            print("No variants are currently ready to compose.")
            print(
                "One or more variants are blocked by render-handoff validation errors; see details below."
            )
        else:
            print("No variants are currently ready to compose; nothing to do.")
    selected_index = 0
    for outcome in result.variants:
        if outcome.selected:
            selected_index += 1
            prefix = f"[{selected_index}/{summary.scheduled}]"
        else:
            prefix = "[--]"
        print(f"\n{prefix} {outcome.name} ({outcome.initial_state})")
        print(f"  status: {outcome.status}")
        if outcome.attempt_status is not None:
            print(f"  attempt: {outcome.attempt_status}")
        if outcome.final_state is not None:
            print(f"  final: {outcome.final_state}")
        if outcome.status == "skipped_not_ready":
            render_status = outcome.final_render_status or outcome.initial_render_status
            compose_status = outcome.final_compose_status or outcome.initial_compose_status
            print(f"  render: {render_status}")
            print(f"  compose: {compose_status}")
            print(f"  ready: {'yes' if outcome.ready_to_compose else 'no'}")
        if outcome.error_message:
            print(f"  error: {outcome.error_message}")
        if outcome.validation_error:
            print(f"  validation error: {outcome.validation_error}")
        if outcome.render_error:
            print(f"  render error: {outcome.render_error}")
        if getattr(outcome, "render_warning", None):
            print(f"  render warning: {outcome.render_warning}")
        if outcome.compose_error:
            print(f"  compose error: {outcome.compose_error}")
        recovery_action = getattr(outcome, "recovery_action", None)
        if recovery_action:
            print(f"  recovery: {recovery_action}")
        elif getattr(outcome, "initial_recovery_action", None) and outcome.status == "complete":
            print(f"  recovery: {outcome.initial_recovery_action} completed")
        recovery_reason = getattr(outcome, "recovery_reason", None) or getattr(
            outcome, "initial_recovery_reason", None
        )
        if recovery_reason and recovery_action:
            print(f"  recovery reason: {recovery_reason}")
        convergence_safe = getattr(outcome, "automatic_convergence_safe", False) or getattr(
            outcome, "initial_automatic_convergence_safe", False
        )
        if convergence_safe:
            print("  automatic convergence: safe")
        required_policy = getattr(outcome, "required_audio_artifact_policy", None) or getattr(
            outcome, "initial_required_audio_artifact_policy", None
        )
        if required_policy:
            print(f"  required audio policy: {required_policy}")
        required_voicerender = getattr(outcome, "required_voicerender", None) or getattr(
            outcome, "initial_required_voicerender", None
        )
        if required_voicerender:
            print(f"  required VoiceRender: {required_voicerender}")
        if outcome.result is not None and result.kind == "book":
            value = outcome.result.value
            print(f"  written: {getattr(value, 'written', 0)}")
            print(f"  reused:  {getattr(value, 'reused', 0)}")

    if result.error_message:
        print(f"\nBatch error ({result.error_code or 'compose.error'}): {result.error_message}")
    print("\nAudioCompose batch summary")
    print(f"  completed:        {summary.completed}")
    print(f"  partial:          {summary.partial}")
    print(f"  failed:           {summary.failed}")
    print(f"  skipped complete: {summary.skipped_complete}")
    print(f"  not ready:        {summary.skipped_not_ready}")
    print(f"  invalid:          {summary.invalid}")
    print(f"  not attempted:    {summary.not_attempted}")


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    progress_renderer: CliProgressRenderer | None = None
    batch_mode = False
    callback: Any = None
    if args.command in {"compose", "compose-renderplan"}:
        command = "renderplan" if args.command == "compose-renderplan" else "compose"
        progress_renderer = CliProgressRenderer(
            mode=args.progress, json_mode=getattr(args, "json", False), command=command
        )
    try:
        if args.command == "bundle" and args.bundle_command == "variants":
            from .variants import list_bundle_variants

            variants_result = list_bundle_variants(
                args.bundle,
                renderplan_root=args.renderplan_root,
                voicerender_root=args.voicerender_root,
                output_root=args.output_root,
                terminal_padding_policy=args.terminal_padding_policy,
            )
            if args.json:
                print(json.dumps(variants_result.to_dict(), indent=2, sort_keys=True))
            else:
                _print_bundle_variants(variants_result)
            return 0
        elif args.command == "bundle" and args.bundle_command == "compose":
            from .bundle import BundleComposeOptions, compose_bundle
            from .bundle_batch import compose_bundle_batch
            from .bundle_contract import load_bundle_identity

            if args.variant is None:
                batch_mode = True
                bundle_kind = None
                try:
                    bundle_kind = load_bundle_identity(args.bundle).kind
                except (AudioComposeError, ValueError, OSError):
                    pass
                callback = None
                if bundle_kind is not None:
                    progress_renderer = CliProgressRenderer(
                        mode=args.progress,
                        json_mode=args.json,
                        command="book" if bundle_kind == "book" else "compose",
                    )
                    progress_renderer.set_phase("preparing bundle")
                    if progress_renderer.enabled:
                        callback = _BundleProgressAdapter(progress_renderer, bundle_kind)
                batch_result = compose_bundle_batch(
                    args.bundle,
                    chapters=args.chapters,
                    pauses=args.pauses,
                    renderplan_root=args.renderplan_root,
                    voicerender_root=args.voicerender_root,
                    output_root=args.output_root,
                    media_root=args.media_root,
                    emphasis_policy=args.emphasis_policy,
                    terminal_padding_policy=args.terminal_padding_policy,
                    sample_rate=args.sample_rate,
                    clip_policy=args.clip_policy,
                    target_lufs=args.target_lufs,
                    true_peak_ceiling_dbtp=args.true_peak_ceiling_dbtp,
                    peak_policy=args.peak_policy,
                    collect_metrics=args.collect_metrics,
                    save_audiojobs=args.save_audiojobs,
                    force=args.force,
                    fail_fast=args.fail_fast,
                    on_progress=callback,
                )
                if progress_renderer is not None:
                    progress_renderer.finish(success=batch_result.exit_code == 0)
                if args.json:
                    print(json.dumps(batch_result.to_dict(), indent=2, sort_keys=True))
                else:
                    _print_bundle_batch_result(batch_result)
                return batch_result.exit_code

            bundle_kind = load_bundle_identity(args.bundle).kind
            progress_renderer = CliProgressRenderer(
                mode=args.progress,
                json_mode=args.json,
                command="book" if bundle_kind == "book" else "compose",
            )
            progress_renderer.set_phase("preparing bundle")
            options = BundleComposeOptions(
                chapters=args.chapters,
                pauses=args.pauses,
                renderplan_root=args.renderplan_root,
                voicerender_root=args.voicerender_root,
                output_root=args.output_root,
                media_root=args.media_root,
                emphasis_policy=args.emphasis_policy,
                terminal_padding_policy=args.terminal_padding_policy,
                sample_rate=args.sample_rate,
                clip_policy=args.clip_policy,
                target_lufs=args.target_lufs,
                true_peak_ceiling_dbtp=args.true_peak_ceiling_dbtp,
                peak_policy=args.peak_policy,
                collect_metrics=args.collect_metrics,
                save_audiojobs=args.save_audiojobs,
                force=args.force,
                fail_fast=args.fail_fast,
            )
            callback = None
            if progress_renderer.enabled:
                callback = (
                    progress_renderer.on_book_progress
                    if bundle_kind == "book"
                    else progress_renderer.on_composition_progress
                )
            identity_result = compose_bundle(
                args.bundle, variant=args.variant, options=options, on_progress=callback
            )
            result = identity_result.value
            if progress_renderer is not None:
                progress_renderer.finish(success=identity_result.exit_code == 0)
            if args.json:
                print(json.dumps(identity_result.to_dict(), indent=2, sort_keys=True))
            else:
                print("AudioCompose bundle compose")
                print(f"  kind:      {identity_result.kind}")
                print(f"  workspace: {result.workspace}")
                print(f"  variant:   {args.variant}")
                if identity_result.kind == "book":
                    print(f"  selected:  {result.requested}")
                    print(f"  output:    {result.output_variant_dir}")
                    for item in result.outcomes:
                        print(f"[{item.index}/{result.requested}] {item.id}: {item.status}")
                    print("AudioCompose summary")
                    print(f"  requested: {result.requested}")
                    print(f"  written:   {result.written}")
                    print(f"  reused:    {result.reused}")
                    print(f"  failed:    {result.failed}")
                    print(f"  skipped:   {result.skipped}")
                else:
                    print("  selected:  1")
                    print(f"  output:    {result.output}")
                    print(f"  status:    {result.status}")
                print(f"  report:      {result.report_path}")
            return identity_result.exit_code
        elif args.command == "compose-renderplan":
            import audiocompose

            if progress_renderer is not None:
                progress_renderer.set_phase("preparing handoff")
            api_result = audiocompose.compose_renderplan(
                args.plan,
                render_dir=args.render_dir,
                output=args.output,
                manifest=args.manifest,
                media_root=args.media_root,
                output_policy=_output_policy_from_args(args),
                save_audiojob=args.save_audiojob,
                emphasis_policy=args.emphasis_policy,
                terminal_padding_policy=args.terminal_padding_policy,
                on_progress=(
                    progress_renderer.on_composition_progress
                    if progress_renderer is not None and progress_renderer.enabled
                    else None
                ),
            )
            if progress_renderer is not None and progress_renderer.enabled:
                progress_renderer.set_phase("verifying output")
                output_info = wav_info(api_result.output)
                if (
                    output_info.sample_rate != api_result.sample_rate
                    or output_info.frames != api_result.frames
                ):
                    raise AudioComposeError("written output failed geometry verification")
                progress_renderer.finish(success=True)
            timeline = [dict(item) for item in api_result.timeline]
            diagnostics = [
                _renderplan_diagnostic_dict(diagnostic) for diagnostic in api_result.diagnostics
            ]
            result = {
                "composed": True,
                "output": str(api_result.output),
                "plan_id": api_result.plan_id,
                "manifest_id": api_result.manifest_id,
                "sample_rate": api_result.sample_rate,
                "frames": api_result.frames,
                "duration_seconds": api_result.duration_seconds,
                "timeline": timeline,
                "emphasis_policy": args.emphasis_policy,
                "terminal_padding_policy": args.terminal_padding_policy,
                "runtime": dict(getattr(api_result, "runtime", {})),
                "diagnostics": diagnostics,
            }
            if api_result.audiojob is not None:
                result["audiojob"] = str(api_result.audiojob)
            if args.json:
                print(json.dumps(result, indent=2, sort_keys=True))
            else:
                print(f"wrote {api_result.output} ({api_result.duration_seconds:.3f}s)")
                for diagnostic in diagnostics:
                    print(f"warning: {diagnostic['message']}")
                if args.explain:
                    _print_renderplan_explanation(
                        result["plan_id"], result["manifest_id"], timeline
                    )
        elif args.command == "validate":
            validated_job = AudioJob.load(args.manifest)
            result = {
                "valid": True,
                "format": "audiojob",
                "schema_version": validated_job.schema_version,
                "job_id": validated_job.job_id,
            }
            if args.json:
                print(json.dumps(result, indent=2, sort_keys=True))
            else:
                print(f"valid AudioJob: {args.manifest}")
        elif args.command == "inspect":
            result = _inspect(AudioJob.load(args.manifest, verify_sources=False))
            print(json.dumps(result, indent=2, sort_keys=True))
        elif args.command == "compose":
            if progress_renderer is not None:
                progress_renderer.set_phase("preparing composition")
            job = AudioJob.load(args.manifest, verify_sources=False)
            compose_progress_callback = (
                progress_renderer.on_composition_progress
                if progress_renderer is not None and progress_renderer.enabled
                else None
            )
            composition = Composer().compose(job, on_progress=compose_progress_callback)
            if progress_renderer is not None:
                progress_renderer.set_phase("writing output")
            output_path = _write_prepared_wav(
                args.output,
                composition.audio,
                composition.sample_rate,
                clip_policy=job.output.clip_policy,
            )
            frames = len(composition.audio)
            sample_rate = composition.sample_rate
            if progress_renderer is not None and progress_renderer.enabled:
                progress_renderer.set_phase("verifying output")
                output_info = wav_info(output_path)
                if output_info.sample_rate != sample_rate or output_info.frames != frames:
                    raise AudioComposeError("written output failed geometry verification")
                frames = output_info.frames
                progress_renderer.finish(success=True)
            result = {
                "composed": True,
                "output": str(output_path),
                "sample_rate": sample_rate,
                "frames": frames,
                "duration_seconds": frames / sample_rate,
                "runtime": dict(composition.runtime),
            }
            if args.json:
                print(json.dumps(result, indent=2, sort_keys=True))
            else:
                print(f"wrote {output_path}")
        elif args.command == "timeline":
            result = _timeline(AudioJob.load(args.manifest, verify_sources=False))
            print(json.dumps(result, indent=2, sort_keys=True))
        elif args.command in {"analyze", "report"}:
            audio, sample_rate, analysis_job, analysis_composition = _load_input(args.input)
            report = analyze_activity(audio, sample_rate, _analysis_config(args))
            if args.command == "analyze":
                result = _report_dict(report)
                if args.near_marker:
                    if analysis_job is None or analysis_composition is None:
                        raise AudioComposeError("--near-marker requires an AudioJob input")
                    marker = next(
                        (
                            marker
                            for marker in analysis_composition.markers
                            if marker.id == args.near_marker
                        ),
                        None,
                    )
                    if marker is None:
                        raise AudioComposeError(f"unknown marker: {args.near_marker}")
                    gap = measure_gap_near(
                        report, marker.sample_offset, search_window_ms=args.window_ms
                    )
                    result["near_marker"] = args.near_marker
                    result["near_gap"] = (
                        _report_dict(
                            ActivityReport(
                                report.sample_rate,
                                report.frames,
                                (),
                                (gap,) if gap else (),
                                gap,
                                gap,
                            )
                        )["leading_gap"]
                        if gap
                        else None
                    )
                print(json.dumps(result, indent=2, sort_keys=True))
            else:
                Path(args.output).write_text(
                    _svg_report(audio, report, analysis_job), encoding="utf-8"
                )
                print(f"wrote {args.output}")
        return 0
    except (AudioComposeError, ValueError, OSError) as exc:
        if progress_renderer is not None:
            progress_renderer.finish(success=False)
        is_variants_json = (
            args.command == "bundle"
            and getattr(args, "bundle_command", None) == "variants"
            and getattr(args, "json", False)
        )
        if batch_mode and getattr(args, "json", False):
            print(
                json.dumps(
                    {
                        "format": "audiocompose-bundle-batch-result",
                        "version": 1,
                        "kind": None,
                        "bundle": str(Path(args.bundle).expanduser()),
                        "renderplan_root": None,
                        "voicerender_root": None,
                        "output_root": None,
                        "force": args.force,
                        "summary": {
                            "discovered": 0,
                            "compose_ready": 0,
                            "scheduled": 0,
                            "attempted": 0,
                            "completed": 0,
                            "partial": 0,
                            "failed": 0,
                            "skipped_complete": 0,
                            "skipped_not_ready": 0,
                            "invalid": 0,
                            "not_attempted": 0,
                        },
                        "variants": [],
                        "error_code": getattr(exc, "code", "bundle.invalid"),
                        "error_message": str(exc),
                        "exit_code": 2,
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
            return 2
        if is_variants_json:
            print(
                json.dumps(
                    {
                        "format": "audiocompose-bundle-variants",
                        "version": 1,
                        "error": str(exc),
                        "error_code": getattr(exc, "code", "bundle.invalid"),
                        "exit_code": 2,
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
        elif getattr(args, "json", False):
            print(
                json.dumps(
                    {
                        "valid": False,
                        "errors": [
                            {"code": getattr(exc, "code", "validation_error"), "message": str(exc)}
                        ],
                    },
                    indent=2,
                ),
                file=sys.stderr,
            )
        else:
            print(f"audiocompose: {exc}", file=sys.stderr)
        return 2
