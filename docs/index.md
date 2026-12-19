# AudioCompose reference

AudioCompose composes completed audio through producer-neutral `AudioJob` values. The repository README describes generic AudioJob workflows and direct RenderPlan composition.

## Single-document RenderPlan composition

`audiocompose.compose_renderplan(...)` is the public package-root API for composing one completed RenderPlan and RenderManifest into a WAV. It validates the handoff and speech artifacts, materializes the generic AudioJob, composes the document, and returns a typed `RenderPlanComposeResult` with output metadata, timeline, and emphasis diagnostics. Other Python orchestration clients do not need to import `audiocompose.integrations`.

```python
import audiocompose

result = audiocompose.compose_renderplan(
    "chapter.renderplan.toml",
    render_dir="render/chapter",
    output="chapter.wav",
    output_policy=audiocompose.OutputPolicy(sample_rate=24000),
)
```

The manifest defaults to `render-manifest.toml` inside `render_dir`; when `media_root` is omitted, relative external media resolves beneath the plan file's parent. `OutputPolicy` carries the existing sample-rate, clipping, and loudness/peak controls, with mono-only output. Emphasis defaults to `segment_fallback`; `strict` rejects partial-span emphasis. Set `save_audiojob` only when the intermediate job should be persisted. The default terminal-padding policy retains at most 150 ms of a provenance-verified exact-zero suffix; use `terminal_padding_policy="preserve"` for rollback. Pause credit is limited to eligible adjacent same-rate speech and is reported in frame-level metadata. See the [direct RenderPlan composition guide](https://github.com/buchwandler/audiocompose#direct-renderplan-composition) for the CLI workflow and full behavior.

## Bundle composition and variant discovery

`audiocompose bundle variants NAME.ssmd-bundle` is a read-only discovery command for both supported SSMD bundle kinds. It lists direct RenderPlan candidates and their plan, VoiceRender, and AudioCompose states, including readiness and stale composition provenance. Invalid candidates are reported without hiding valid siblings; missing stage roots are treated as empty. JSON output is available with `--json`, and `--renderplan-root`, `--voicerender-root`, and `--output-root` select custom stage roots. Discovery does not render or compose, modify the workspace, or require a TTS engine.

```bash
audiocompose bundle variants project.ssmd-bundle
audiocompose bundle variants project.ssmd-bundle --json

# The canonical bundle root may also be addressed from inside the workspace.
cd project.ssmd-bundle
audiocompose bundle variants .
voicerender bundle render .
audiocompose bundle compose .
audiocompose bundle compose . --force
audiocompose bundle compose . --variant narration--<fingerprint>
```

The overall states include `not_rendered`, `render_partial`, `render_incompatible`, `ready`, `complete`, and `stale`, plus error states `invalid`, `render_failed`, `compose_partial`, `compose_failed`, and `unknown`. JSON also exposes `recovery_action`: incompatible artifacts require `rerender`, while a validated repair can make a prior handoff failure `recompose` work. Batch composition skips incompatible variants, never invokes VoiceRender, and retries safe stale handoff failures without `--force`. The JSON `ready_to_compose` field also accounts for required VoiceRender diagnostics.

`audiocompose bundle compose NAME.ssmd-bundle` composes all valid variants with a complete, validated VoiceRender handoff and open composition work. Upstream-not-ready variants are skipped, complete variants are skipped by default, and invalid variants are reported. Batch `--force` includes complete compose-ready variants and forwards overwrite permission without bypassing output ownership or provenance checks. `--fail-fast` stops later variants after an attempted failure; batch `--save-audiojobs DIR` writes each variant beneath `DIR/<variant>`. Add `--variant VARIANT` for targeted single-variant composition; its existing result/report behavior is unchanged. AudioCompose dispatches books and documents from the authoritative `manifest.json`; see the unified [bundle composition guide](https://github.com/buchwandler/audiocompose#bundle-composition-for-rendered-variants).

```bash
audiocompose bundle compose project.ssmd-bundle --variant narration--<fingerprint> --json
```

Production composition requires complete VoiceRender handoffs. Default RenderPlan, VoiceRender, and AudioCompose roots are resolved beneath the bundle root. The package-root `audiocompose.list_bundle_variants(bundle)` API returns typed `BundleVariantsResult` and `BundleVariant` values.
Direct RenderPlan and bundle composition default to `retain_exact_zero_suffix`. Exact-zero provenance that is missing or inconsistent is left untouched, and valid but ineligible pause-credit evidence generates the full rounded target; invalid timing endpoints fail the handoff. Use `--terminal-padding-policy preserve` to roll back. VoiceRender WAVs are not modified; this policy adds no runtime dependency. Automated evidence is currently synthetic only, with representative real-voice listening still pending.

The package-root `audiocompose.compose_bundle_batch(bundle)` API applies the same readiness and selection rules as the CLI and returns typed per-variant outcomes:

```python
from audiocompose import compose_bundle_batch

result = compose_bundle_batch("story.ssmd-bundle")
for variant in result.variants:
    print(variant.name, variant.status)
raise SystemExit(result.exit_code)
```

## Architecture

```{toctree}
:maxdepth: 2
:caption: Documentation

verified-padding-release-gates
architecture
migration-v0.2
changelog
```
