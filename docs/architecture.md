# audiocompose architecture

## Boundary

AudioCompose core is the generic audio composition layer. Its `Composer`, `AudioJob`, and schemas accept producer-neutral values. Optional adapters verify upstream handoffs and translate completed audio plus its provenance into ordinary jobs; synthesis, planning, and semantic interpretation remain outside the core.

The RenderPlan adapter is an explicit consumer boundary. It takes values from the shared `renderplan` contract and separately located media; it does not generate plans, run preflight, or invoke speech synthesis.

```text
any producer -> AudioJob --------------------------------\
                                                         -> Composer -> final.wav
RenderPlan + complete RenderManifest -> adapter -> AudioJob --/
                                  + speech WAVs + media
```

For mixed-engine use, any producer can emit the same generic job shape:

```text
engine A -> AudioJob --\
                       -> Composer -> CompositionResult
engine B -> AudioJob --/
```

The producer resolves semantic and engine behavior before composition. The AudioCompose core handles completed generic audio only and treats producer metadata and span identity as opaque.

PyKokoro and PiperSynth own G2P, engine configuration, voice and model selection, inference, engine-native controls, calibration, and timing extraction. They translate unresolved semantic intent into concrete audio and numeric audio-domain operations. Core AudioCompose modules do not import TTS engines, producer-specific planners, model runtimes, or engine semantics.

## Direct RenderPlan consumption

AudioCompose's `renderplan>=0.2.1,<0.3` runtime dependency supplies the shared contract types and TOML loaders. `audiocompose.integrations.renderplan` validates plan and manifest identity, requires `complete=true`, and checks exact manifest correspondence. Before constructing an `AudioJob`, it verifies each speech occurrence, segment ID, manifest WAV name, safe containment under the render directory, regular-file and symlink safety, SHA-256, and WAV sample-rate/channel/frame geometry. Speech artifacts must be mono.

The adapter iterates `RenderPlan.flow` literally. A `PauseItem` duration is the target total inter-item gap, including zero-duration pauses. The default speech-boundary policy (`audiocompose.trailing-silence.v7`) retains at most `min(detected_exact_zero_frames, floor(150 * sample_rate / 1000))`. It requires provenance matching the source frame count, dtype, and zero-valued suffix; a nonzero sample is never removed, all-zero clips are unchanged, and unverified inputs remain untouched. `preserve` selects whole-tail preservation, and `remove_exact_zero_suffix` remains an explicit legacy mode.

Pause accounting uses the renderer's rounded target frame count. Policy `audiocompose.pause-tail-credit.v3` can credit only a retained verified suffix from the immediately preceding speech occurrence in serial flow, with no intervening `AudioItem`, no clip operations, and a matching speech/output sample rate. All-zero clips and ineligible evidence receive zero credit. In-memory producer word timings do not prove silence; when supplied they are endpoint-validated and disable credit, while invalid endpoints fail the handoff. Eligible frames are consumed once, capped at the pause target, and the remaining frames are generated. Excess retained frames, target, credit, generated frames, and eligibility evidence are separate provenance. Speech is never shortened to match the pause; zero-duration pauses remain explicit items.

External `AudioItem` media is resolved separately from the speech manifest. The built-in local-WAV resolver requires an explicit `media_root` for relative paths and rejects traversal, symlinks, non-WAV files, and invalid or non-mono WAVs. `compose-renderplan` defaults the media root to the plan directory. The built-in resolver accepts local WAV paths; a Python `MediaResolver` can handle explicit URI schemes. The adapter fail-closes on unknown options and supports validated trim ranges, playback `speed` as `Tempo`, and `gain_db` as `Gain`.

Speech `emphasis` is interpreted only at this RenderPlan materialization boundary. AudioCompose validates the `level` parameter and turns the selected bounded gain into a real `Gain` operation on the speech clip; policy version, source controls/ranges, policy, gain, and application scope are provenance metadata. Without trusted character-to-sample alignment, a full-span control is exact at clip scope; partial controls either fail in `strict` mode or boost the complete segment under the integrated `segment_fallback` default, with a visible warning and original character ranges. Overlaps use the strongest level, not cumulative gain. The generic AudioJob model remains speech-control agnostic, and downstream output-wide loudness/peak processing may reduce the relative boost.

The in-memory `compose_renderplan_memory` path consumes `RenderedAudioBuffer` as completed producer-rendered speech for one exact plan occurrence. It retains the same AudioCompose-owned emphasis behavior, but treats other structurally valid controls as upstream-producer-owned and does not synthesize operations for them. The `renderplan.upstream_realized_controls` entries and in-memory timeline identify owner and handoff; “realized” here is an ownership disposition, not acoustic or semantic verification. Generic persisted audio without validated producer diagnostics continues to reject non-AudioCompose controls.

The direct CLI composes without first persisting an AudioJob:

```text
audiocompose compose-renderplan PLAN --manifest MANIFEST \
  --render-dir DIR --output WAV [--media-root DIR] [--explain]
```

The manifest defaults to `<render-dir>/render-manifest.toml`. The command accepts the existing output-policy controls, writes the final WAV, and reports a RenderPlan-derived timeline; `--explain` prints ordered provenance. Use `--save-audiojob` for an optional intermediate bundle. The generic `validate`, `inspect`, `compose`, `timeline`, and save/load workflows are unchanged.

## Unified SSMD bundle composition

The public `compose_bundle` facade dispatches by the authoritative `manifest.json` format to the existing book or document implementation. Its identity loader accepts only a real `.ssmd-bundle` workspace root, validates the JSON manifest and supported schema version, and rejects inner paths, symlink roots, and unknown formats before stage access.

```text
.ssmd-bundle root + manifest format
              |
       compose_bundle facade
         /             \
  book composer    document composer
         \             /
        generic AudioJob -> Composer
              |
       kind-specific report
```

UtterPlan and VoiceRender remain optional integration dependencies, imported only when the selected kind's orchestration runs. Both implementations verify RenderPlan/VoiceRender provenance and lower completed media to generic AudioJobs before calling Composer. Their report schemas remain versioned and kind-specific; this release changes the outer workspace name and entry point, not internal stage layouts or report contracts.

The shared CLI is `audiocompose bundle compose NAME.ssmd-bundle`; `--variant VARIANT` targets one variant, while omitting it enables state-aware batch composition. Books support chapter selection and documents accept only `all`. The `--save-audiojobs` option is a root directory for both kinds; in batch mode each selected variant receives a namespaced `DIR/<variant>` subdirectory. Workspace-derived defaults resolve `renderplan/<variant>`, `voicerender/<variant>`, and `audiocompose/<variant>` beneath the supplied root.

`list_bundle_variants()` remains the read-only source of global, whole-variant discovery and pipeline status; a transient chapter selector never changes its meaning. `compose_bundle_batch()` uses an internal operation-scoped inspection for book selectors, validating only the selected RenderPlans and VoiceRender artifacts while retaining all authoritative chapter IDs for report ownership checks. The requested selection scopes readiness, compose status, scheduling, counters, and final relisting; omitted selectors and `--chapters all` retain whole-variant behavior. Documents keep their existing single-document semantics. Batch composition selects valid, compose-ready variants with open composition work (or, with batch `--force`, all valid compose-ready variants including complete ones), then calls `compose_bundle()` once per selected variant. It forwards force unchanged so existing output-ownership/provenance checks remain authoritative, isolates failures unless fail-fast is requested, and re-inspects artifacts using the same operation scope to derive final status. This is orchestration only: there is no persistent batch-state database and no duplicate book/document composition logic.
Composition policies, output verification, provenance-based reuse, force behavior, failure handling, and progress callbacks are delegated to their existing kind-specific services. CLI JSON is wrapped in a neutral bundle result; persistent internal report formats are unchanged.

### VoiceRender preserve-silence contract and recovery

The optional VoiceRender integration accepts only `voicerender.preserve-silence.v3` artifacts from producers in `>=0.2.12,<0.3`. VoiceRender owns synthesis and renderer-specific semantics, including configured crops and calibration, while preserving generic leading and trailing silence. AudioCompose defaults to retaining a verified exact-zero suffix up to a 150 ms cap, applies only conservative same-rate adjacent-pause credit, and records the policy identities in AudioJob provenance and composition reports. It does not modify or rerender VoiceRender artifacts; an unsupported provenance path fails closed.

Handoff incompatibilities are structured as rerender-required failures. Variant and batch results expose `recovery_action`, `automatic_convergence_safe`, and the required policy/version without parsing error prose. Batch composition skips incompatible inputs and never invokes VoiceRender. Once a real rerender validates, only the known stale handoff failure becomes recompose work; unrelated or unknown failures remain fail-closed, and normal batch composition retries without `--force`.

An AudioJob is an ordered collection of `AudioClip` and `Silence` items. A clip references either an in-memory NumPy `AudioBufferSource` or a file-backed `AudioFileSource`, followed by ordered numeric operations allowed by its schema version. V1 contains the existing static operations; v2 adds the generic time-varying `RatePitchEnvelope`. Clip anchors and spans are generic timing metadata. Output policy contains the final sample rate, channel count, clipping behavior, and complete-output loudness policy.

The canonical packaged schemas are `audiocompose/schemas/audiojob-v1.schema.json` and `audiocompose/schemas/audiojob-v2.schema.json`; repository-level `spec/` copies are verified mirrors. `audiojob_schema(version)` loads a packaged schema. New jobs default to v2. Loading and saving a v1 job preserves v1, and v1 rejects the v2-only envelope operation. The bundle identity is `sha256:` plus the SHA-256 of canonical UTF-8 JSON with sorted keys and compact separators, excluding `job_id` itself.

## Generic analysis boundary

`audiocompose.analysis` reports acoustic activity and gaps using sample coordinates. The analyzer is intentionally not a voice activity detector and does not interpret semantic pauses or producer timing. Producer code may supply a generic anchor, then request gap measurement near that coordinate.
New serialized bundles use schema version 2 and contain `audiojob.json` plus relative PCM32 WAV fragments. Bundle directories are the save target; writes stage deterministic parts, replace the writer-owned `parts/` directory, then atomically replace `audiojob.json` last. Unrelated bundle files are preserved. Loaded v1 bundles retain schema version 1 when saved. `AudioJob.load()` validates source integrity by default; explicit `verify_sources=False` defers file reads, while composition and inspection verify each source as it is loaded and check source-coordinate geometry against that same waveform.

## Composition

`Composer` loads each source, applies its operations in manifest order, resamples it to the requested output rate, places it after preceding items, and resolves anchors in final waveform coordinates. Silence is an explicit timeline item. `CompositionResult` contains float32 waveform data, sample rate, item spans, composed marker offsets, diagnostics, and provenance.

The complete-output ordering is normative: load clips, apply clip operations, map anchors and spans through those operations, resample clips, concatenate clips and explicit silence, then measure and apply loudness once. Loudness is amplitude-only and never changes item ranges, marker offsets, or composed span coordinates.

## Composition estimates and progress

`estimate_composition(job, sample_rate=None)` is a deterministic preflight over the generic AudioJob shape. It predicts per-item/output frame geometry and approximate frame-pass work, including source loading/integrity verification, operation groups, resampling, assembly, optional complete-output loudness, and final output preparation. Missing source geometry remains unknown: output totals and total work are `None`, and events have no numeric fraction. Work units are neither wall-clock estimates nor persisted values; their model may evolve.

`Composer` exposes optional synchronous `CompositionProgress` events as a runtime observation boundary. Events identify generic items, operations, source and target sample rates, frame counts, assembly, loudness, completion, and (when known) monotonic work/fraction. Item metadata is forwarded opaquely so a producer can map events to its own identifiers without adding producer-specific concepts to AudioCompose. `ProgressEstimator` is an opt-in caller-side view using monotonic time and observed work throughput; it can report elapsed time and bounded ETA after it has enough evidence, or accept a caller-supplied initial work rate. It has no hardware-specific constants and retains no measurements after the process.

Progress delivery and timing are not part of AudioJob serialization, job identity, `CompositionResult`, provenance, reports, or audio semantics. With no callback, the composition path and DSP results remain unchanged. Core callbacks do not print; their exceptions propagate to the caller. Terminal stream handling belongs to the consuming UI layer.

### CLI progress boundary

The generic `compose`, `compose-renderplan`, and `bundle compose` commands accept `--progress auto|always|never`. The CLI renderer writes only to stderr; JSON stdout stays machine-clean. Batch progress prefixes each event with its variant context and resets timing/ETA estimates between variants. Book/document events continue through their existing callback formats; no persistent report or progress schema is added.

The package-root `compose_renderplan` API forwards its optional `on_progress` callback to Composer. The bundle facade forwards callbacks to the selected existing composition implementation; progress remains runtime-only, and callback failures preserve the implementation's established error behavior.

`AudioSpan` and `ComposedSpan` support optional IDs and JSON-safe metadata. The fields are producer-neutral and are preserved through AudioJob serialization and composition. `CompositionResult.loudness` provides typed before and after metrics, requested and applied gain, policy, target, ceiling, and warnings. `CompositionResult.diagnostics` contains generic diagnostic codes and numeric context.
Timing transformations use generic operation hooks. Static `Tempo` maps offsets proportionally; `RatePitchEnvelope` maps source coordinates by inverting the integrated output-time rate curve, with the final rate held after its last point. Pitch-only envelopes preserve duration and coordinates. Operation mappings happen before the single source-to-output resampling map. Final loudness and true-peak/clipping policy are applied once to the complete waveform.

## DSP behavior and reproducibility

AudioSig owns band-limited resampling, time-scale modification, static pitch-shift DSP, and the public rate/pitch-envelope DSP API (`audiosig>=0.1.6,<0.2`). AudioCompose owns the numeric operation model, deterministic timeline mapping, and orchestration. Contiguous `Tempo` and `PitchShift` operations are fused only when no other operation intervenes; a `RatePitchEnvelope` is one complete operation and a grouping boundary. Marker and span mapping is based on declared operation semantics, not the DSP implementation.

AudioCompose represents numeric control trajectories only. The producer decides whether to create an envelope, including eligibility decisions based on voice, segment, language, or engine. AudioCompose does not inspect those semantics or metadata.

For a fused group, Composer emits each logical `operation_started` event in declaration order before the combined AudioSig call, then emits the matching `operation_completed` events in declaration order. Event `details` identifies the group start and size; frame counts describe the fused group's input and output boundaries.

Exact PCM can change between AudioCompose or AudioSig versions. Numeric operation semantics and timeline mapping are the compatibility contract.

Silence keeps the public seconds-to-samples rule based on rounded `seconds * output_rate`. A producer that requires exact frame parity should quantize first with `frames = int(seconds * producer_rate)` and pass `frames / producer_rate` as the job duration. No engine-specific silence type is part of AudioCompose.

## Ownership matrix

| Concern                                                             | Owner                             |
| ------------------------------------------------------------------- | --------------------------------- |
| Language analysis, segmentation, semantic intent, speech planning   | Upstream planner / producer       |
| Voice/model choice, inference, calibration, native controls         | Speech producer / engine          |
| RenderPlan and RenderManifest contracts and TOML loading            | RenderPlan package                |
| Speech artifact production                                          | Upstream renderer                 |
| Manifest correspondence and speech artifact integrity               | AudioCompose RenderPlan adapter   |
| RenderPlan flow ordering and provenance lowering to AudioJob values | AudioCompose RenderPlan adapter   |
| Media-root policy, media resolver contract, and option lowering     | AudioCompose integration boundary |
| SSMD bundle identity dispatch and orchestration                     | AudioCompose bundle facade        |
| AudioJob format, schema, persistence, and bundle validation         | AudioCompose core                 |
| Numeric operation model and timing maps                             | AudioCompose core                 |
| Resampling, time-scale modification, and pitch-shift DSP            | AudioSig                          |
| AudioJob order, silence placement, markers, and timeline assembly   | AudioCompose core                 |
| Complete-output loudness, clipping policy, and final WAV            | AudioCompose core                 |

## Non-TTS guarantee

The base AudioCompose install requires NumPy, AudioSig, and the shared RenderPlan contract package. Importing `audiocompose`, constructing a generic `AudioJob`, and using `Composer` do not import or require TTS engines, producer-specific planners, model runtimes, or inference frameworks. The RenderPlan adapter is a consumer-only boundary; it verifies completed artifacts and resolves audio into generic job values. AudioSig supplies band-limited resampling and WSOLA time/pitch DSP, while AudioCompose core owns the generic operation model and composition orchestration. Canonical tests use deterministic synthetic audio and require no TTS models.
