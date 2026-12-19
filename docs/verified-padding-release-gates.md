# Verified terminal-padding release gates

## Current evidence

The implementation uses `retain_exact_zero_suffix` by default, with `preserve` available as an explicit rollback policy. Automated evidence is synthetic and does not establish production audio quality.

| Gate                                                                               | Status                 | Evidence                                                                                                                                                     |
| ---------------------------------------------------------------------------------- | ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Exact-zero suffix boundaries, 150 ms cap, all-zero and one-frame cases             | Passed                 | Seeded frame-accounting tests and focused boundary suite                                                                                                     |
| Pause credit, renderer frame rounding, excess frames, ineligible evidence          | Passed                 | Focused materialization tests and seeded accounting properties                                                                                               |
| Book/document propagation, cache invalidation, selection-scoped outputs, readiness | Passed                 | Workflow regressions; document test confirms the VoiceRender WAV bytes remain unchanged                                                                      |
| Full automated suite                                                               | Passed                 | `python -m pytest -q`                                                                                                                                        |
| Synthetic mixed-rate, resume, chapter selection, and package-export regressions    | Passed                 | Full suite (`check-0068`)                                                                                                                                    |
| Lint and type checks                                                               | Passed                 | `python -m ruff check audiocompose tests`; `python -m mypy audiocompose`                                                                                     |
| Distribution and installed-wheel smoke                                             | Passed                 | Built sdist and wheel, passed `twine check`, installed into a clean venv, and ran `tests/installed_renderplan_smoke.py` with a synthetic VoiceRender adapter |
| Documentation build                                                                | Passed                 | Sphinx HTML build with nitpicky mode and warnings as errors                                                                                                  |
| Runtime dependency declarations                                                    | Unchanged              | `pyproject.toml`, `uv.lock`, and `requirements.txt` were not changed                                                                                         |
| Representative real-voice listening                                                | **Unmet release gate** | No representative real-voice recording was supplied or auditioned                                                                                            |
| Production mixed-rate audiobook run and operational review                         | **Unmet release gate** | Automated synthetic tests cover rates, selection, resume, and output identity; no representative production workflow was run                                 |

The installed-wheel smoke created temporary synthetic producer artifacts. Existing VoiceRender artifacts were not modified or rerendered during this work.

## Required before release

1. Select an approved representative audiobook with original VoiceRender WAVs and record their hashes before testing.
2. Compose with the default policy and with `preserve` as the rollback comparison. Listen to the relevant endings and pauses, including mixed sample rates.
3. Exercise resume, chapter selection, and export in the representative workspace. Verify that only intended AudioCompose outputs change and that the VoiceRender hashes remain identical.
4. Record the source, selected policies, listener, observed speech/pause differences, output frame evidence, and pass/fail disposition. Do not mark this gate passed based on synthetic tests or metadata alone.

Until that evidence is recorded, the default-policy implementation is automated-test verified but is not claimed to have passed production listening or release readiness.
