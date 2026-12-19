from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from jsonschema import Draft202012Validator

from audiocompose import (
    AudioBufferSource,
    AudioClip,
    AudioJob,
    Composer,
    LoudnessPolicy,
    OutputPolicy,
)


def test_audiojob_schema_document_is_valid_and_requires_identity() -> None:
    schema = json.loads(Path("spec/audiojob-v1.schema.json").read_text())
    assert schema["properties"]["format"]["const"] == "audiojob"
    assert "job_id" in schema["required"]


def test_save_load_save_preserves_canonical_identity(tmp_path: Path) -> None:
    job = AudioJob(
        (AudioClip("one", AudioBufferSource(np.linspace(-0.25, 0.25, 32), 32)),),
        output=OutputPolicy(
            sample_rate=32,
            loudness=LoudnessPolicy(target_lufs=None, true_peak_ceiling_dbtp=None),
        ),
        schema_version=1,
    )
    first = Path(job.save(tmp_path / "first.audiojob"))
    payload = json.loads(first.read_text())
    original_id = payload["job_id"]
    assert payload["schema_version"] == 1
    first.write_text(json.dumps(payload, separators=(",", ":")))
    loaded = AudioJob.load(first)
    assert loaded.job_id == original_id
    assert loaded.schema_version == 1

    second = Path(loaded.save(tmp_path / "second.audiojob"))
    second_payload = json.loads(second.read_text())
    assert second_payload["job_id"] == original_id
    np.testing.assert_allclose(
        Composer(sample_rate=32).compose(loaded).audio,
        Composer(sample_rate=32).compose(AudioJob.load(second)).audio,
    )


def test_v1_fixture_preserves_schema_version_and_identity(tmp_path: Path) -> None:
    fixture = Path("tests/fixtures/simple.audiojob")
    schema = json.loads(Path("spec/audiojob-v1.schema.json").read_text())
    Draft202012Validator(schema).validate(json.loads((fixture / "audiojob.json").read_text()))
    loaded = AudioJob.load(fixture)
    assert loaded.schema_version == 1

    first = Path(loaded.save(tmp_path / "first-v1.audiojob"))
    first_payload = json.loads(first.read_text())
    assert first_payload["schema_version"] == 1
    first_id = first_payload["job_id"]

    second = Path(AudioJob.load(first).save(tmp_path / "second-v1.audiojob"))
    second_payload = json.loads(second.read_text())
    assert second_payload["schema_version"] == 1
    assert second_payload["job_id"] == first_id


def test_v1_legacy_tail_metadata_is_preserved_without_migration(tmp_path: Path) -> None:
    legacy_metadata = {
        "audiocompose.speech_boundary.policy": "audiocompose.trailing-silence.v4",
        "audiocompose.speech_boundary.removed_tail_checked": True,
        "audiocompose.speech_boundary.removed_tail_verified": True,
    }
    job = AudioJob(
        (
            AudioClip(
                "legacy-speech",
                AudioBufferSource(np.linspace(-0.25, 0.25, 32), 32),
                metadata=legacy_metadata,
            ),
        ),
        schema_version=1,
    )
    first = Path(job.save(tmp_path / "legacy-v1.audiojob"))
    first_payload = json.loads(first.read_text())
    original_id = first_payload["job_id"]

    loaded = AudioJob.load(first)
    assert loaded.items[0].metadata == legacy_metadata

    second = Path(loaded.save(tmp_path / "roundtrip-v1.audiojob"))
    second_payload = json.loads(second.read_text())
    Draft202012Validator(json.loads(Path("spec/audiojob-v1.schema.json").read_text())).validate(
        second_payload
    )
    assert second_payload["items"][0]["metadata"] == legacy_metadata
    assert second_payload["job_id"] == original_id
