from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

import audiocompose.retention as retention
from audiocompose.errors import AudioComposeError
from audiocompose.wav import write_wav


def _wav(path: Path, value: float) -> str:
    write_wav(path, np.full(16, value, dtype=np.float32), 16_000)
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _book_report(root: Path, files: dict[str, tuple[str, str]]) -> None:
    lines = ['format = "audiocompose-book-report"', "version = 1", 'variant = "voice1"']
    for unit_id, (name, digest) in files.items():
        lines.extend(
            (
                "",
                "[[item]]",
                f'id = "{unit_id}"',
                'status = "written"',
                f'output = "{name}"',
                f'sha256 = "{digest}"',
            )
        )
    (root / "compose-report.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _receipt() -> str:
    return "sha256:" + "a" * 64


def test_prune_only_report_owned_audio_and_reject_stale_report(tmp_path: Path) -> None:
    root = tmp_path / "voice1"
    root.mkdir()
    first_hash = _wav(root / "chapter-1.wav", 0.1)
    second_hash = _wav(root / "chapter-2.wav", 0.2)
    _book_report(
        root,
        {"chapter-1": ("chapter-1.wav", first_hash), "chapter-2": ("chapter-2.wav", second_hash)},
    )

    inventory = retention.inspect_composed_artifacts(root, variant="voice1")
    first, second = inventory.artifacts
    with pytest.raises(AudioComposeError, match="report changed"):
        retention.prune_composed_artifacts(
            root,
            [first.artifact_id],
            variant="voice1",
            protected_paths=(),
            expected_report_revision="sha256:" + "0" * 64,
            policy="final",
            authorizing_final_receipt=_receipt(),
            scope="variant/chapter-1",
        )
    assert (root / first.relative_path).is_file()

    result = retention.prune_composed_artifacts(
        root,
        [first.artifact_id],
        variant="voice1",
        protected_paths=(),
        expected_report_revision=inventory.report_revision,
        policy="final",
        authorizing_final_receipt=_receipt(),
        scope="variant/chapter-1",
    )
    assert result.outcomes[0].status == "pruned"
    assert not (root / first.relative_path).exists()
    assert (root / second.relative_path).is_file()
    state_path = root / ".audiocompose-retention.json"
    assert state_path.exists(), (
        f"retention state missing; directory contains: {list(root.iterdir())}"
    )

    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert state["items"][first.artifact_id] == {
        "relative_path": first.relative_path,
        "sha256": first.sha256,
        "report_revision": inventory.report_revision,
        "final_receipt": _receipt(),
        "scope": "variant/chapter-1",
        "policy": "final",
        "status": "pruned",
    }
    current = retention.inspect_composed_artifacts(root, variant="voice1")
    assert [item.availability for item in current.artifacts] == ["pruned", "available"]
    repeated = retention.prune_composed_artifacts(
        root,
        [first.artifact_id],
        variant="voice1",
        protected_paths=(),
        expected_report_revision=current.report_revision,
        policy="final",
        authorizing_final_receipt=_receipt(),
        scope="variant/chapter-1",
    )
    assert repeated.outcomes[0].status == "already_pruned"
    assert repeated.bytes_unlinked == 0


def test_old_prune_record_does_not_match_new_report_revision(tmp_path: Path) -> None:
    root = tmp_path / "voice1"
    root.mkdir()
    digest = _wav(root / "chapter.wav", 0.1)
    _book_report(root, {"chapter": ("chapter.wav", digest)})
    inventory = retention.inspect_composed_artifacts(root, variant="voice1")
    retention.prune_composed_artifacts(
        root,
        [inventory.artifacts[0].artifact_id],
        variant="voice1",
        protected_paths=(),
        expected_report_revision=inventory.report_revision,
        policy="final",
        authorizing_final_receipt=_receipt(),
        scope="variant/chapter",
    )

    report_path = root / "compose-report.toml"
    report_path.write_text(
        "# report revision changed\n" + report_path.read_text(encoding="utf-8"), encoding="utf-8"
    )
    changed = retention.inspect_composed_artifacts(root, variant="voice1")
    assert changed.artifacts[0].availability == "missing"


def test_final_output_path_is_never_pruned(tmp_path: Path) -> None:
    root = tmp_path / "voice1"
    root.mkdir()
    digest = _wav(root / "chapter.wav", 0.1)
    _book_report(root, {"chapter": ("chapter.wav", digest)})
    inventory = retention.inspect_composed_artifacts(root, variant="voice1")

    result = retention.prune_composed_artifacts(
        root,
        [inventory.artifacts[0].artifact_id],
        variant="voice1",
        protected_paths=[root / "chapter.wav"],
        expected_report_revision=inventory.report_revision,
        policy="final",
        authorizing_final_receipt=_receipt(),
        scope="variant/chapter",
    )
    assert result.outcomes[0].status == "protected"
    assert (root / "chapter.wav").is_file()


def test_prune_protects_hardlinks_and_symlinks(tmp_path: Path) -> None:
    root = tmp_path / "voice1"
    root.mkdir()
    first_hash = _wav(root / "chapter-1.wav", 0.1)
    second_hash = _wav(root / "chapter-2.wav", 0.2)
    _book_report(
        root,
        {"chapter-1": ("chapter-1.wav", first_hash), "chapter-2": ("chapter-2.wav", second_hash)},
    )
    external = tmp_path / "external.wav"
    external.hardlink_to(root / "chapter-1.wav")
    (root / "chapter-2.wav").unlink()
    (root / "chapter-2.wav").symlink_to(external)

    inventory = retention.inspect_composed_artifacts(root, variant="voice1")
    assert [item.availability for item in inventory.artifacts] == ["protected", "protected"]
    result = retention.prune_composed_artifacts(
        root,
        [item.artifact_id for item in inventory.artifacts],
        variant="voice1",
        protected_paths=(),
        expected_report_revision=inventory.report_revision,
        policy="final",
        authorizing_final_receipt=_receipt(),
        scope="variant",
    )
    assert [item.status for item in result.outcomes] == ["protected", "protected"]
    assert external.is_file()
    assert (root / "chapter-2.wav").is_symlink()


def test_interrupted_prune_recovers_from_pending_record(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = tmp_path / "voice1"
    root.mkdir()
    digest = _wav(root / "chapter.wav", 0.1)
    _book_report(root, {"chapter": ("chapter.wav", digest)})
    inventory = retention.inspect_composed_artifacts(root, variant="voice1")
    original_write_state = retention._write_state
    writes = 0

    def fail_final_state(root_fd: int, items: object) -> None:
        nonlocal writes
        writes += 1
        if writes == 2:
            raise OSError("simulated interruption after unlink")
        original_write_state(root_fd, items)  # type: ignore[arg-type]

    monkeypatch.setattr(retention, "_write_state", fail_final_state)
    with pytest.raises(OSError, match="simulated interruption"):
        retention.prune_composed_artifacts(
            root,
            [inventory.artifacts[0].artifact_id],
            variant="voice1",
            protected_paths=(),
            expected_report_revision=inventory.report_revision,
            policy="final",
            authorizing_final_receipt=_receipt(),
            scope="variant/chapter",
        )
    assert not (root / "chapter.wav").exists()

    monkeypatch.setattr(retention, "_write_state", original_write_state)
    pending = retention.inspect_composed_artifacts(root, variant="voice1")
    assert pending.artifacts[0].availability == "pending"
    recovered = retention.prune_composed_artifacts(
        root,
        [inventory.artifacts[0].artifact_id],
        variant="voice1",
        protected_paths=(),
        expected_report_revision=inventory.report_revision,
        policy="final",
        authorizing_final_receipt=_receipt(),
        scope="variant/chapter",
    )
    assert recovered.outcomes[0].status == "already_pruned"
    assert (
        retention.inspect_composed_artifacts(root, variant="voice1").artifacts[0].availability
        == "pruned"
    )


def test_compose_lock_rejects_concurrent_inventory(tmp_path: Path) -> None:
    root = tmp_path / "voice1"
    root.mkdir()
    digest = _wav(root / "chapter.wav", 0.1)
    _book_report(root, {"chapter": ("chapter.wav", digest)})

    with retention.exclusive_composition_lock(root):
        with pytest.raises(AudioComposeError, match="locked"):
            retention.inspect_composed_artifacts(root, variant="voice1")


@pytest.mark.skipif(os.name != "nt", reason="Windows handle backend regression")
@pytest.mark.parametrize(
    "linked_name", [".audiocompose.lock", "compose-report.toml", ".audiocompose-retention.json"]
)
def test_windows_rejects_reparse_control_files(linked_name: str, tmp_path: Path) -> None:
    root = tmp_path / "voice1"
    root.mkdir()
    digest = _wav(root / "chapter.wav", 0.1)
    _book_report(root, {"chapter": ("chapter.wav", digest)})
    target = tmp_path / "external-data"
    if linked_name == "compose-report.toml":
        target.write_text((root / linked_name).read_text(encoding="utf-8"), encoding="utf-8")
    else:
        target.write_text('{"version": 1, "items": {}}\n', encoding="utf-8")
    (root / linked_name).unlink(missing_ok=True)
    (root / linked_name).symlink_to(target)

    with pytest.raises(AudioComposeError, match="AudioCompose"):
        retention.inspect_composed_artifacts(root, variant="voice1")


@pytest.mark.skipif(os.name != "nt", reason="Windows handle-based deletion regression")
def test_windows_prune_rejects_replaced_artifact(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = tmp_path / "voice1"
    root.mkdir()
    artifact_path = root / "chapter.wav"
    digest = _wav(artifact_path, 0.1)
    _book_report(root, {"chapter": ("chapter.wav", digest)})
    inventory = retention.inspect_composed_artifacts(root, variant="voice1")
    original_write_state = retention._write_state
    replaced = False

    def replace_before_unlink(root_fd: int, items: object) -> None:
        nonlocal replaced
        original_write_state(root_fd, items)  # type: ignore[arg-type]
        if not replaced:
            replaced = True
            artifact_path.unlink()
            _wav(artifact_path, 0.9)

    monkeypatch.setattr(retention, "_write_state", replace_before_unlink)
    with pytest.raises(AudioComposeError, match="changed before removal"):
        retention.prune_composed_artifacts(
            root,
            [inventory.artifacts[0].artifact_id],
            variant="voice1",
            protected_paths=(),
            expected_report_revision=inventory.report_revision,
            policy="final",
            authorizing_final_receipt=_receipt(),
            scope="variant/chapter",
        )
    assert artifact_path.is_file()
    assert hashlib.sha256(artifact_path.read_bytes()).hexdigest() != digest.removeprefix("sha256:")


def test_report_paths_not_matching_composer_naming_are_ignored(tmp_path: Path) -> None:
    root = tmp_path / "voice1"
    root.mkdir()
    digest = _wav(root / "shared.wav", 0.1)
    _book_report(root, {"chapter-1": ("shared.wav", digest), "chapter-2": ("shared.wav", digest)})

    inventory = retention.inspect_composed_artifacts(root, variant="voice1")
    assert inventory.artifacts == ()
    assert (root / "shared.wav").is_file()


def test_document_report_output_can_be_inventory_pruned(tmp_path: Path) -> None:
    root = tmp_path / "voice1"
    root.mkdir()
    digest = _wav(root / "document.wav", 0.1)
    (root / "compose-report.toml").write_text(
        "\n".join(
            (
                'format = "audiocompose-document-report"',
                "version = 1",
                'variant = "voice1"',
                'document_id = "document"',
                'status = "written"',
                'output = "document.wav"',
                "",
                "[output_geometry]",
                f'sha256 = "{digest}"',
            )
        )
        + "\n",
        encoding="utf-8",
    )

    inventory = retention.inspect_composed_artifacts(root, variant="voice1")
    assert inventory.artifacts[0].artifact_id == "document:voice1:document"
    result = retention.prune_composed_artifacts(
        root,
        [inventory.artifacts[0].artifact_id],
        variant="voice1",
        protected_paths=(),
        expected_report_revision=inventory.report_revision,
        policy="final",
        authorizing_final_receipt=_receipt(),
        scope="variant/document",
    )
    assert result.outcomes[0].status == "pruned"
    assert not (root / "document.wav").exists()
