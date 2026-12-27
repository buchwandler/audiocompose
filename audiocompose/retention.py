from __future__ import annotations

import hashlib
import json
import os
import stat
import uuid
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .errors import AudioComposeError

ArtifactAvailability = Literal["available", "pruned", "missing", "protected", "pending"]
PruneStatus = Literal["pruned", "already_pruned", "unavailable", "protected"]

_REPORT_NAME = "compose-report.toml"
_STATE_NAME = ".audiocompose-retention.json"
_LOCK_NAME = ".audiocompose.lock"


@dataclass(frozen=True, slots=True)
class ComposedArtifact:
    artifact_id: str
    unit_id: str
    relative_path: str
    sha256: str
    size_bytes: int | None
    availability: ArtifactAvailability
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class ComposedArtifactInventory:
    variant: str
    report_revision: str
    artifacts: tuple[ComposedArtifact, ...]


@dataclass(frozen=True, slots=True)
class ComposedArtifactOutcome:
    artifact_id: str
    status: PruneStatus
    bytes_unlinked: int = 0
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class ComposedArtifactPruneResult:
    variant: str
    report_revision: str
    outcomes: tuple[ComposedArtifactOutcome, ...]

    @property
    def bytes_unlinked(self) -> int:
        return sum(item.bytes_unlinked for item in self.outcomes)


def _checked_directory(path: Path, *, create: bool) -> Path:
    absolute = path.expanduser().absolute()
    current = Path(absolute.anchor)
    for component in absolute.parts[1:]:
        current = current / component
        try:
            info = current.lstat()
        except FileNotFoundError:
            if not create:
                raise AudioComposeError(
                    f"AudioCompose output directory does not exist: {current}"
                ) from None
            current.mkdir()
            info = current.lstat()
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
            raise AudioComposeError(f"refusing unsafe AudioCompose directory: {current}")
    return absolute


def _open_directory(path: Path, *, create: bool = False) -> int:
    root = _checked_directory(path, create=create)
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    return os.open(root, flags)


@contextmanager
def exclusive_composition_lock(output_variant_dir: str | Path) -> Iterator[None]:
    """Serialize composition and retention operations for one output variant."""
    root = Path(output_variant_dir)
    root_fd = _open_directory(root, create=True)
    lock_fd: int | None = None
    try:
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
        lock_fd = os.open(_LOCK_NAME, flags, 0o600, dir_fd=root_fd)
        lock_stat = os.fstat(lock_fd)
        if not stat.S_ISREG(lock_stat.st_mode) or lock_stat.st_nlink != 1:
            raise AudioComposeError("refusing unsafe AudioCompose lock file")
        try:
            import fcntl
        except ImportError:
            import msvcrt

            if lock_stat.st_size == 0:
                os.write(lock_fd, b"\0")
            os.lseek(lock_fd, 0, os.SEEK_SET)
            try:
                msvcrt.locking(lock_fd, msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise AudioComposeError("AudioCompose output is locked by another process") from exc
            try:
                yield
            finally:
                os.lseek(lock_fd, 0, os.SEEK_SET)
                msvcrt.locking(lock_fd, msvcrt.LK_UNLCK, 1)
        else:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise AudioComposeError("AudioCompose output is locked by another process") from exc
            try:
                yield
            finally:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
    finally:
        if lock_fd is not None:
            os.close(lock_fd)
        os.close(root_fd)


def _read_report(root_fd: int) -> tuple[dict[str, object], str]:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(_REPORT_NAME, flags, dir_fd=root_fd)
    except OSError as exc:
        raise AudioComposeError(f"cannot open AudioCompose report: {exc}") from exc
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise AudioComposeError("refusing unsafe AudioCompose report")
        chunks: list[bytes] = []
        while chunk := os.read(descriptor, 1024 * 1024):
            chunks.append(chunk)
        payload = b"".join(chunks)
    finally:
        os.close(descriptor)
    try:
        try:
            import tomllib
        except ModuleNotFoundError:
            import tomli as tomllib

        report = tomllib.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise AudioComposeError(f"invalid AudioCompose report: {exc}") from exc
    if report.get("version") != 1 or report.get("variant") is None:
        raise AudioComposeError("unsupported AudioCompose report")
    return report, "sha256:" + hashlib.sha256(payload).hexdigest()


def _safe_output_name(value: object) -> str | None:
    if not isinstance(value, str) or not value or value in {".", ".."}:
        return None
    if "/" in value or "\\" in value or Path(value).name != value:
        return None
    if not value.lower().endswith(".wav"):
        return None
    return value


def _is_sha256_identity(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 71
        and value.startswith("sha256:")
        and all(character in "0123456789abcdef" for character in value[7:])
    )


def _report_artifacts(report: Mapping[str, object], variant: str) -> tuple[dict[str, str], ...]:
    report_format = report.get("format")
    artifacts: list[dict[str, str]] = []
    if report_format == "audiocompose-book-report":
        items = report.get("item")
        if not isinstance(items, list):
            raise AudioComposeError("AudioCompose book report has no item list")
        for item in items:
            if not isinstance(item, dict) or item.get("status") not in {"written", "reused"}:
                continue
            name = _safe_output_name(item.get("output"))
            digest = item.get("sha256")
            unit_id = item.get("id")
            if name is None or not isinstance(digest, str) or not isinstance(unit_id, str):
                continue
            if name != f"{unit_id}.wav":
                continue
            artifacts.append(
                {
                    "artifact_id": f"book:{variant}:{unit_id}",
                    "unit_id": unit_id,
                    "relative_path": name,
                    "sha256": digest,
                }
            )
    elif report_format == "audiocompose-document-report":
        name = _safe_output_name(report.get("output"))
        geometry = report.get("output_geometry")
        digest = geometry.get("sha256") if isinstance(geometry, dict) else None
        unit_id = report.get("document_id")
        if not isinstance(unit_id, str):
            unit_id = "document"
        if name == f"{unit_id}.wav" and isinstance(digest, str):
            artifacts.append(
                {
                    "artifact_id": f"document:{variant}:{unit_id}",
                    "unit_id": unit_id,
                    "relative_path": name,
                    "sha256": digest,
                }
            )
    else:
        raise AudioComposeError("unsupported AudioCompose report format")
    for artifact in artifacts:
        digest = artifact["sha256"]
        if not _is_sha256_identity(digest):
            raise AudioComposeError("AudioCompose report contains an invalid output checksum")
    return tuple(artifacts)


def _read_state(root_fd: int) -> dict[str, dict[str, object]]:
    try:
        descriptor = os.open(
            _STATE_NAME,
            os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
            dir_fd=root_fd,
        )
    except FileNotFoundError:
        return {}
    except OSError as exc:
        raise AudioComposeError(f"cannot open AudioCompose retention state: {exc}") from exc
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise AudioComposeError("refusing unsafe AudioCompose retention state")
        payload = b""
        while chunk := os.read(descriptor, 1024 * 1024):
            payload += chunk
    finally:
        os.close(descriptor)
    try:
        state = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AudioComposeError(f"invalid AudioCompose retention state: {exc}") from exc
    if (
        not isinstance(state, dict)
        or state.get("version") != 1
        or not isinstance(state.get("items"), dict)
    ):
        raise AudioComposeError("invalid AudioCompose retention state schema")
    items: dict[str, dict[str, object]] = {}
    for artifact_id, value in state["items"].items():
        if not isinstance(artifact_id, str) or not isinstance(value, dict):
            raise AudioComposeError("invalid AudioCompose retention item")
        if value.get("status") not in {"pending", "pruned"}:
            raise AudioComposeError("invalid AudioCompose retention status")
        if not isinstance(value.get("relative_path"), str) or not isinstance(
            value.get("sha256"), str
        ):
            raise AudioComposeError("invalid AudioCompose retention identity")
        items[artifact_id] = value
    return items


def _write_state(root_fd: int, items: Mapping[str, Mapping[str, object]]) -> None:
    payload = (
        json.dumps({"version": 1, "items": items}, sort_keys=True, indent=2).encode("utf-8") + b"\n"
    )
    temporary = f".{_STATE_NAME}.{uuid.uuid4().hex}.tmp"
    descriptor = os.open(
        temporary,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
        0o600,
        dir_fd=root_fd,
    )
    try:
        view = memoryview(payload)
        while view:
            written = os.write(descriptor, view)
            view = view[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    try:
        os.replace(temporary, _STATE_NAME, src_dir_fd=root_fd, dst_dir_fd=root_fd)
        os.fsync(root_fd)
    except OSError:
        try:
            os.unlink(temporary, dir_fd=root_fd)
        except OSError:
            pass
        raise


def _file_state(
    root_fd: int, artifact: Mapping[str, str]
) -> tuple[ArtifactAvailability, int | None, str | None]:
    name = artifact["relative_path"]
    try:
        info = os.stat(name, dir_fd=root_fd, follow_symlinks=False)
    except FileNotFoundError:
        return "missing", None, None
    except OSError as exc:
        return "protected", None, str(exc)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        return "protected", info.st_size, "not a private regular file"
    try:
        descriptor = os.open(name, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0), dir_fd=root_fd)
    except OSError as exc:
        return "protected", info.st_size, str(exc)
    digest = hashlib.sha256()
    try:
        opened = os.fstat(descriptor)
        if (
            not stat.S_ISREG(opened.st_mode)
            or opened.st_ino != info.st_ino
            or opened.st_dev != info.st_dev
        ):
            return "protected", opened.st_size, "artifact changed during inspection"
        while chunk := os.read(descriptor, 1024 * 1024):
            digest.update(chunk)
        current = "sha256:" + digest.hexdigest()
        if current != artifact["sha256"]:
            return "protected", opened.st_size, "output checksum differs from compose report"
        return "available", opened.st_size, None
    finally:
        os.close(descriptor)


def _inventory(root_fd: int, variant: str) -> ComposedArtifactInventory:
    report, revision = _read_report(root_fd)
    if report.get("variant") != variant:
        raise AudioComposeError("AudioCompose report variant does not match output directory")
    artifacts = _report_artifacts(report, variant)
    counts = Counter(item["relative_path"] for item in artifacts)
    state = _read_state(root_fd)
    result: list[ComposedArtifact] = []
    for item in artifacts:
        item_id = item["artifact_id"]
        prior = state.get(item_id)
        availability, size, reason = _file_state(root_fd, item)
        if counts[item["relative_path"]] > 1:
            availability, reason = "protected", "multiple report entries reference this output"
        elif availability == "missing" and prior is not None:
            same = (
                prior.get("relative_path") == item["relative_path"]
                and prior.get("sha256") == item["sha256"]
                and prior.get("report_revision") == revision
            )
            if same and prior.get("status") == "pruned":
                availability = "pruned"
            elif same and prior.get("status") == "pending":
                availability = "pending"
        result.append(
            ComposedArtifact(
                artifact_id=item_id,
                unit_id=item["unit_id"],
                relative_path=item["relative_path"],
                sha256=item["sha256"],
                size_bytes=size,
                availability=availability,
                reason=reason,
            )
        )
    return ComposedArtifactInventory(variant, revision, tuple(result))


def inspect_composed_artifacts(
    output_variant_dir: str | Path,
    *,
    variant: str,
) -> ComposedArtifactInventory:
    """Inventory report-owned composed WAVs without changing them."""
    root = Path(output_variant_dir)
    with exclusive_composition_lock(root):
        root_fd = _open_directory(root)
        try:
            return _inventory(root_fd, variant)
        finally:
            os.close(root_fd)


def prune_composed_artifacts(
    output_variant_dir: str | Path,
    artifact_ids: Sequence[str],
    *,
    variant: str,
    protected_paths: Sequence[str | Path],
    expected_report_revision: str,
    policy: Literal["final"],
    authorizing_final_receipt: str,
    scope: str,
) -> ComposedArtifactPruneResult:
    """Unlink only unchanged, report-owned composed WAVs after caller authorization."""
    if policy != "final":
        raise ValueError("AudioCompose pruning requires final retention policy")
    if not _is_sha256_identity(authorizing_final_receipt):
        raise ValueError("authorizing_final_receipt must be a SHA-256 identity")
    if not scope:
        raise ValueError("scope must be non-empty")
    if len(set(artifact_ids)) != len(artifact_ids):
        raise ValueError("artifact_ids must be unique")
    root = Path(output_variant_dir)
    with exclusive_composition_lock(root):
        root_fd = _open_directory(root)
        try:
            inventory = _inventory(root_fd, variant)
            if inventory.report_revision != expected_report_revision:
                raise AudioComposeError("compose report changed since artifact inventory")
            by_id = {item.artifact_id: item for item in inventory.artifacts}
            state = _read_state(root_fd)
            protected = {os.path.abspath(Path(path).expanduser()) for path in protected_paths}
            outcomes: list[ComposedArtifactOutcome] = []
            for artifact_id in artifact_ids:
                item = by_id.get(artifact_id)
                if item is None:
                    outcomes.append(
                        ComposedArtifactOutcome(
                            artifact_id, "unavailable", reason="unknown artifact"
                        )
                    )
                    continue
                if os.path.abspath(root / item.relative_path) in protected:
                    outcomes.append(
                        ComposedArtifactOutcome(
                            artifact_id, "protected", reason="final output path is protected"
                        )
                    )
                    continue
                if item.availability == "pending":
                    record = state[artifact_id]
                    record["status"] = "pruned"
                    _write_state(root_fd, state)
                    outcomes.append(ComposedArtifactOutcome(artifact_id, "already_pruned"))
                    continue
                if item.availability == "pruned":
                    outcomes.append(ComposedArtifactOutcome(artifact_id, "already_pruned"))
                    continue
                if item.availability != "available":
                    outcomes.append(
                        ComposedArtifactOutcome(
                            artifact_id,
                            "protected" if item.availability == "protected" else "unavailable",
                            reason=item.reason or item.availability,
                        )
                    )
                    continue
                record = {
                    "relative_path": item.relative_path,
                    "sha256": item.sha256,
                    "report_revision": inventory.report_revision,
                    "final_receipt": authorizing_final_receipt,
                    "scope": scope,
                    "policy": policy,
                    "status": "pending",
                }
                state[artifact_id] = record
                _write_state(root_fd, state)
                os.unlink(item.relative_path, dir_fd=root_fd)
                os.fsync(root_fd)
                record["status"] = "pruned"
                _write_state(root_fd, state)
                outcomes.append(
                    ComposedArtifactOutcome(artifact_id, "pruned", item.size_bytes or 0)
                )
            return ComposedArtifactPruneResult(variant, inventory.report_revision, tuple(outcomes))
        finally:
            os.close(root_fd)


__all__ = [
    "ArtifactAvailability",
    "ComposedArtifact",
    "ComposedArtifactInventory",
    "ComposedArtifactOutcome",
    "ComposedArtifactPruneResult",
    "PruneStatus",
    "exclusive_composition_lock",
    "inspect_composed_artifacts",
    "prune_composed_artifacts",
]
