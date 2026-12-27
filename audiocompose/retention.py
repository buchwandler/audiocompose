from __future__ import annotations

import hashlib
import importlib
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


@dataclass(slots=True)
class _WindowsDirectory:
    path: Path
    handles: tuple[int, ...]


_Root = int | _WindowsDirectory

if os.name == "nt":
    import ctypes
    from ctypes import wintypes

    _ctypes_api = importlib.import_module("ctypes")
    _msvcrt_api = importlib.import_module("msvcrt")
    _windows_error = _ctypes_api.WinError
    _windows_last_error = _ctypes_api.get_last_error
    _windows_open_osfhandle = _msvcrt_api.open_osfhandle
    _windows_get_osfhandle = _msvcrt_api.get_osfhandle
    _windows_locking = _msvcrt_api.locking
    _WINDOWS_LK_NBLCK = _msvcrt_api.LK_NBLCK
    _WINDOWS_LK_UNLCK = _msvcrt_api.LK_UNLCK

    _kernel32 = _ctypes_api.WinDLL("kernel32", use_last_error=True)
    _INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
    _GENERIC_READ = 0x80000000
    _GENERIC_WRITE = 0x40000000
    _DELETE = 0x00010000
    _WINDOWS_O_ACCMODE = 0x0003
    _FILE_READ_ATTRIBUTES = 0x00000080
    _FILE_LIST_DIRECTORY = 0x00000001
    _FILE_ADD_FILE = 0x00000002
    _FILE_SHARE_READ = 0x00000001
    _FILE_SHARE_WRITE = 0x00000002
    _OPEN_EXISTING = 3
    _CREATE_ALWAYS = 2
    _OPEN_ALWAYS = 4
    _CREATE_NEW = 1
    _FILE_FLAG_OPEN_REPARSE_POINT = 0x00200000
    _FILE_FLAG_BACKUP_SEMANTICS = 0x02000000
    _FILE_ATTRIBUTE_DIRECTORY = 0x00000010
    _FILE_ATTRIBUTE_REPARSE_POINT = 0x00000400
    _FILE_RENAME_INFO_CLASS = 3
    _FILE_DISPOSITION_INFO_CLASS = 4

    class _ByHandleFileInformation(ctypes.Structure):
        _fields_ = [
            ("file_attributes", wintypes.DWORD),
            ("creation_time_low", wintypes.DWORD),
            ("creation_time_high", wintypes.DWORD),
            ("last_access_time_low", wintypes.DWORD),
            ("last_access_time_high", wintypes.DWORD),
            ("last_write_time_low", wintypes.DWORD),
            ("last_write_time_high", wintypes.DWORD),
            ("volume_serial_number", wintypes.DWORD),
            ("file_size_high", wintypes.DWORD),
            ("file_size_low", wintypes.DWORD),
            ("number_of_links", wintypes.DWORD),
            ("file_index_high", wintypes.DWORD),
            ("file_index_low", wintypes.DWORD),
        ]

    _kernel32.CreateFileW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    _kernel32.CreateFileW.restype = wintypes.HANDLE
    _kernel32.GetFileInformationByHandle.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_ByHandleFileInformation),
    ]
    _kernel32.GetFileInformationByHandle.restype = wintypes.BOOL
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel32.CloseHandle.restype = wintypes.BOOL
    _kernel32.SetFileInformationByHandle.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
    ]
    _kernel32.SetFileInformationByHandle.restype = wintypes.BOOL


def _windows_info(handle: int) -> _ByHandleFileInformation:
    info = _ByHandleFileInformation()
    if not _kernel32.GetFileInformationByHandle(handle, ctypes.byref(info)):
        raise _windows_error(_windows_last_error())
    return info


def _windows_open_handle(
    path: Path, access: int, creation: int, *, directory: bool = False, share_write: bool = False
) -> int:
    share = _FILE_SHARE_READ | (_FILE_SHARE_WRITE if share_write else 0)
    attributes = _FILE_FLAG_OPEN_REPARSE_POINT
    if directory:
        attributes |= _FILE_FLAG_BACKUP_SEMANTICS
    handle = _kernel32.CreateFileW(str(path), access, share, None, creation, attributes, None)
    if handle is None or handle == _INVALID_HANDLE_VALUE:
        raise _windows_error(_windows_last_error())
    return int(handle)


def _windows_child_fd(
    root: _WindowsDirectory,
    name: str,
    flags: int,
    *,
    mode: int = 0o600,
    extra_access: int = 0,
    share_write: bool = False,
) -> int:
    del mode
    if name in {"", ".", ".."} or "/" in name or "\\" in name or Path(name).name != name:
        raise AudioComposeError(f"unsafe AudioCompose child name: {name!r}")
    access = extra_access
    if flags & os.O_RDWR:
        access |= _GENERIC_READ | _GENERIC_WRITE
    elif flags & os.O_WRONLY:
        access |= _GENERIC_WRITE
    else:
        access |= _GENERIC_READ
    if flags & os.O_CREAT:
        creation = _CREATE_NEW if flags & os.O_EXCL else _OPEN_ALWAYS
    elif flags & os.O_TRUNC:
        creation = _CREATE_ALWAYS
    else:
        creation = _OPEN_EXISTING
    handle = _windows_open_handle(root.path / name, access, creation, share_write=share_write)
    fd_flags = flags & (_WINDOWS_O_ACCMODE | getattr(os, "O_APPEND", 0))
    try:
        return _windows_open_osfhandle(handle, fd_flags | getattr(os, "O_BINARY", 0))
    except BaseException:
        _kernel32.CloseHandle(handle)
        raise


def _windows_set_disposition(fd: int) -> None:
    delete_file = wintypes.BOOL(True)
    handle = _windows_get_osfhandle(fd)
    if not _kernel32.SetFileInformationByHandle(
        handle,
        _FILE_DISPOSITION_INFO_CLASS,
        ctypes.byref(delete_file),
        ctypes.sizeof(delete_file),
    ):
        raise _windows_error(_windows_last_error())


def _windows_replace_fd(root: _WindowsDirectory, fd: int, destination: str) -> None:
    class _FileRenameInfo(ctypes.Structure):
        _fields_ = [
            ("replace_if_exists", wintypes.BOOL),
            ("root_directory", wintypes.HANDLE),
            ("file_name_length", wintypes.DWORD),
            ("file_name", wintypes.WCHAR * 1),
        ]

    info = os.fstat(fd)
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_nlink != 1
        or getattr(info, "st_file_attributes", 0) & _FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise AudioComposeError("refusing unsafe AudioCompose temporary state file")
    encoded_name = str(root.path / destination).encode("utf-16-le")
    name_offset = _FileRenameInfo.file_name.offset
    # The Win32 path conversion reads a NUL-terminated name despite FileNameLength.
    payload = ctypes.create_string_buffer(
        name_offset + len(encoded_name) + ctypes.sizeof(wintypes.WCHAR)
    )
    rename_info = ctypes.cast(payload, ctypes.POINTER(_FileRenameInfo)).contents
    rename_info.replace_if_exists = True
    rename_info.root_directory = None
    rename_info.file_name_length = len(encoded_name)
    ctypes.memmove(ctypes.addressof(rename_info) + name_offset, encoded_name, len(encoded_name))
    if not _kernel32.SetFileInformationByHandle(
        _windows_get_osfhandle(fd),
        _FILE_RENAME_INFO_CLASS,
        payload,
        len(payload),
    ):
        raise _windows_error(_windows_last_error())


def _windows_unlink_child(
    root: _WindowsDirectory, name: str, expected_sha256: str | None = None
) -> None:
    fd = _windows_child_fd(root, name, os.O_RDONLY, extra_access=_DELETE)
    try:
        info = os.fstat(fd)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or getattr(info, "st_file_attributes", 0) & _FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise AudioComposeError("refusing unsafe AudioCompose file removal")
        if expected_sha256 is not None:
            digest = hashlib.sha256()
            while chunk := os.read(fd, 1024 * 1024):
                digest.update(chunk)
            if "sha256:" + digest.hexdigest() != expected_sha256:
                raise AudioComposeError("AudioCompose output changed before removal")
        _windows_set_disposition(fd)
    finally:
        os.close(fd)


def _open_child(
    root: _Root,
    name: str,
    flags: int,
    mode: int = 0o600,
    *,
    extra_access: int = 0,
    share_write: bool = False,
) -> int:
    if isinstance(root, _WindowsDirectory):
        return _windows_child_fd(
            root, name, flags, mode=mode, extra_access=extra_access, share_write=share_write
        )
    return os.open(name, flags, mode, dir_fd=root)


def _unlink_child(root: _Root, name: str, expected_sha256: str | None = None) -> None:
    if isinstance(root, _WindowsDirectory):
        _windows_unlink_child(root, name, expected_sha256)
    else:
        os.unlink(name, dir_fd=root)


def _replace_child(root_fd: int, source: str, destination: str) -> None:
    os.replace(source, destination, src_dir_fd=root_fd, dst_dir_fd=root_fd)


def _sync_directory(root: _Root) -> None:
    if isinstance(root, int):
        os.fsync(root)
    # Windows does not expose a documented directory-handle flush equivalent.
    # State file contents are flushed before the atomic handle-relative rename.


def _close_directory(root: _Root) -> None:
    if isinstance(root, int):
        os.close(root)
        return
    for handle in reversed(root.handles):
        _kernel32.CloseHandle(handle)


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
        is_reparse = os.name == "nt" and bool(getattr(info, "st_file_attributes", 0) & 0x00000400)
        if stat.S_ISLNK(info.st_mode) or is_reparse or not stat.S_ISDIR(info.st_mode):
            raise AudioComposeError(f"refusing unsafe AudioCompose directory: {current}")
    return absolute


def _open_directory(path: Path, *, create: bool = False) -> _Root:
    root = _checked_directory(path, create=create)
    if os.name != "nt":
        flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
        return os.open(root, flags)

    handles: list[int] = []
    candidates = [Path(root.anchor)]
    for component in root.parts[1:]:
        candidates.append(candidates[-1] / component)
    try:
        for candidate in candidates:
            access = _FILE_READ_ATTRIBUTES
            if candidate == root:
                access |= _FILE_LIST_DIRECTORY | _FILE_ADD_FILE
            handle = _windows_open_handle(
                candidate, access, _OPEN_EXISTING, directory=True, share_write=True
            )
            handles.append(handle)
            info = _windows_info(handle)
            if not info.file_attributes & _FILE_ATTRIBUTE_DIRECTORY or (
                info.file_attributes & _FILE_ATTRIBUTE_REPARSE_POINT
            ):
                raise AudioComposeError(f"refusing unsafe AudioCompose directory: {candidate}")
    except BaseException:
        for handle in reversed(handles):
            _kernel32.CloseHandle(handle)
        raise
    return _WindowsDirectory(root, tuple(handles))


@contextmanager
def exclusive_composition_lock(output_variant_dir: str | Path) -> Iterator[None]:
    """Serialize composition and retention operations for one output variant."""
    root = Path(output_variant_dir)
    root_fd = _open_directory(root, create=True)
    lock_fd: int | None = None
    try:
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
        try:
            lock_fd = _open_child(root_fd, _LOCK_NAME, flags, 0o600, share_write=True)
        except OSError as exc:
            raise AudioComposeError(f"cannot open AudioCompose lock: {exc}") from exc
        lock_stat = os.fstat(lock_fd)
        if (
            not stat.S_ISREG(lock_stat.st_mode)
            or lock_stat.st_nlink != 1
            or getattr(lock_stat, "st_file_attributes", 0) & 0x00000400
        ):
            raise AudioComposeError("refusing unsafe AudioCompose lock file")
        try:
            import fcntl
        except ImportError:
            if lock_stat.st_size == 0:
                os.write(lock_fd, b"\0")
            os.lseek(lock_fd, 0, os.SEEK_SET)
            try:
                _windows_locking(lock_fd, _WINDOWS_LK_NBLCK, 1)
            except OSError as exc:
                raise AudioComposeError("AudioCompose output is locked by another process") from exc
            try:
                yield
            finally:
                os.lseek(lock_fd, 0, os.SEEK_SET)
                _windows_locking(lock_fd, _WINDOWS_LK_UNLCK, 1)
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
        _close_directory(root_fd)


def _read_report(root_fd: _Root) -> tuple[dict[str, object], str]:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = _open_child(root_fd, _REPORT_NAME, flags)
    except OSError as exc:
        raise AudioComposeError(f"cannot open AudioCompose report: {exc}") from exc
    try:
        info = os.fstat(descriptor)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or getattr(info, "st_file_attributes", 0) & 0x00000400
        ):
            raise AudioComposeError("refusing unsafe AudioCompose report")
        chunks: list[bytes] = []
        while chunk := os.read(descriptor, 1024 * 1024):
            chunks.append(chunk)
        payload = b"".join(chunks)
    finally:
        os.close(descriptor)
    try:
        try:
            toml = importlib.import_module("tomllib")
        except ModuleNotFoundError:
            toml = importlib.import_module("tomli")

        report = toml.loads(payload.decode("utf-8"))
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
    if os.name == "nt":
        if any(character in value for character in '<>:"|?*') or value.endswith((" ", ".")):
            return None
        device_name = value.rstrip(" .").split(".", 1)[0].upper()
        if device_name in {"CON", "PRN", "AUX", "NUL"} or device_name in {
            *(f"COM{number}" for number in range(1, 10)),
            *(f"LPT{number}" for number in range(1, 10)),
        }:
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


def _read_state(root_fd: _Root) -> dict[str, dict[str, object]]:
    try:
        descriptor = _open_child(root_fd, _STATE_NAME, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except FileNotFoundError:
        return {}
    except OSError as exc:
        raise AudioComposeError(f"cannot open AudioCompose retention state: {exc}") from exc
    try:
        info = os.fstat(descriptor)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or getattr(info, "st_file_attributes", 0) & 0x00000400
        ):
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


def _write_state(root_fd: _Root, items: Mapping[str, Mapping[str, object]]) -> None:
    payload = (
        json.dumps({"version": 1, "items": items}, sort_keys=True, indent=2).encode("utf-8") + b"\n"
    )
    temporary = f".{_STATE_NAME}.{uuid.uuid4().hex}.tmp"
    descriptor = _open_child(
        root_fd,
        temporary,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
        0o600,
        extra_access=_DELETE if isinstance(root_fd, _WindowsDirectory) else 0,
    )
    try:
        try:
            view = memoryview(payload)
            while view:
                written = os.write(descriptor, view)
                view = view[written:]
            os.fsync(descriptor)
            if isinstance(root_fd, _WindowsDirectory):
                _windows_replace_fd(root_fd, descriptor, _STATE_NAME)
        finally:
            os.close(descriptor)
        if isinstance(root_fd, int):
            _replace_child(root_fd, temporary, _STATE_NAME)
            _sync_directory(root_fd)
    except OSError:
        try:
            _unlink_child(root_fd, temporary)
        except OSError:
            pass
        raise


def _file_state(
    root_fd: _Root, artifact: Mapping[str, str]
) -> tuple[ArtifactAvailability, int | None, str | None]:
    name = artifact["relative_path"]
    if isinstance(root_fd, _WindowsDirectory):
        try:
            descriptor = _open_child(root_fd, name, os.O_RDONLY)
        except FileNotFoundError:
            return "missing", None, None
        except OSError as exc:
            return "protected", None, str(exc)
        digest = hashlib.sha256()
        try:
            opened = os.fstat(descriptor)
            if (
                not stat.S_ISREG(opened.st_mode)
                or opened.st_nlink != 1
                or getattr(opened, "st_file_attributes", 0) & _FILE_ATTRIBUTE_REPARSE_POINT
            ):
                return "protected", opened.st_size, "not a private regular file"
            while chunk := os.read(descriptor, 1024 * 1024):
                digest.update(chunk)
            current = "sha256:" + digest.hexdigest()
            if current != artifact["sha256"]:
                return "protected", opened.st_size, "output checksum differs from compose report"
            return "available", opened.st_size, None
        finally:
            os.close(descriptor)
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


def _inventory(root_fd: _Root, variant: str) -> ComposedArtifactInventory:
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
            _close_directory(root_fd)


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
                _unlink_child(root_fd, item.relative_path, item.sha256)
                _sync_directory(root_fd)
                record["status"] = "pruned"
                _write_state(root_fd, state)
                outcomes.append(
                    ComposedArtifactOutcome(artifact_id, "pruned", item.size_bytes or 0)
                )
            return ComposedArtifactPruneResult(variant, inventory.report_revision, tuple(outcomes))
        finally:
            _close_directory(root_fd)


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
