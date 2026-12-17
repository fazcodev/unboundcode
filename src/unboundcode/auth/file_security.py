"""Owner-only permissions for private key files.

POSIX uses mode ``0o600``. Windows has no meaningful mode bits, so the
equivalent guarantee is an explicit DACL that grants the current user, SYSTEM,
and Administrators (the Windows counterpart of ``root``) and disables
inheritance from the parent folder.

The Windows path uses ``ctypes`` and the Win32 security APIs, so it adds no
dependency.
"""

from __future__ import annotations

import logging
import os
import sys
import tempfile
import time
from pathlib import Path

logger = logging.getLogger(__name__)

OWNER_ONLY_MODE = 0o600
OWNER_ONLY_DIR_MODE = 0o700

# Well-known SIDs. Administrators can take ownership of any file anyway, so
# listing them matches POSIX root rather than widening real access.
SYSTEM_SID = "S-1-5-18"
ADMINISTRATORS_SID = "S-1-5-32-544"


def restrict_to_owner(path: Path | str) -> None:
    """Make *path* readable and writable only by its owner."""
    path = Path(path)
    if sys.platform == "win32":
        try:
            _set_owner_only_dacl(path)
        except OSError as exc:
            # FAT/exFAT and some network shares cannot store a DACL. The file
            # still lives in the user profile, so warn instead of failing
            # startup.
            logger.warning("Could not restrict permissions on %s: %s", path, exc)
    else:
        path.chmod(OWNER_ONLY_MODE)


def replace_file(
    source: Path | str,
    target: Path | str,
    *,
    attempts: int = 50,
    delay: float = 0.02,
) -> None:
    """Replace *target* with *source* atomically, retrying Windows sharing locks.

    On Windows ``os.replace`` fails with PermissionError while another process
    has the target open for reading. Readers here open files only briefly, so
    a short bounded retry succeeds without giving up atomicity.
    """

    source_path = Path(source)
    target_path = Path(target)
    for attempt in range(max(1, int(attempts))):
        try:
            os.replace(source_path, target_path)
            return
        except PermissionError:
            if os.name != "nt" or attempt + 1 >= max(1, int(attempts)):
                raise
            time.sleep(delay)


def write_secret_file(path: Path | str, data: str | bytes) -> None:
    """Atomically write *data* to *path* with owner-only permissions (C3).

    The temp file is created and restricted before it replaces the target, so
    there is no window where the credential is readable by other users.
    """

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    restrict_dir_to_owner(target.parent)
    payload = data.encode("utf-8") if isinstance(data, str) else bytes(data)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        restrict_to_owner(temporary)
        replace_file(temporary, target)
        restrict_to_owner(target)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def restrict_dir_to_owner(path: Path | str) -> None:
    """Make a directory owner-only and inheritable by its children.

    POSIX needs ``0o700`` rather than the file mode ``0o600``: a directory
    without the execute/search bit cannot be traversed. Windows uses a
    protected DACL with inheritable ACEs so new blobs, manifests, and lock
    files do not depend on a per-file ctypes call.
    """
    path = Path(path)
    if sys.platform == "win32":
        try:
            _set_owner_only_dacl(path, inherit=True)
        except OSError as exc:
            logger.warning("Could not restrict directory permissions on %s: %s", path, exc)
    else:
        path.chmod(OWNER_ONLY_DIR_MODE)


if sys.platform == "win32":  # pragma: no cover - exercised on Windows CI
    import ctypes
    from ctypes import wintypes

    _advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    _TOKEN_QUERY = 0x0008
    _TOKEN_USER_CLASS = 1
    _SE_FILE_OBJECT = 1
    _DACL_SECURITY_INFORMATION = 0x00000004
    _PROTECTED_DACL_SECURITY_INFORMATION = 0x80000000
    _SE_DACL_PROTECTED = 0x1000
    _AclSizeInformation_CLASS = 2
    _GRANT_ACCESS = 1
    _NO_INHERITANCE = 0
    _SUB_CONTAINERS_AND_OBJECTS_INHERIT = 0x3
    _TRUSTEE_IS_SID = 0
    _TRUSTEE_IS_USER = 1
    _FILE_ALL_ACCESS = 0x001F01FF
    _ACE_SID_OFFSET = 8  # ACE header (4) + access mask (4)
    # Access-allowed and access-denied ACEs share the same layout.
    _ACE_TYPES_WITH_SID = (0, 1)

    class _SidAndAttributes(ctypes.Structure):
        _fields_ = [
            ("Sid", ctypes.c_void_p),
            ("Attributes", wintypes.DWORD),
        ]

    class _TokenUser(ctypes.Structure):
        _fields_ = [("User", _SidAndAttributes)]

    class _TrusteeW(ctypes.Structure):
        _fields_ = [
            ("pMultipleTrustee", ctypes.c_void_p),
            ("MultipleTrusteeOperation", ctypes.c_int),
            ("TrusteeForm", ctypes.c_int),
            ("TrusteeType", ctypes.c_int),
            ("ptstrName", ctypes.c_void_p),
        ]

    class _ExplicitAccessW(ctypes.Structure):
        _fields_ = [
            ("grfAccessPermissions", wintypes.DWORD),
            ("grfAccessMode", ctypes.c_int),
            ("grfInheritance", wintypes.DWORD),
            ("Trustee", _TrusteeW),
        ]

    class _AceHeader(ctypes.Structure):
        _fields_ = [
            ("AceType", ctypes.c_ubyte),
            ("AceFlags", ctypes.c_ubyte),
            ("AceSize", wintypes.WORD),
        ]

    class _AclSizeInformation(ctypes.Structure):
        _fields_ = [
            ("AceCount", wintypes.DWORD),
            ("AclBytesInUse", wintypes.DWORD),
            ("AclBytesFree", wintypes.DWORD),
        ]

    _advapi32.OpenProcessToken.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.HANDLE),
    ]
    _advapi32.OpenProcessToken.restype = wintypes.BOOL
    _advapi32.GetTokenInformation.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    _advapi32.GetTokenInformation.restype = wintypes.BOOL
    _advapi32.ConvertSidToStringSidW.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(wintypes.LPWSTR),
    ]
    _advapi32.ConvertSidToStringSidW.restype = wintypes.BOOL
    _advapi32.ConvertStringSidToSidW.argtypes = [
        wintypes.LPCWSTR,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    _advapi32.ConvertStringSidToSidW.restype = wintypes.BOOL
    _advapi32.SetEntriesInAclW.argtypes = [
        wintypes.ULONG,
        ctypes.POINTER(_ExplicitAccessW),
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    _advapi32.SetEntriesInAclW.restype = wintypes.DWORD
    _advapi32.SetNamedSecurityInfoW.argtypes = [
        wintypes.LPWSTR,
        ctypes.c_int,
        wintypes.DWORD,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    _advapi32.SetNamedSecurityInfoW.restype = wintypes.DWORD
    _advapi32.GetNamedSecurityInfoW.argtypes = [
        wintypes.LPWSTR,
        ctypes.c_int,
        wintypes.DWORD,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    _advapi32.GetNamedSecurityInfoW.restype = wintypes.DWORD
    _advapi32.GetSecurityDescriptorControl.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(wintypes.WORD),
        ctypes.POINTER(wintypes.DWORD),
    ]
    _advapi32.GetSecurityDescriptorControl.restype = wintypes.BOOL
    _advapi32.GetAclInformation.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.c_int,
    ]
    _advapi32.GetAclInformation.restype = wintypes.BOOL
    _advapi32.GetAce.argtypes = [
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    _advapi32.GetAce.restype = wintypes.BOOL
    _kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    _kernel32.LocalFree.restype = ctypes.c_void_p

    def current_user_sid() -> str:
        """Return the SID of the user running this process."""
        token = wintypes.HANDLE()
        if not _advapi32.OpenProcessToken(
            _kernel32.GetCurrentProcess(), _TOKEN_QUERY, ctypes.byref(token)
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            size = wintypes.DWORD()
            _advapi32.GetTokenInformation(
                token, _TOKEN_USER_CLASS, None, 0, ctypes.byref(size)
            )
            buffer = ctypes.create_string_buffer(size.value)
            if not _advapi32.GetTokenInformation(
                token, _TOKEN_USER_CLASS, buffer, size, ctypes.byref(size)
            ):
                raise ctypes.WinError(ctypes.get_last_error())
            user = ctypes.cast(buffer, ctypes.POINTER(_TokenUser)).contents
            return _sid_to_string(user.User.Sid)
        finally:
            _kernel32.CloseHandle(token)

    def dacl_summary(path: Path | str) -> tuple[bool, tuple[str, ...]]:
        """Return ``(inheritance_disabled, grantee_sids)`` for *path*."""
        descriptor = ctypes.c_void_p()
        dacl = ctypes.c_void_p()
        result = _advapi32.GetNamedSecurityInfoW(
            str(Path(path)),
            _SE_FILE_OBJECT,
            _DACL_SECURITY_INFORMATION,
            None,
            None,
            ctypes.byref(dacl),
            None,
            ctypes.byref(descriptor),
        )
        if result:
            raise ctypes.WinError(result)
        try:
            control = wintypes.WORD()
            revision = wintypes.DWORD()
            if not _advapi32.GetSecurityDescriptorControl(
                descriptor, ctypes.byref(control), ctypes.byref(revision)
            ):
                raise ctypes.WinError(ctypes.get_last_error())
            protected = bool(control.value & _SE_DACL_PROTECTED)
            if not dacl:
                return protected, ()

            info = _AclSizeInformation()
            if not _advapi32.GetAclInformation(
                dacl,
                ctypes.byref(info),
                ctypes.sizeof(info),
                _AclSizeInformation_CLASS,
            ):
                raise ctypes.WinError(ctypes.get_last_error())

            sids: list[str] = []
            for index in range(info.AceCount):
                ace = ctypes.c_void_p()
                if not _advapi32.GetAce(dacl, index, ctypes.byref(ace)):
                    raise ctypes.WinError(ctypes.get_last_error())
                header = ctypes.cast(ace, ctypes.POINTER(_AceHeader)).contents
                if header.AceType not in _ACE_TYPES_WITH_SID:
                    continue
                sids.append(_sid_to_string(ace.value + _ACE_SID_OFFSET))
            return protected, tuple(sids)
        finally:
            _kernel32.LocalFree(descriptor)

    def _set_owner_only_dacl(path: Path, *, inherit: bool = False) -> None:
        grantees = (current_user_sid(), SYSTEM_SID, ADMINISTRATORS_SID)
        entries = (_ExplicitAccessW * len(grantees))()
        granted_sids: list[ctypes.c_void_p] = []
        acl = ctypes.c_void_p()
        try:
            for entry, sid_text in zip(entries, grantees):
                sid = _sid_from_string(sid_text)
                granted_sids.append(sid)
                entry.grfAccessPermissions = _FILE_ALL_ACCESS
                entry.grfAccessMode = _GRANT_ACCESS
                entry.grfInheritance = (
                    _SUB_CONTAINERS_AND_OBJECTS_INHERIT if inherit else _NO_INHERITANCE
                )
                entry.Trustee.TrusteeForm = _TRUSTEE_IS_SID
                entry.Trustee.TrusteeType = _TRUSTEE_IS_USER
                entry.Trustee.ptstrName = sid.value

            result = _advapi32.SetEntriesInAclW(
                len(grantees), entries, None, ctypes.byref(acl)
            )
            if result:
                raise ctypes.WinError(result)

            result = _advapi32.SetNamedSecurityInfoW(
                str(path),
                _SE_FILE_OBJECT,
                _DACL_SECURITY_INFORMATION | _PROTECTED_DACL_SECURITY_INFORMATION,
                None,
                None,
                acl,
                None,
            )
            if result:
                raise ctypes.WinError(result)
        finally:
            if acl:
                _kernel32.LocalFree(acl)
            for sid in granted_sids:
                _kernel32.LocalFree(sid)

    def _sid_from_string(sid_text: str) -> ctypes.c_void_p:
        sid = ctypes.c_void_p()
        if not _advapi32.ConvertStringSidToSidW(sid_text, ctypes.byref(sid)):
            raise ctypes.WinError(ctypes.get_last_error())
        return sid

    def _sid_to_string(sid: int) -> str:
        text = wintypes.LPWSTR()
        if not _advapi32.ConvertSidToStringSidW(sid, ctypes.byref(text)):
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            return text.value
        finally:
            _kernel32.LocalFree(text)

else:  # pragma: no cover - POSIX

    def _set_owner_only_dacl(path: Path, *, inherit: bool = False) -> None:
        raise OSError("Windows ACLs are only available on Windows")

    def current_user_sid() -> str:
        raise OSError("Windows SIDs are only available on Windows")

    def dacl_summary(path: Path | str) -> tuple[bool, tuple[str, ...]]:
        raise OSError("Windows ACLs are only available on Windows")
