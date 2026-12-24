"""Send files to the Windows Recycle Bin instead of deleting them outright.

Lets the Dataset tab drop a picture in one click, with no confirm dialog, while
a mis-click can still be undone from the Recycle Bin.
"""
import ctypes
from ctypes import wintypes
from pathlib import Path

_FO_DELETE = 0x0003
_FOF_SILENT = 0x0004
_FOF_NOCONFIRMATION = 0x0010
_FOF_ALLOWUNDO = 0x0040
_FOF_NOERRORUI = 0x0400


class _SHFILEOPSTRUCTW(ctypes.Structure):
    _fields_ = [
        ("hwnd", wintypes.HWND),
        ("wFunc", wintypes.UINT),
        ("pFrom", wintypes.LPCWSTR),
        ("pTo", wintypes.LPCWSTR),
        ("fFlags", ctypes.c_ushort),
        ("fAnyOperationsAborted", wintypes.BOOL),
        ("hNameMappings", ctypes.c_void_p),
        ("lpszProgressTitle", wintypes.LPCWSTR),
    ]


def stem_twins(image) -> list:
    """Other pictures sharing this one's name (hero.png + hero.jpg), and so its captions."""
    from core.dataset_manager import SUPPORTED_EXTENSIONS
    p = Path(image)
    return [f for f in p.parent.iterdir()
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
            and f != p and f.stem.lower() == p.stem.lower()]


def recycle_picture(image) -> None:
    """A picture and its caption files to the Recycle Bin. The captions stay when a stem
    twin still needs them. Raises OSError if the shell refuses."""
    p = Path(image)
    captions = [] if stem_twins(p) else [
        p.with_suffix(ext) for ext in (".txt", ".tags", ".nl", ".moss")
        if p.with_suffix(ext).is_file()]
    to_recycle_bin([p] + captions)


def to_recycle_bin(paths) -> None:
    """Move every path in `paths` to the Recycle Bin in one shell call.
    Raises OSError if the shell refuses."""
    paths = [str(p) for p in paths]
    if not paths:
        return
    op = _SHFILEOPSTRUCTW()
    op.wFunc = _FO_DELETE
    op.pFrom = "\0".join(paths) + "\0"     # double-NUL-terminated list
    op.fFlags = _FOF_ALLOWUNDO | _FOF_NOCONFIRMATION | _FOF_SILENT | _FOF_NOERRORUI
    rc = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(op))
    if rc != 0 or op.fAnyOperationsAborted:
        raise OSError(f"Recycle Bin refused the delete (code {rc:#x})")
