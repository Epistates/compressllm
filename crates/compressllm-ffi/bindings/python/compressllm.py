"""Thin zero-dependency Python ctypes wrapper for libcompressllm_ffi."""

from __future__ import annotations

import ctypes
import json
import os
import platform
from pathlib import Path
from typing import Any, Dict, List, Optional


def _default_library_path() -> str:
    env_path = os.environ.get("CTX_FFI_LIB")
    if env_path:
        return env_path

    system = platform.system()
    lib_name = {
        "Darwin": "libcompressllm_ffi.dylib",
        "Linux": "libcompressllm_ffi.so",
        "Windows": "compressllm_ffi.dll",
    }.get(system, "libcompressllm_ffi.so")

    repo_root = Path(__file__).resolve().parents[4]
    for profile in ("release", "debug"):
        candidate = repo_root / "target" / profile / lib_name
        if candidate.exists():
            return str(candidate)
    return lib_name


def _load_library(lib_path: Optional[str] = None) -> ctypes.CDLL:
    lib = ctypes.CDLL(lib_path or _default_library_path())
    lib.ctx_session_new.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
    lib.ctx_session_new.restype = ctypes.c_void_p

    lib.ctx_session_exec.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.ctx_session_exec.restype = ctypes.c_void_p

    lib.ctx_version.argtypes = []
    lib.ctx_version.restype = ctypes.c_char_p

    lib.ctx_string_free.argtypes = [ctypes.c_void_p]
    lib.ctx_string_free.restype = None

    lib.ctx_session_free.argtypes = [ctypes.c_void_p]
    lib.ctx_session_free.restype = None
    return lib


class CompressLlmSession:
    """Thin wrapper over CtxSessionHandle exposing JSON BridgeCommand operations."""

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        lib_path: Optional[str] = None,
    ) -> None:
        self._lib = _load_library(lib_path)
        cfg_bytes = json.dumps(config).encode("utf-8") if config is not None else None
        err_ptr = ctypes.c_void_p()
        self._handle = self._lib.ctx_session_new(cfg_bytes, ctypes.byref(err_ptr))
        if not self._handle:
            reason = "unknown error"
            if err_ptr.value:
                reason = ctypes.cast(err_ptr, ctypes.c_char_p).value.decode("utf-8", "replace")
                self._lib.ctx_string_free(err_ptr)
            raise ValueError(f"Failed to initialize compressllm-ffi session: {reason}")

    def __enter__(self) -> "CompressLlmSession":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.ctx_session_free(self._handle)
            self._handle = None

    def exec_command(self, cmd: Dict[str, Any]) -> Dict[str, Any]:
        if not self._handle:
            raise RuntimeError("CompressLlmSession has already been closed")
        payload = json.dumps(cmd).encode("utf-8")
        raw_ptr = self._lib.ctx_session_exec(self._handle, payload)
        if not raw_ptr:
            raise RuntimeError("ctx_session_exec returned NULL")
        try:
            raw_json = ctypes.cast(raw_ptr, ctypes.c_char_p).value.decode("utf-8")
            return json.loads(raw_json)
        finally:
            self._lib.ctx_string_free(raw_ptr)

    def ingest_turn(
        self,
        role: str,
        content: str,
        *,
        authority: Optional[str] = None,
        sensitivity: Optional[str] = None,
        entities: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        cmd: Dict[str, Any] = {"op": "ingest_turn", "role": role, "content": content}
        if authority is not None:
            cmd["authority"] = authority
        if sensitivity is not None:
            cmd["sensitivity"] = sensitivity
        if entities is not None:
            cmd["entities"] = entities
        return self.exec_command(cmd)

    def pin_constraint(self, text: str, authority: str = "system") -> Dict[str, Any]:
        return self.exec_command(
            {"op": "pin_constraint", "text": text, "authority": authority}
        )

    def assemble(self, profile: Optional[str] = None) -> Dict[str, Any]:
        cmd: Dict[str, Any] = {"op": "assemble"}
        if profile is not None:
            cmd["profile"] = profile
        return self.exec_command(cmd)

    def recall(
        self, target: str, query: Optional[str] = None, page: int = 1
    ) -> Dict[str, Any]:
        cmd: Dict[str, Any] = {"op": "recall", "target": target, "page": page}
        if query is not None:
            cmd["query"] = query
        return self.exec_command(cmd)

    def stats(self) -> Dict[str, Any]:
        return self.exec_command({"op": "stats"})
