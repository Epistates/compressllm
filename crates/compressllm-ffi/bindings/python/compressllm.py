"""Thin zero-dependency Python ctypes wrapper for libcompressllm_ffi."""

from __future__ import annotations

import ctypes
import json
import os
import platform
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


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

    def handoff(
        self, turns: List[Dict[str, str]], max_tokens: int, previous: str = ""
    ) -> Dict[str, Any]:
        """Summarize supplied, scrubbed turns without reading or changing session history."""
        return self.exec_command(
            {"op": "handoff", "turns": turns, "max_tokens": max_tokens, "previous": previous}
        )

    def pack_sections(
        self,
        text: str,
        max_tokens: int,
        weights: Optional[List[List[Any]]] = None,
    ) -> Dict[str, Any]:
        """Pack a multi-section Markdown document into max_tokens via weighted water-filling."""
        cmd: Dict[str, Any] = {
            "op": "pack_sections",
            "text": text,
            "max_tokens": max_tokens,
        }
        if weights is not None:
            cmd["weights"] = weights
        return self.exec_command(cmd)

    def hybrid_handoff(
        self,
        turns: List[Dict[str, str]],
        max_tokens: int,
        complete: Callable[[str, str, int], Optional[str]],
        *,
        input_cap: int,
        previous: str = "",
    ) -> Dict[str, Any]:
        """Call an authorized planner once if needed. Return None from complete to decline."""
        cmd = {
            "op": "handoff",
            "turns": [dict(turn) for turn in turns],
            "max_tokens": max_tokens,
            "previous": previous,
            "planner": {"input_cap": input_cap},
        }
        first = self.exec_command(cmd)
        request = first.get("data", {}).get("request")
        if not first["ok"] or request is None:
            return first
        text = complete(request["system"], request["prompt"], request["max_tokens"])
        if text is None:
            return self.handoff(cmd["turns"], max_tokens, previous)
        cmd["planner"]["reply"] = {"id": request["id"], "text": text}
        return self.exec_command(cmd)

    def compile(
        self, query: str, max_tokens: int, *, draft_link: Optional[Dict[str, str]] = None
    ) -> Dict[str, Any]:
        """Optionally compare two indexed assistant drafts of the same document."""
        cmd = {"op": "compile", "query": query, "max_tokens": max_tokens}
        if draft_link is not None:
            cmd["draft_link"] = draft_link
        return self.exec_command(cmd)

    def search_history(self, query: str, max_tokens: int) -> Dict[str, Any]:
        return self.exec_command(
            {"op": "search_history", "query": query, "max_tokens": max_tokens}
        )

    def recovery_offer(self, query: str, max_tokens: int) -> Dict[str, Any]:
        """Send only the returned text to the reviewer. Keep tickets on the host."""
        return self.exec_command(
            {"op": "recovery_offer", "query": query, "max_tokens": max_tokens}
        )

    def recover_note(self, ticket: Dict[str, Any], key: str) -> Dict[str, Any]:
        """Commit one host-approved source link."""
        return self.exec_command(
            {"op": "recover_note", "repair": {"ticket": ticket, "key": key}}
        )

    def workspace_revision(self, branch_id: int = 0) -> Dict[str, Any]:
        """Capture before dispatch and keep the response data with this tool run."""
        return self.exec_command({"op": "workspace_revision", "branch_id": branch_id})

    def note_offer(self) -> Dict[str, Any]:
        """Keep source and revision on the host. Share only passages and related keys."""
        return self.exec_command({"op": "note_offer"})

    def curate_inline(
        self, offer: Dict[str, Any], links: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Accept only proposed links. The host supplies the original user-turn offer."""
        return self.exec_command(
            {
                "op": "curate_inline",
                "source": offer["source"],
                "revision": offer["revision"],
                "links": links,
            }
        )

    def curate(self, offer: Dict[str, Any], edits: List[Dict[str, Any]]) -> Dict[str, Any]:
        return self.exec_command(
            {"op": "curate", "source": offer["source"], "revision": offer["revision"], "edits": edits}
        )

    def note_index(self) -> Dict[str, Any]:
        return self.exec_command({"op": "note_index"})

    def ingest_turn(
        self,
        role: str,
        content: str,
        *,
        authority: Optional[str] = None,
        sensitivity: Optional[str] = None,
        entities: Optional[List[str]] = None,
        verification: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        cmd: Dict[str, Any] = {"op": "ingest_turn", "role": role, "content": content}
        if authority is not None:
            cmd["authority"] = authority
        if sensitivity is not None:
            cmd["sensitivity"] = sensitivity
        if entities is not None:
            cmd["entities"] = entities
        if verification is not None:
            cmd["verification"] = verification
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
