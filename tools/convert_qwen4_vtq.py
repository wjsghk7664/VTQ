#!/usr/bin/env python3
"""Multi-GPU Volta sm_70 GGUF v3 -> VTQ 1.0 Converter & Low-RAM Sharded Assembler.

Directly converts single-shard or multi-shard BF16, FP16, FP32, or Q8_0 GGUF masters into VTQ 1.0
GGUF v3 models across the 2.2 .. 5.1 bpw ladder (defaulting to the 5.1bpw lossless tier: VTQ_T5
routed MoE experts + untouched dense/router/embedded-MTP layers + optional shared PLE shard).

Keeps source file descriptors and read-only memory mappings open from header parsing through encoding
to prevent TOCTOU races, stages outputs on the target filesystem, and publishes updates transactionally
with automatic hardlink/symlink rollback on failure.

Copyright 2026 VTQ Contributors
SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import errno
import io
import json
import math
import mmap
import os
import queue
import re
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

if os.name == "nt":
    import ctypes.wintypes as _wintypes
    import msvcrt
else:
    import fcntl

VTQ_INFO = {
    64: ("VTQ_T2",   34),
    65: ("VTQ_T2P5", 42),
    66: ("VTQ_T3",   50),
    67: ("VTQ_T3P5", 58),
    68: ("VTQ_T4",   66),
    69: ("VTQ_T5",   82),
}

# Standard GGML tensor types: ttype -> (block_elems, block_bytes)
GGML_TYPE_TRAITS: dict[int, tuple[int, int]] = {
    0:  (1,   4),    # F32
    1:  (1,   2),    # F16
    2:  (32,  18),   # Q4_0
    3:  (32,  20),   # Q4_1
    6:  (32,  22),   # Q5_0
    7:  (32,  24),   # Q5_1
    8:  (32,  34),   # Q8_0
    9:  (32,  36),   # Q8_1
    10: (256, 84),   # Q2_K
    11: (256, 110),  # Q3_K
    12: (256, 144),  # Q4_K
    13: (256, 176),  # Q5_K
    14: (256, 210),  # Q6_K
    15: (256, 292),  # Q8_K
    16: (256, 66),   # IQ2_XXS
    17: (256, 74),   # IQ2_XS
    18: (256, 98),   # IQ3_XXS
    19: (256, 50),   # IQ1_S
    20: (32,  18),   # IQ4_NL
    21: (256, 110),  # IQ3_S
    22: (256, 82),   # IQ2_S
    23: (256, 136),  # IQ4_XS
    24: (1,   1),    # I8
    25: (1,   2),    # I16
    26: (1,   4),    # I32
    27: (1,   8),    # I64
    28: (1,   8),    # F64
    29: (256, 56),   # IQ1_M
    30: (1,   2),    # BF16
    **{vt: (128, info[1]) for vt, info in VTQ_INFO.items()},
}

UNQUANTIZED_TYPES = {0, 1, 24, 25, 26, 27, 28, 30}

ENCODABLE_SRC_TYPES = {
    0:  "F32",
    1:  "F16",
    8:  "Q8_0",
    30: "BF16",
}

GGML_TYPE_NAMES: dict[int, str] = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
    19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
    24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M",
    30: "BF16",
    **{vt: info[0] for vt, info in VTQ_INFO.items()},
}


def _canonical_tensor_role(name: str) -> str:
    return name[:-7] if name.endswith(".weight") else name


def _is_ple_token_embd_name(name: str) -> bool:
    return _canonical_tensor_role(name) == "per_layer_token_embd"


def _is_owned_first_shard_filename(fname: str, model_prefix: str) -> bool:
    if fname == f"{model_prefix}.gguf":
        return True
    return re.fullmatch(rf"{re.escape(model_prefix)}-00001-of-\d{{5}}\.gguf", fname) is not None

ENCODER_SYMBOLS = {
    0:  "vtq128_encode_f32",
    1:  "vtq128_encode_f16",
    8:  "vtq128_encode_q8_0",
    30: "vtq128_encode_bf16",
}

IMATRIX_ENCODER_SYMBOLS = {
    0:  "vtq128_encode_f32_imatrix",
    1:  "vtq128_encode_f16_imatrix",
    8:  "vtq128_encode_q8_0_imatrix",
    30: "vtq128_encode_bf16_imatrix",
}

EVAL_SYMBOLS = {
    0:  "vtq128_eval_f32",
    1:  "vtq128_eval_f16",
    8:  "vtq128_eval_q8_0",
    30: "vtq128_eval_bf16",
}

DENSE_GU_ROLE_SUFFIXES = (
    ".attn_q",
    ".attn_k",
    ".attn_v",
    ".attn_qkv",
    ".ffn_gate",
    ".ffn_up",
    ".ffn_gate_up",
    ".ffn_gate_shexp",
    ".ffn_up_shexp",
)
DENSE_DN_ROLE_SUFFIXES = (
    ".attn_output",
    ".ffn_down",
    ".ffn_down_shexp",
)


def _get_vtq_codec_module():
    py_dir = str(Path(__file__).resolve().parent.parent / "python")
    if py_dir not in sys.path:
        sys.path.insert(0, py_dir)
    import vtq_codec as vc
    return vc

TIERS = {
    "2.2bpw": {"gu": 64, "dn": 64},
    "2.8bpw": {"gu": 65, "dn": 66},
    "3.4bpw": {"gu": 66, "dn": 67},
    "3.7bpw": {"gu": 67, "dn": 67},
    "4.2bpw": {"gu": 68, "dn": 68},
    "4.5bpw": {"gu": 68, "dn": 69},
    "5.1bpw": {"gu": 69, "dn": 69},
}

MOE_GU_ROLE_SUFFIXES = (
    ".ffn_gate_exps",
    ".ffn_up_exps",
    ".ffn_gate_up_exps",
)
MOE_DN_ROLE_SUFFIXES = (
    ".ffn_down_exps",
)
MOE_EXPERT_ROLE_SUFFIXES = MOE_GU_ROLE_SUFFIXES + MOE_DN_ROLE_SUFFIXES

MOE_GU_SUFFIXES = tuple(f"{s}.weight" for s in MOE_GU_ROLE_SUFFIXES)
MOE_DN_SUFFIXES = tuple(f"{s}.weight" for s in MOE_DN_ROLE_SUFFIXES)
MOE_EXPERT_SUFFIXES = MOE_GU_SUFFIXES + MOE_DN_SUFFIXES
KNOWN_AUX_LINKS = ("KO-DMTP-v3", "qwen4_ko_vocab64k_ids.txt")


def _is_moe_gu_tensor(name: str) -> bool:
    return _canonical_tensor_role(name).endswith(MOE_GU_ROLE_SUFFIXES)


def _is_moe_dn_tensor(name: str) -> bool:
    return _canonical_tensor_role(name).endswith(MOE_DN_ROLE_SUFFIXES)


def _matches_preserve_prefix(name: str, preserve_prefixes: tuple[str, ...]) -> bool:
    if not preserve_prefixes:
        return False
    role = _canonical_tensor_role(name)
    return any(name.startswith(pfx) or role.startswith(pfx) for pfx in preserve_prefixes)


def _format_output_shard_filename(model_prefix: str, shard_idx_0: int, total_shards: int) -> tuple[str, bool]:
    """Return `(shard_filename, write_split_kvs)` for output shard `shard_idx_0` of `total_shards`.

    Uses explicit `-00001-of-00001.gguf` (plus `split.*` KVs) whenever `total_shards == 1` and `f'{model_prefix}.gguf'`
    would match `SPLIT_RE` (`*-NNNNN-of-MMMMM.gguf`), preventing single-file outputs from being misread as multi-shard splits.
    """
    if total_shards == 1 and SPLIT_RE.match(f"{model_prefix}.gguf") is None:
        return f"{model_prefix}.gguf", False
    return f"{model_prefix}-{shard_idx_0 + 1:05d}-of-{total_shards:05d}.gguf", True

GGUF_ALIGN = 32
GGML_QNT_VERSION = 2
MAX_SHARD_BYTES = 19_850_000_000
SPLIT_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$")


def align_up(v: int, a: int = GGUF_ALIGN) -> int:
    return (v + a - 1) & ~(a - 1)


def ggml_nbytes(dims: tuple[int, ...], ttype: int) -> int:
    if ttype not in GGML_TYPE_TRAITS:
        raise ValueError(f"Unsupported GGUF tensor type {ttype}")
    blk_elems, blk_bytes = GGML_TYPE_TRAITS[ttype]
    n = 1
    for d in dims:
        if d <= 0:
            raise ValueError(f"Invalid non-positive GGUF tensor dimension in {dims}")
        n *= d
    if blk_elems > 1:
        lead = dims[0] if dims else n
        if lead % blk_elems != 0 or n % blk_elems != 0:
            raise ValueError(
                f"Tensor dims {dims} (ne0={lead}, n={n}) not divisible by block size {blk_elems} for type {ttype}"
            )
    return (n // blk_elems) * blk_bytes


def _parse_gguf_stream(f: io.BufferedIOBase | mmap.mmap, file_size: int, path: str):
    if f.read(4) != b"GGUF":
        raise ValueError(f"Not a GGUF file: {path}")
    hdr = f.read(20)
    if len(hdr) != 20:
        raise ValueError(f"Truncated GGUF header in {path}")
    ver, n_tensors, n_kv = struct.unpack("<IQQ", hdr)
    if ver not in (2, 3):
        raise ValueError(f"Unsupported GGUF version {ver} in {path}")

    def rbytes(nb: int) -> bytes:
        b = f.read(nb)
        if len(b) != nb:
            raise ValueError(f"Unexpected EOF while parsing GGUF metadata in {path}")
        return b

    def rstr() -> str:
        ln = struct.unpack("<Q", rbytes(8))[0]
        return rbytes(ln).decode("utf-8")

    def rval(vt: int):
        if vt == 0: return struct.unpack("<B", rbytes(1))[0]
        if vt == 1: return struct.unpack("<b", rbytes(1))[0]
        if vt == 2: return struct.unpack("<H", rbytes(2))[0]
        if vt == 3: return struct.unpack("<h", rbytes(2))[0]
        if vt == 4: return struct.unpack("<I", rbytes(4))[0]
        if vt == 5: return struct.unpack("<i", rbytes(4))[0]
        if vt == 6: return struct.unpack("<f", rbytes(4))[0]
        if vt == 7: return bool(struct.unpack("<B", rbytes(1))[0])
        if vt == 8: return rstr()
        if vt == 9:
            et, cnt = struct.unpack("<IQ", rbytes(12))
            return (et, [rval(et) for _ in range(cnt)])
        if vt == 10: return struct.unpack("<Q", rbytes(8))[0]
        if vt == 11: return struct.unpack("<q", rbytes(8))[0]
        if vt == 12: return struct.unpack("<d", rbytes(8))[0]
        raise ValueError(f"Unknown GGUF kv type {vt}")

    kvs = []
    for _ in range(n_kv):
        k = rstr()
        vt = struct.unpack("<I", rbytes(4))[0]
        kvs.append((k, vt, rval(vt)))

    tensors = []
    seen_names: set[str] = set()
    for _ in range(n_tensors):
        name = rstr()
        if name in seen_names:
            raise ValueError(f"Duplicate tensor {name!r} inside {path}")
        seen_names.add(name)
        nd = struct.unpack("<I", rbytes(4))[0]
        dims = struct.unpack(f"<{nd}Q", rbytes(8 * nd))
        tt, off = struct.unpack("<IQ", rbytes(12))
        tensors.append({
            "name": name,
            "dims": dims,
            "type": tt,
            "off": off,
            "nbytes": ggml_nbytes(dims, tt),
            "src_path": path,
        })

    align = GGUF_ALIGN
    for k, _, v in kvs:
        if k == "general.alignment":
            align = int(v)
            if align <= 0 or (align & (align - 1)) != 0:
                raise ValueError(f"Invalid general.alignment={align} in {path}")

    header_end = f.tell()
    data_offset = align_up(header_end, align) if n_tensors > 0 else header_end
    if data_offset > file_size:
        raise ValueError(f"Truncated GGUF file {path}: data_offset={data_offset} > size={file_size}")

    for t in tensors:
        if t["off"] < 0 or (t["off"] % align) != 0:
            raise ValueError(
                f"Misaligned GGUF tensor {t['name']!r} in {path}: offset={t['off']} not aligned to {align}"
            )
        end_pos = data_offset + t["off"] + t["nbytes"]
        if end_pos > file_size:
            raise ValueError(
                f"Truncated GGUF tensor {t['name']!r} in {path}: requires {end_pos} bytes, file has {file_size}"
            )
        t["data_offset"] = data_offset

    # Verify non-overlapping tensor intervals within the shard:
    ordered_t = sorted((t for t in tensors if t["nbytes"] > 0), key=lambda x: x["off"])
    for i in range(1, len(ordered_t)):
        prev_t, cur_t = ordered_t[i - 1], ordered_t[i]
        prev_end = prev_t["off"] + prev_t["nbytes"]
        if prev_end > cur_t["off"]:
            raise ValueError(
                f"Overlapping GGUF tensors in {path}: {prev_t['name']!r} [{prev_t['off']}, {prev_end}) "
                f"overlaps {cur_t['name']!r} at offset {cur_t['off']}"
            )

    return ver, kvs, tensors, data_offset, align


def parse_gguf(path: str):
    with open(path, "rb") as f:
        try:
            file_size = os.fstat(f.fileno()).st_size
        except Exception:
            f.seek(0, os.SEEK_END)
            file_size = f.tell()
            f.seek(0)
        return _parse_gguf_stream(f, file_size, path)


class _OpenShard:
    """Holds an open GGUF file + mmap + numpy view from initial header validation through encoding."""

    def __init__(self, path: str):
        import numpy as np

        self.path = path
        self.f_obj = open(path, "rb")
        self.mm_obj: mmap.mmap | None = None
        self.np_obj: object = None
        self.base_addr: int = 0
        self.is_external_ple_slot: bool = False
        try:
            try:
                self.file_size = os.fstat(self.f_obj.fileno()).st_size
                can_mmap = self.file_size > 0
            except Exception:
                self.f_obj.seek(0, os.SEEK_END)
                self.file_size = self.f_obj.tell()
                self.f_obj.seek(0)
                can_mmap = False

            if can_mmap:
                self.mm_obj = mmap.mmap(self.f_obj.fileno(), self.file_size, access=mmap.ACCESS_READ)
                self.parsed = _parse_gguf_stream(self.mm_obj, self.file_size, path)
                self.np_obj = np.frombuffer(self.mm_obj, dtype=np.uint8)
                self.base_addr = int(self.np_obj.ctypes.data)
            else:
                # Fallback for mocked/in-memory streams without real fileno():
                raw = self.f_obj.read()
                self.file_size = len(raw)
                self.parsed = _parse_gguf_stream(io.BytesIO(raw), self.file_size, path)
                self.np_obj = np.frombuffer(raw, dtype=np.uint8)
                self.base_addr = int(self.np_obj.ctypes.data)
                self._raw_bytes = raw
        except Exception:
            self.close()
            raise

    def read_slice(self, start: int, end: int) -> bytes:
        if start < 0 or end < start or end > self.file_size:
            raise ValueError(f"Out-of-bounds shard slice [{start}, {end}) on {self.path} (size={self.file_size})")
        if self.mm_obj is not None:
            if end > len(self.mm_obj):
                raise ValueError(f"Out-of-bounds mmap slice [{start}, {end}) on {self.path}")
            return self.mm_obj[start:end]
        return self._raw_bytes[start:end]

    def close(self) -> None:
        self.base_addr = 0
        self.np_obj = None
        if self.mm_obj is not None:
            self.mm_obj.close()
            self.mm_obj = None
        if self.f_obj is not None:
            self.f_obj.close()
            self.f_obj = None


def _model_declares_ple(kv_map: dict[str, object]) -> bool:
    arch = kv_map.get("general.architecture")
    if not isinstance(arch, str):
        return False
    for key in (
        f"{arch}.embedding_length_per_layer_input",
        f"{arch}.embedding_length_per_layer",
    ):
        val = kv_map.get(key)
        if isinstance(val, int) and val > 0:
            return True
    ple_layers = kv_map.get(f"{arch}.ple.layers")
    if isinstance(ple_layers, tuple) and len(ple_layers) == 2 and len(ple_layers[1]) > 0:
        return True
    return False


def _read_text_utf8_shared(path: Path) -> str:
    """Read a UTF-8 text file while allowing concurrent atomic replacement (`FILE_SHARE_DELETE` on Windows)."""
    if _is_reparse_or_symlink(path):
        raise PermissionError(f"Refusing to read symlinked or reparse-point metadata file: {path}")
    if os.name != "nt":
        return path.read_text(encoding="utf-8")

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    create_file = kernel32.CreateFileW
    create_file.argtypes = [
        _wintypes.LPCWSTR, _wintypes.DWORD, _wintypes.DWORD,
        ctypes.c_void_p, _wintypes.DWORD, _wintypes.DWORD, _wintypes.HANDLE,
    ]
    create_file.restype = _wintypes.HANDLE
    read_file_fn = kernel32.ReadFile
    read_file_fn.argtypes = [
        _wintypes.HANDLE, ctypes.c_void_p, _wintypes.DWORD,
        ctypes.POINTER(_wintypes.DWORD), ctypes.c_void_p,
    ]
    read_file_fn.restype = _wintypes.BOOL
    close_handle = kernel32.CloseHandle
    close_handle.argtypes = [_wintypes.HANDLE]
    close_handle.restype = _wintypes.BOOL

    generic_read = 0x80000000
    share_rwd = 0x00000001 | 0x00000002 | 0x00000004  # FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE
    open_existing = 3
    file_attr_normal = 0x00000080
    invalid_handle = ctypes.c_void_p(-1).value

    h = create_file(str(path), generic_read, share_rwd, None, open_existing, file_attr_normal, None)
    h_val = ctypes.cast(h, ctypes.c_void_p).value
    if h_val is None or h_val == invalid_handle:
        err = ctypes.get_last_error()
        if err in (2, 3):
            raise FileNotFoundError(err, "File not found", str(path))
        raise PermissionError(err, f"CreateFileW failed (WinError {err})", str(path))
    try:
        chunks: list[bytes] = []
        buf = ctypes.create_string_buffer(65536)
        n_read = _wintypes.DWORD(0)
        while True:
            ok = read_file_fn(h, buf, 65536, ctypes.byref(n_read), None)
            if not ok:
                err = ctypes.get_last_error()
                raise OSError(err, f"ReadFile failed (WinError {err})", str(path))
            if n_read.value == 0:
                break
            chunks.append(buf.raw[: n_read.value])
        return b"".join(chunks).decode("utf-8")
    finally:
        close_handle(h)


def _classify_final_shard_in_manifest(shard1_path: Path, final_shard_name: str, total: int) -> str:
    """Inspect any matching checkpoint manifest for `shard1_path` and classify `final_shard_name` as `'ple'`, `'core'`, or `'none'`."""
    prefix_m = SPLIT_RE.match(shard1_path.name)
    if not prefix_m:
        return "none"
    prefix = prefix_m.group(1)
    candidates = [
        shard1_path.parent / f"{prefix}.manifest.json",
        shard1_path.parent / "manifest.json",
    ]
    if shard1_path.parent.parent.name == ".vtq_versions":
        candidates.append(shard1_path.parent.parent.parent / f"{prefix}.manifest.json")

    for mf_cand in candidates:
        if _is_reparse_or_symlink(mf_cand) or not mf_cand.is_file():
            continue
        try:
            mf = json.loads(_read_text_utf8_shared(mf_cand))
            if not isinstance(mf, dict):
                continue
            if mf_cand.name == "manifest.json":
                if mf.get("model") != prefix:
                    continue
            elif "model" in mf and mf.get("model") != prefix:
                continue
            shards = mf.get("shards")
            if not isinstance(shards, list) or len(shards) != total:
                continue
            names_ok = True
            for s_entry in shards:
                if not isinstance(s_entry, dict) or not isinstance(s_entry.get("file"), str) or not s_entry["file"]:
                    names_ok = False
                    break
                fp = Path(s_entry["file"])
                if fp.is_absolute() or fp.drive or fp.root or ".." in fp.parts:
                    names_ok = False
                    break
            if not names_ok:
                continue
            if Path(shards[0]["file"]).name != shard1_path.name:
                continue
            last = shards[-1]
            if Path(last["file"]).name != final_shard_name:
                continue
            if (
                last.get("tensors") == 1
                and last.get("role") != "core"
                and (
                    bool(last.get("shared_ple"))
                    or bool(last.get("symlink"))
                    or last.get("role") == "ple"
                )
            ):
                return "ple"
            return "core"
        except Exception:
            continue
    return "none"


def _manifest_confirms_final_ple_shard(shard1_path: Path, missing_shard_name: str, total: int) -> bool:
    return _classify_final_shard_in_manifest(shard1_path, missing_shard_name, total) == "ple"


def _is_reparse_or_symlink(p: Path) -> bool:
    """Return True if `p` is a symlink, Windows NTFS junction, or any filesystem reparse point."""
    if p.is_symlink() or (hasattr(p, "is_junction") and p.is_junction()):
        return True
    try:
        st = os.lstat(p)
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode):
        return True
    file_attrs = getattr(st, "st_file_attributes", 0)
    reparse_bit = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    return bool(file_attrs & reparse_bit)


def _same_open_file(sh_a: _OpenShard | None, sh_b: _OpenShard | None) -> bool:
    """Return True if two open shard handles refer to the exact same underlying file/inode (including hardlinks)."""
    if sh_a is None or sh_b is None:
        return False
    if sh_a is sh_b:
        return True
    try:
        if sh_a.f_obj is not None and sh_b.f_obj is not None:
            st_a = os.fstat(sh_a.f_obj.fileno())
            st_b = os.fstat(sh_b.f_obj.fileno())
            if st_a.st_ino != 0 and st_b.st_ino != 0:
                return os.path.samestat(st_a, st_b)
    except (OSError, ValueError, AttributeError):
        pass
    try:
        return os.path.samefile(sh_a.path, sh_b.path)
    except OSError:
        return Path(sh_a.path).resolve() == Path(sh_b.path).resolve()


def _same_file_paths(pa: Path, pb: Path) -> bool:
    try:
        return os.path.samefile(pa, pb)
    except OSError:
        return pa.resolve() == pb.resolve()


def _is_valid_owned_shard_filename(fname: str, model_prefix: str) -> bool:
    if fname == f"{model_prefix}.gguf":
        return True
    return re.fullmatch(rf"{re.escape(model_prefix)}-\d{{5}}-of-\d{{5}}\.gguf", fname) is not None


def _extract_validated_manifest_shard_name(
    raw_file: object,
    model_prefix: str,
    expected_ver_rel: tuple[str, str] | None,
) -> str | None:
    """Validate `shards[i]['file']` against `model_prefix` and return the bare shard filename inside `ver_dir`."""
    if not isinstance(raw_file, str) or not raw_file:
        return None
    fp = Path(raw_file)
    if fp.is_absolute() or fp.drive or fp.root:
        return None
    parts = fp.parts
    if len(parts) == 1:
        fname = parts[0]
    elif expected_ver_rel is not None and len(parts) == 3 and (parts[0], parts[1]) == expected_ver_rel:
        fname = parts[2]
    else:
        return None
    if fname in ("", ".", "..") or not _is_valid_owned_shard_filename(fname, model_prefix):
        return None
    return fname


def _manifest_declared_logical_names(mf: dict, model_prefix: str) -> set[str]:
    names: set[str] = set()
    shards = mf.get("shards")
    if isinstance(shards, list):
        for sh in shards:
            if isinstance(sh, dict) and isinstance(sh.get("file"), str):
                bn = Path(sh["file"]).name
                if _is_valid_owned_shard_filename(bn, model_prefix):
                    names.add(bn)
    for key in ("links", "copied_aux"):
        items = mf.get(key)
        if isinstance(items, list):
            for it in items:
                if isinstance(it, str) and it in KNOWN_AUX_LINKS:
                    names.add(it)
    return names


def _read_manifest_file(
    mf_path: Path,
    expected_model: str | None = None,
) -> tuple[dict, Path, Path] | None:
    """Read and validate `(manifest_dict, manifest_path, version_dir)` from an explicit `*.manifest.json` file."""
    if not mf_path.name.endswith(".manifest.json") or _is_reparse_or_symlink(mf_path) or not mf_path.is_file():
        return None
    file_prefix = mf_path.name[: -len(".manifest.json")]
    if not file_prefix:
        return None
    if expected_model is not None and file_prefix != expected_model:
        return None
    parent_raw = mf_path.parent
    if _is_reparse_or_symlink(parent_raw) or not parent_raw.is_dir():
        return None
    parent = Path(os.path.abspath(str(parent_raw)))
    try:
        mf = json.loads(_read_text_utf8_shared(mf_path))
        if (
            not isinstance(mf, dict)
            or mf.get("model") != file_prefix
            or not str(mf.get("format", "")).startswith("VTQ ")
            or not isinstance(mf.get("shards"), list)
            or not mf["shards"]
        ):
            return None
        expected_ver_rel: tuple[str, str] | None = None
        if parent.parent.name == ".vtq_versions":
            vroot = parent.parent
            if _is_reparse_or_symlink(vroot) or not vroot.is_dir() or _is_reparse_or_symlink(vroot.parent):
                return None
            ver_dir = parent
        else:
            vdir_rel = mf.get("version_dir")
            if isinstance(vdir_rel, str) and vdir_rel:
                rel_parts = Path(vdir_rel).parts
                if len(rel_parts) != 2 or rel_parts[0] != ".vtq_versions" or rel_parts[1] in ("", ".", ".."):
                    return None
                vroot = parent / rel_parts[0]
                ver_dir = vroot / rel_parts[1]
                if (
                    _is_reparse_or_symlink(vroot)
                    or not vroot.is_dir()
                    or _is_reparse_or_symlink(ver_dir)
                    or not ver_dir.is_dir()
                ):
                    return None
                expected_ver_rel = (rel_parts[0], rel_parts[1])
            else:
                ver_dir = parent

        # Strictly validate every shard filename in `mf["shards"]` so no manifest can escape `ver_dir`:
        for sh in mf["shards"]:
            if not isinstance(sh, dict):
                return None
            if _extract_validated_manifest_shard_name(sh.get("file"), file_prefix, expected_ver_rel) is None:
                return None

        return mf, Path(os.path.abspath(str(mf_path))), ver_dir
    except Exception:
        return None


def _read_checkpoint_manifest_info(
    out_dir: Path,
    allow_renamed_dir: bool = False,
) -> tuple[dict, Path, Path] | None:
    """Read `(manifest_dict, manifest_path, version_dir)` from a VTQ checkpoint directory."""
    if not out_dir.exists() or _is_reparse_or_symlink(out_dir) or not out_dir.is_dir():
        return None
    abs_dir = Path(os.path.abspath(str(out_dir)))
    model_prefix = abs_dir.name
    if model_prefix:
        direct = _read_manifest_file(abs_dir / f"{model_prefix}.manifest.json", expected_model=model_prefix)
        if direct is not None:
            return direct
    if not allow_renamed_dir:
        return None
    valid_candidates: list[tuple[dict, Path, Path]] = []
    try:
        for item in sorted(abs_dir.iterdir()):
            if item.name.endswith(".manifest.json"):
                parsed = _read_manifest_file(item, expected_model=None)
                if parsed is not None:
                    valid_candidates.append(parsed)
    except OSError:
        return None
    return valid_candidates[0] if len(valid_candidates) == 1 else None


def _resolve_version_dir_manifest(ver_dir: Path) -> tuple[dict, Path, Path] | None:
    """Validate a `.vtq_versions/<ver_id>` directory and return `(manifest_dict, manifest_path, ver_dir)`."""
    if not ver_dir.exists() or _is_reparse_or_symlink(ver_dir) or not ver_dir.is_dir():
        return None
    abs_ver = Path(os.path.abspath(str(ver_dir)))
    vroot = abs_ver.parent
    if vroot.name != ".vtq_versions" or _is_reparse_or_symlink(vroot) or not vroot.is_dir():
        return None
    out_dir = vroot.parent
    if not out_dir.is_dir() or _is_reparse_or_symlink(out_dir):
        return None
    direct = _read_manifest_file(abs_ver / f"{out_dir.name}.manifest.json", expected_model=out_dir.name)
    if direct is not None:
        return direct
    valid_candidates: list[tuple[dict, Path, Path]] = []
    try:
        for item in sorted(abs_ver.iterdir()):
            if item.name.endswith(".manifest.json"):
                parsed = _read_manifest_file(item, expected_model=None)
                if parsed is not None:
                    valid_candidates.append(parsed)
    except OSError:
        return None
    return valid_candidates[0] if len(valid_candidates) == 1 else None


def _is_pinned_version_input(path_or_dir: str | Path) -> bool:
    abs_p = Path(os.path.abspath(str(path_or_dir)))
    return abs_p.parent.name == ".vtq_versions" or abs_p.parent.parent.name == ".vtq_versions"


def _validated_first_core_shard(mf: dict, ver_dir: Path) -> Path:
    """Return the verified shard-0 path strictly contained inside `ver_dir` (never escaping outside)."""
    model_prefix = str(mf["model"])
    shard0_name = Path(str(mf["shards"][0]["file"])).name
    if not _is_valid_owned_shard_filename(shard0_name, model_prefix):
        raise FileNotFoundError(f"Invalid first shard name in manifest: {shard0_name!r}")
    target = ver_dir / shard0_name
    if target.parent != ver_dir or _is_reparse_or_symlink(target) or not target.is_file():
        raise FileNotFoundError(f"Active core checkpoint shard not found inside version directory: {target}")
    return target


PER_SHARD_ALLOWED_DIFF_KVS = frozenset({"general.alignment", "general.file_type", "vtq.version"})


def _resolve_managed_file_symlink(leaf_path: Path, *, allow_dir: bool = False) -> tuple[Path, Path] | None:
    """If `leaf_path` is a symlink chain targeting an entry inside a managed `.vtq_versions/<ver_id>` directory,
    return `(entry_inside_ver_dir, ver_dir)` at the first hop entering `.vtq_versions/<ver_id>`."""
    cur = leaf_path
    seen: set[str] = set()
    for _ in range(40):
        if not _is_reparse_or_symlink(cur):
            return None
        cur_key = os.path.normcase(os.path.abspath(str(cur)))
        if cur_key in seen:
            raise FileNotFoundError(f"Symlink loop while resolving checkpoint path: {leaf_path}")
        seen.add(cur_key)
        try:
            raw_target = os.readlink(cur)
        except OSError:
            return None
        if os.name == "nt":
            if raw_target.startswith("\\\\?\\UNC\\"):
                raw_target = "\\\\" + raw_target[8:]
            elif raw_target.startswith("\\\\?\\"):
                raw_target = raw_target[4:]
        tp = Path(raw_target)
        next_lex = Path(os.path.normpath(str(tp if tp.is_absolute() else (cur.parent / tp))))
        next_parent = Path(os.path.realpath(str(next_lex.parent))) if next_lex.parent.exists() else next_lex.parent
        cur = next_parent / next_lex.name
        if next_parent.parent.name == ".vtq_versions":
            if (
                _is_reparse_or_symlink(next_parent)
                or _is_reparse_or_symlink(next_parent.parent)
                or _is_reparse_or_symlink(next_parent.parent.parent)
            ):
                raise FileNotFoundError(f"Invalid version directory container: {next_parent}")
            if not (cur.is_file() or (allow_dir and cur.is_dir())):
                raise FileNotFoundError(f"Checkpoint shard not found: {leaf_path}")
            return cur, next_parent
    raise FileNotFoundError(f"Symlink recursion limit exceeded while resolving checkpoint path: {leaf_path}")


def _resolve_serving_target(path_or_dir: str | Path) -> tuple[Path, Path | None, bool]:
    """Unified read-path resolver returning `(entry_shard_path, managed_version_dir_or_None, was_pinned_to_version)`.

    Canonicalizes the physical checkpoint root via `os.path.realpath` once after leaf symlink checks so `.reader.lock`
    and all returned shard paths always bind to the exact same physical directory across parent symlink switches.
    """
    raw_p = Path(path_or_dir)
    p_lex = Path(os.path.abspath(str(raw_p)))

    # Case 1: `p` is an explicit `*.manifest.json` file (either at checkpoint root, renamed dir, or inside `.vtq_versions/<ver>`)
    if p_lex.name.endswith(".manifest.json"):
        if _is_reparse_or_symlink(raw_p):
            raise FileNotFoundError(f"Refusing to resolve symlinked VTQ manifest: {raw_p}")
        if p_lex.parent.parent.name == ".vtq_versions":
            if _is_reparse_or_symlink(p_lex.parent) or _is_reparse_or_symlink(p_lex.parent.parent):
                raise FileNotFoundError(f"Invalid version directory container: {p_lex.parent}")
            ckpt_real = Path(os.path.realpath(str(p_lex.parent.parent.parent)))
            p = ckpt_real / ".vtq_versions" / p_lex.parent.name / p_lex.name
        else:
            if _is_reparse_or_symlink(p_lex.parent):
                raise FileNotFoundError(f"Checkpoint directory must not be a symlink or junction: {p_lex.parent}")
            p = Path(os.path.realpath(str(p_lex.parent))) / p_lex.name
        minfo = _read_manifest_file(p, expected_model=None)
        if minfo is None:
            raise FileNotFoundError(f"Valid VTQ checkpoint manifest not found: {raw_p}")
        mf, mf_abs, ver_dir = minfo
        target = _validated_first_core_shard(mf, ver_dir)
        pinned = (mf_abs.parent.parent.name == ".vtq_versions")
        managed = ver_dir if (pinned or ver_dir != mf_abs.parent) else None
        return target, managed, pinned

    # Case 2: `p` is already a `.vtq_versions/<ver_id>` directory
    if p_lex.parent.name == ".vtq_versions":
        if _is_reparse_or_symlink(raw_p) or _is_reparse_or_symlink(p_lex.parent):
            raise FileNotFoundError(f"Versioned VTQ directory must not be a symlink or junction: {raw_p}")
        ckpt_real = Path(os.path.realpath(str(p_lex.parent.parent)))
        p = ckpt_real / ".vtq_versions" / p_lex.name
        vinfo = _resolve_version_dir_manifest(p)
        if vinfo is None:
            raise FileNotFoundError(f"Versioned VTQ checkpoint not found: {raw_p}")
        mf, _, ver_dir = vinfo
        target = _validated_first_core_shard(mf, ver_dir)
        return target, ver_dir, True

    # Case 3: `p` is already a shard/file inside `.vtq_versions/<ver_id>/` (e.g. `resolve_serving_path(out_dir)` output)
    if p_lex.parent.parent.name == ".vtq_versions":
        if _is_reparse_or_symlink(p_lex.parent) or _is_reparse_or_symlink(p_lex.parent.parent):
            raise FileNotFoundError(f"Invalid version directory container: {p_lex.parent}")
        ckpt_real = Path(os.path.realpath(str(p_lex.parent.parent.parent)))
        ver_dir = ckpt_real / ".vtq_versions" / p_lex.parent.name
        p = ver_dir / p_lex.name
        if not p.is_file():
            raise FileNotFoundError(f"Checkpoint shard not found: {raw_p}")
        return p, ver_dir, True

    # Case 4: `p` is a checkpoint root directory or alias directory (including `.`, renamed dir, or alias symlink to `.vtq_versions/<ver>`)
    if raw_p.exists() and raw_p.is_dir():
        p = Path(os.path.realpath(str(raw_p)))
        if p.parent.name == ".vtq_versions":
            if _is_reparse_or_symlink(p) or _is_reparse_or_symlink(p.parent) or _is_reparse_or_symlink(p.parent.parent):
                raise FileNotFoundError(f"Invalid version directory container: {p}")
            vinfo = _resolve_version_dir_manifest(p)
            if vinfo is None:
                raise FileNotFoundError(f"Versioned VTQ checkpoint not found: {raw_p}")
            mf, _, ver_dir = vinfo
            target = _validated_first_core_shard(mf, ver_dir)
            return target, ver_dir, _is_pinned_version_input(raw_p)
        if _is_reparse_or_symlink(raw_p):
            raise FileNotFoundError(f"Checkpoint directory must not be a symlink or junction: {raw_p}")
        info = _read_checkpoint_manifest_info(p, allow_renamed_dir=True)
        if info is None:
            raise FileNotFoundError(f"No valid VTQ checkpoint manifest found in directory: {raw_p}")
        mf, _, ver_dir = info
        target = _validated_first_core_shard(mf, ver_dir)
        managed = ver_dir if ver_dir != p else None
        return target, managed, False

    # Case 5: `p` is a manifest-declared or version-aliased shard/link path (e.g. `<out_dir>/<shard>` or `<alias_to_ver>/<shard>`)
    parent_real = Path(os.path.realpath(str(p_lex.parent))) if p_lex.parent.exists() else p_lex.parent
    p = parent_real / p_lex.name
    if parent_real.parent.name == ".vtq_versions":
        if (
            _is_reparse_or_symlink(parent_real)
            or _is_reparse_or_symlink(parent_real.parent)
            or _is_reparse_or_symlink(parent_real.parent.parent)
        ):
            raise FileNotFoundError(f"Invalid version directory container: {parent_real}")
        if not p.is_file():
            raise FileNotFoundError(f"Checkpoint shard not found: {raw_p}")
        return p, parent_real, _is_pinned_version_input(raw_p)

    info_parent = (
        None
        if _is_reparse_or_symlink(parent_real)
        else _read_checkpoint_manifest_info(parent_real, allow_renamed_dir=True)
    )
    if info_parent is not None:
        mf_p, _, ver_dir = info_parent
        model_p = str(mf_p["model"])
        declared_names = _manifest_declared_logical_names(mf_p, model_p)
        if p.name in declared_names:
            cand = ver_dir / p.name
            if cand.exists() or cand.is_symlink():
                managed = ver_dir if ver_dir != parent_real else None
                return cand, managed, False
        if ver_dir != parent_real:
            legacy_ret = _collect_legacy_retained_flat_files(parent_real, model_p)
            if _is_owned_first_shard_filename(p.name, model_p):
                target = _validated_first_core_shard(mf_p, ver_dir)
                return target, ver_dir, False
            if p.name in legacy_ret:
                raise FileNotFoundError(
                    f"Legacy checkpoint file {raw_p} is retired in active version {ver_dir.name}"
                )

    managed_sym = _resolve_managed_file_symlink(p)
    if managed_sym is not None:
        return managed_sym[0], managed_sym[1], False
    if p.is_file():
        return p, None, False
    raise FileNotFoundError(f"Checkpoint path not found: {raw_p}")


def _resolve_serving_entrypoint(path_or_dir: str | Path) -> tuple[Path, Path | None, bool]:
    """Resolve a checkpoint directory, manifest, or any shard/alias path to the validated first core shard entrypoint."""
    entry, ver_dir, was_pinned = _resolve_serving_target(path_or_dir)
    if ver_dir is not None:
        vinfo = _resolve_version_dir_manifest(ver_dir)
        if vinfo is None:
            raise FileNotFoundError(f"Versioned VTQ checkpoint manifest not found: {ver_dir}")
        mf_v, _, ver_dir_v = vinfo
        declared_v = _manifest_declared_logical_names(mf_v, str(mf_v["model"]))
        if entry.name not in declared_v:
            raise FileNotFoundError(f"Unrecognized serving target inside version directory: {path_or_dir}")
        return _validated_first_core_shard(mf_v, ver_dir_v), ver_dir_v, was_pinned

    if entry.parent.is_dir() and not _is_reparse_or_symlink(entry.parent):
        flat_info = _read_checkpoint_manifest_info(entry.parent, allow_renamed_dir=True)
        if flat_info is not None and flat_info[2] == entry.parent:
            mf_flat = flat_info[0]
            if entry.name in _manifest_declared_logical_names(mf_flat, str(mf_flat["model"])):
                return _validated_first_core_shard(mf_flat, entry.parent), None, was_pinned

    m_split = SPLIT_RE.match(entry.name)
    if m_split is not None and int(m_split.group(2)) > 1:
        total_s = int(m_split.group(3))
        cand_s1 = entry.parent / f"{m_split.group(1)}-00001-of-{total_s:05d}.gguf"
        if not cand_s1.is_file():
            raise FileNotFoundError(
                f"First split GGUF shard not found for serving target {path_or_dir}: expected {cand_s1}"
            )
        return cand_s1, None, was_pinned

    return entry, None, was_pinned


def resolve_serving_path(path_or_dir: str | Path) -> Path:
    """Resolve a VTQ checkpoint directory, manifest, or logical shard path to its immutable version-unique shard-1 path."""
    entry, _, _ = _resolve_serving_entrypoint(path_or_dir)
    return entry


def _release_serving_lease_fd(fd: int | None) -> None:
    if fd is None:
        return
    try:
        if os.name != "nt":
            fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        pass
    try:
        os.close(fd)
    except OSError:
        pass


def _open_or_init_reader_lease_fd(ver_dir: Path) -> int:
    """Open `ver_dir / '.reader.lock'` and acquire shared reader lease (never returning unlocked on managed versions)."""
    lease_path = ver_dir / ".reader.lock"
    if _is_reparse_or_symlink(lease_path):
        raise PermissionError(f"Refusing to follow symlinked or reparse-point .reader.lock: {lease_path}")
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    fd: int | None = None
    try:
        if os.name == "nt":
            try:
                fd = os.open(str(lease_path), os.O_RDONLY)
            except FileNotFoundError:
                if not ver_dir.is_dir() or _is_reparse_or_symlink(ver_dir):
                    raise
                fd = os.open(str(lease_path), os.O_CREAT | os.O_RDONLY, 0o644)
        else:
            try:
                fd = os.open(str(lease_path), os.O_RDONLY | nofollow)
            except FileNotFoundError:
                if not ver_dir.is_dir() or _is_reparse_or_symlink(ver_dir):
                    raise
                fd = os.open(str(lease_path), os.O_CREAT | os.O_RDONLY | nofollow, 0o644)
            fcntl.flock(fd, fcntl.LOCK_SH)
        return fd
    except BaseException:
        _release_serving_lease_fd(fd)
        raise


def _acquire_serving_lease_fd(path_or_dir: str | Path) -> tuple[Path, int | None]:
    """Resolve `path_or_dir` and return `(pinned_entry_shard, open_lease_fd_or_None)`."""
    pinned_input = _is_pinned_version_input(path_or_dir)
    for attempt in range(3):
        fd: int | None = None
        was_pinned = pinned_input
        try:
            entry, ver_dir, was_pinned = _resolve_serving_entrypoint(path_or_dir)
            if ver_dir is None:
                return entry, None
            fd = _open_or_init_reader_lease_fd(ver_dir)
            if not entry.is_file():
                raise FileNotFoundError(str(entry))
            return entry, fd
        except FileNotFoundError:
            _release_serving_lease_fd(fd)
            if not was_pinned and attempt < 2:
                continue
            raise
        except BaseException:
            _release_serving_lease_fd(fd)
            raise
    raise FileNotFoundError(f"Unable to pin active checkpoint version for: {path_or_dir}")


@contextlib.contextmanager
def hold_serving_version(path_or_dir: str | Path):
    """Hold a shared read-only reader lease on a checkpoint version until all shards of that version are opened."""
    ver_ready_entry, fd = _acquire_serving_lease_fd(path_or_dir)
    try:
        yield ver_ready_entry
    finally:
        _release_serving_lease_fd(fd)


@contextlib.contextmanager
def _hold_version_dir_lease_if_any(ver_dir: Path | None):
    """Acquire a shared `.reader.lock` lease directly on a resolved `.vtq_versions/<ver_id>` directory."""
    if ver_dir is None or ver_dir.parent.name != ".vtq_versions":
        yield
        return
    if _is_reparse_or_symlink(ver_dir) or _is_reparse_or_symlink(ver_dir.parent):
        raise FileNotFoundError(f"Invalid version directory container: {ver_dir}")
    fd = _open_or_init_reader_lease_fd(ver_dir)
    try:
        yield
    finally:
        _release_serving_lease_fd(fd)


def run_with_serving_version(
    path_or_dir: str | Path,
    cmd_template: list[str],
    *,
    replace_process: bool | None = None,
) -> int:
    """Execute `cmd_template` while holding a shared `.reader.lock` lease on the resolved checkpoint version.

    On POSIX, `replace_process` defaults to `True` (`os.execvpe` with an inherited `LOCK_SH` file descriptor) so the
    serving engine owns the wrapper PID directly and releases `.reader.lock` automatically when the engine exits.
    """
    if not cmd_template or not cmd_template[0]:
        raise ValueError("--exec-serving requires a command after '--', e.g. --exec-serving <dir> -- ./vx serve {}")
    pinned_entry, fd = _acquire_serving_lease_fd(path_or_dir)
    entry_s = str(pinned_entry)
    cmd = [arg.replace("{}", entry_s) for arg in cmd_template]
    env = dict(os.environ)
    env["VTQ_SERVING_PATH"] = entry_s
    do_exec = (os.name != "nt") if replace_process is None else (replace_process and os.name != "nt")
    if do_exec:
        try:
            if fd is not None:
                os.set_inheritable(fd, True)
                env["VTQ_SERVING_LOCK_FD"] = str(fd)
            sys.stdout.flush()
            sys.stderr.flush()
            os.execvpe(cmd[0], cmd, env)
        except BaseException:
            _release_serving_lease_fd(fd)
            raise
    try:
        run_kwargs: dict[str, object] = {"env": env}
        if os.name != "nt" and fd is not None:
            os.set_inheritable(fd, True)
            env["VTQ_SERVING_LOCK_FD"] = str(fd)
            run_kwargs["pass_fds"] = (fd,)
        proc = subprocess.run(cmd, **run_kwargs)
        return int(proc.returncode)
    finally:
        _release_serving_lease_fd(fd)


def _resolve_single_input_path(raw_path: str) -> Path:
    entry, _, _ = _resolve_serving_target(Path(raw_path))
    return entry


def _pin_source_version_args(
    src_args: list[str],
    lease_stack: contextlib.ExitStack | None = None,
) -> tuple[list[str], Path | None, bool]:
    """Pin `--src` paths to one canonical physical snapshot, locking the version directory once before resolving sibling args."""
    if not src_args:
        return src_args, None, False
    p0_raw = Path(src_args[0])
    if len(src_args) == 1:
        entry0, ver0, was_pinned0 = _resolve_serving_target(p0_raw)
        if ver0 is not None and lease_stack is not None:
            lease_stack.enter_context(_hold_version_dir_lease_if_any(ver0))
            if not entry0.is_file():
                raise FileNotFoundError(str(entry0))
        return [str(entry0)], ver0, was_pinned0

    ps0_raw = Path(src_args[0])
    if ps0_raw.exists() and ps0_raw.is_dir():
        raise FileNotFoundError(f"Source GGUF shard not found (got directory in multi-shard --src): {src_args[0]}")
    if Path(os.path.abspath(str(ps0_raw))).name.endswith(".manifest.json"):
        raise ValueError(f"Manifest path cannot be combined with multiple --src shards: {src_args[0]}")

    entry0, pinned_dir, was_pinned0 = _resolve_serving_target(ps0_raw)
    ckpt_root_real: Path | None = None
    declared_in_pinned: set[str] = set()
    if pinned_dir is not None:
        if lease_stack is not None:
            lease_stack.enter_context(_hold_version_dir_lease_if_any(pinned_dir))
            if not entry0.is_file():
                raise FileNotFoundError(str(entry0))
        ckpt_root_real = pinned_dir.parent.parent
        vinfo0 = _resolve_version_dir_manifest(pinned_dir)
        if vinfo0 is not None:
            declared_in_pinned = _manifest_declared_logical_names(vinfo0[0], str(vinfo0[0]["model"]))

    pinned_args: list[str] = [str(entry0)]
    for s in src_args[1:]:
        ps_raw = Path(s)
        if ps_raw.exists() and ps_raw.is_dir():
            raise FileNotFoundError(f"Source GGUF shard not found (got directory in multi-shard --src): {s}")
        ps_lex = Path(os.path.abspath(str(ps_raw)))
        if ps_lex.name.endswith(".manifest.json"):
            raise ValueError(f"Manifest path cannot be combined with multiple --src shards: {s}")
        parent_real_s = Path(os.path.realpath(str(ps_lex.parent))) if ps_lex.parent.exists() else ps_lex.parent

        if pinned_dir is not None and parent_real_s == pinned_dir:
            cand_s = pinned_dir / ps_lex.name
            if not (cand_s.is_file() or cand_s.is_symlink()):
                raise FileNotFoundError(f"Checkpoint shard not found in pinned version {pinned_dir.name}: {s}")
            pinned_args.append(str(cand_s))
            continue

        if pinned_dir is not None and ckpt_root_real is not None and parent_real_s == ckpt_root_real:
            # Resolve sibling logical shard directly inside the ALREADY-PINNED `pinned_dir` without re-reading root manifest!
            if declared_in_pinned and ps_lex.name in declared_in_pinned:
                cand_s = pinned_dir / ps_lex.name
                if not (cand_s.is_file() or cand_s.is_symlink()):
                    raise FileNotFoundError(f"Checkpoint shard not found in pinned version {pinned_dir.name}: {s}")
                pinned_args.append(str(cand_s))
                continue
            standalone_s = parent_real_s / ps_lex.name
            if standalone_s.is_file():
                pinned_args.append(str(standalone_s))
                continue
            raise FileNotFoundError(f"Source GGUF shard not found in pinned version {pinned_dir.name}: {s}")

        entry_i, ver_i, _ = _resolve_serving_target(ps_raw)
        if ver_i is not None and pinned_dir is not None and ver_i != pinned_dir:
            raise ValueError(f"Mixed source version directories in --src: {pinned_dir} vs {ver_i}")
        if ver_i is not None and pinned_dir is None:
            pinned_dir = ver_i
            if lease_stack is not None:
                lease_stack.enter_context(_hold_version_dir_lease_if_any(pinned_dir))
                if not entry_i.is_file():
                    raise FileNotFoundError(str(entry_i))
            ckpt_root_real = pinned_dir.parent.parent
            vinfo_i = _resolve_version_dir_manifest(pinned_dir)
            if vinfo_i is not None:
                declared_in_pinned = _manifest_declared_logical_names(vinfo_i[0], str(vinfo_i[0]["model"]))
        pinned_args.append(str(entry_i))
    return pinned_args, pinned_dir, was_pinned0


def _current_version_dir_for_source(src_arg0: str) -> Path | None:
    try:
        _, ver_dir, _ = _resolve_serving_target(src_arg0)
        return ver_dir
    except FileNotFoundError:
        return None


def _validate_shard_vtq_version(
    *,
    idx: int,
    sh_path: str | Path,
    s_kvs: list[tuple[str, int, object]],
    sh0_has_ver: bool,
    seen_vtq_ver: tuple[int, object] | None,
    managed_ver_id: str | None,
    is_final_ple_slot: bool,
    is_external_ple_slot: bool,
    is_user_supplied_ple: bool,
    is_merged_unsplit: bool,
) -> tuple[int, object] | None:
    """Enforce uniform `vtq.version` policy across split shards: either all full-header core shards carry the same
    `vtq.version` (allowing headerless `llama-gguf-split` continuation shards with zero model KVs), or none do."""
    if is_user_supplied_ple or is_merged_unsplit:
        return seen_vtq_ver
    skv_typed = {k: (vt, v) for (k, vt, v) in s_kvs}
    if "vtq.version" in skv_typed:
        cur_ver = skv_typed["vtq.version"]
        if idx > 0 and not sh0_has_ver:
            raise ValueError(
                f"Mismatched vtq.version across split GGUF shards: shard 0 lacks vtq.version while {sh_path} declares {cur_ver!r}"
            )
        if seen_vtq_ver is None:
            seen_vtq_ver = cur_ver
        elif cur_ver != seen_vtq_ver or type(cur_ver[1]) is not type(seen_vtq_ver[1]):
            raise ValueError(
                f"Mismatched vtq.version across split GGUF shards: {cur_ver!r} != {seen_vtq_ver!r}"
            )
        if managed_ver_id is not None and (cur_ver != (8, managed_ver_id) or type(cur_ver[1]) is not str):
            raise ValueError(
                f"Managed checkpoint shard {sh_path} vtq.version {cur_ver!r} "
                f"does not match manifest version_id {managed_ver_id!r}"
            )
        return seen_vtq_ver

    if managed_ver_id is not None and not is_final_ple_slot:
        raise ValueError(
            f"Managed checkpoint shard {sh_path} vtq.version None does not match manifest version_id {managed_ver_id!r}"
        )
    if idx > 0 and sh0_has_ver and not is_external_ple_slot:
        has_model_kvs = any(not ck.startswith("split.") and ck != "general.alignment" for ck, _, _ in s_kvs)
        if has_model_kvs:
            raise ValueError(
                f"Mismatched vtq.version across split GGUF shards: shard 0 declares {seen_vtq_ver!r} "
                f"while {sh_path} lacks vtq.version"
            )
    return seen_vtq_ver


def _open_and_validate_source_shards_once(
    src_args: list[str],
    ple_open: _OpenShard | None = None,
) -> list[_OpenShard]:
    """Open, order, and validate source shards from a consistent version snapshot without TOCTOU gaps."""
    if not src_args:
        raise ValueError("No --src GGUF files provided")

    opened_list: list[_OpenShard] = []
    used_ple_fallback = False
    auto_missing_final_cand: Path | None = None

    try:
        if len(src_args) == 1:
            p = Path(src_args[0])
            if not p.is_file():
                raise FileNotFoundError(f"Source GGUF file not found: {p}")
            m = SPLIT_RE.match(p.name)
            if m:
                prefix, idx1, total = m.group(1), int(m.group(2)), int(m.group(3))
                if total <= 0:
                    raise ValueError(f"Invalid split shard count in filename: {p.name}")
                if idx1 != 1:
                    raise ValueError(
                        f"Incomplete split GGUF: expected first shard (*-00001-of-{total:05d}.gguf) "
                        f"or all {total} shards, got {p.name}"
                    )
                for idx in range(1, total + 1):
                    cand = p.parent / f"{prefix}-{idx:05d}-of-{total:05d}.gguf"
                    if cand.is_file():
                        opened_list.append(_OpenShard(str(cand)))
                    elif idx == total and total > 1 and ple_open is not None:
                        auto_missing_final_cand = cand
                    else:
                        raise FileNotFoundError(f"Missing split GGUF shard: {cand}")
            else:
                opened_list.append(_OpenShard(str(p)))
        else:
            seen_resolved: set[Path] = set()
            for s in src_args:
                ps = Path(s)
                if not ps.is_file():
                    raise FileNotFoundError(f"Source GGUF shard not found: {s}")
                rp = ps.resolve()
                if rp in seen_resolved:
                    raise ValueError(f"Duplicate source GGUF shard specified: {s}")
                seen_resolved.add(rp)
                opened_list.append(_OpenShard(s))

        if len(opened_list) > 1:
            all_named = all(SPLIT_RE.match(Path(sh.path).name) is not None for sh in opened_list)

            def sort_key(item_idx: tuple[int, _OpenShard]) -> tuple[int, int, int]:
                orig_idx, sh = item_idx
                _, kvs, _, _, _ = sh.parsed
                m = SPLIT_RE.match(Path(sh.path).name)
                if all_named and m is not None:
                    return (0, int(m.group(2)) - 1, orig_idx)
                for k, _, v in kvs:
                    if k == "split.no" and isinstance(v, int):
                        return (1, int(v), orig_idx)
                if m is not None:
                    return (2, int(m.group(2)) - 1, orig_idx)
                return (3, orig_idx, orig_idx)

            opened_list = [sh for _, sh in sorted(enumerate(opened_list), key=sort_key)]

        sh0 = opened_list[0]
        _, kvs0, _, _, _ = sh0.parsed
        kv0 = {k: v for (k, _, v) in kvs0}
        kv0_typed = {k: (vt, v) for (k, vt, v) in kvs0}
        m0 = SPLIT_RE.match(Path(sh0.path).name)
        managed_ver_id: str | None = None
        try:
            sh0_parent = Path(os.path.abspath(str(sh0.path))).parent
            if sh0_parent.parent.name == ".vtq_versions":
                vinfo0 = _resolve_version_dir_manifest(sh0_parent)
                if vinfo0 is not None and isinstance(vinfo0[0].get("version_id"), str) and vinfo0[0]["version_id"]:
                    managed_ver_id = str(vinfo0[0]["version_id"])
            else:
                cinfo0 = _read_checkpoint_manifest_info(sh0_parent, allow_renamed_dir=True)
                if (
                    cinfo0 is not None
                    and cinfo0[2] == sh0_parent
                    and isinstance(cinfo0[0].get("version_id"), str)
                    and cinfo0[0]["version_id"]
                ):
                    managed_ver_id = str(cinfo0[0]["version_id"])
        except OSError:
            managed_ver_id = None
        sh0_has_vtq_ver = ("vtq.version" in kv0_typed)
        seen_vtq_ver: tuple[int, object] | None = kv0_typed.get("vtq.version")

        if "general.architecture" not in kv0:
            raise ValueError(f"First shard ({sh0.path}) is missing required GGUF 'general.architecture' metadata")

        split0_no = kv0.get("split.no")
        if split0_no is not None and int(split0_no) != 0:
            raise ValueError(f"Incomplete split GGUF: first shard {sh0.path} has split.no={split0_no} (expected 0)")
        if m0 is not None and int(m0.group(2)) != 1:
            raise ValueError(f"Incomplete split GGUF: first shard {Path(sh0.path).name} is not shard 00001")

        raw_kv_cnt = int(kv0["split.count"]) if "split.count" in kv0 else None
        fn_cnt = int(m0.group(3)) if m0 is not None else None
        is_merged_unsplit = (len(opened_list) == 1 and auto_missing_final_cand is None and m0 is None and raw_kv_cnt == 0)
        kv_cnt = 1 if is_merged_unsplit else raw_kv_cnt

        if kv_cnt is not None and kv_cnt <= 0:
            raise ValueError(f"Invalid split.count={raw_kv_cnt} on {sh0.path}")
        if kv_cnt is not None and fn_cnt is not None and kv_cnt != fn_cnt:
            raise ValueError(f"Conflicting split.count ({kv_cnt}) vs filename ({fn_cnt}) on {sh0.path}")
        expected_shards = kv_cnt if kv_cnt is not None else (fn_cnt if fn_cnt is not None else 1)

        if ple_open is not None and expected_shards > 1 and len(opened_list) == expected_shards - 1:
            missing_cand_name = (
                auto_missing_final_cand.name
                if auto_missing_final_cand is not None
                else (f"{m0.group(1)}-{expected_shards:05d}-of-{expected_shards:05d}.gguf" if m0 is not None else "")
            )
            mf_final_kind = (
                _classify_final_shard_in_manifest(Path(sh0.path), missing_cand_name, expected_shards)
                if missing_cand_name
                else "none"
            )
            mf_confirmed_missing_ple = False
            if mf_final_kind == "ple":
                ple_kvs_cand = ple_open.parsed[1]
                ple_ts_cand = ple_open.parsed[2]
                core_names = {t["name"] for sh in opened_list for t in sh.parsed[2]}
                core_roles = {_canonical_tensor_role(n) for n in core_names}
                tcnt_ok = (
                    len(core_names) + 1 == int(kv0["split.tensors.count"])
                    if "split.tensors.count" in kv0
                    else True
                )
                if (
                    len(ple_ts_cand) == 1
                    and _canonical_tensor_role(ple_ts_cand[0]["name"]) == "per_layer_token_embd"
                    and "per_layer_token_embd" not in core_roles
                    and tcnt_ok
                ):
                    try:
                        core_kvs_cand = [kv for sh in opened_list for kv in sh.parsed[1]]
                        core_tensors_cand = [t for sh in opened_list for t in sh.parsed[2]]
                        _validate_ple_dimensions(
                            ple_ts_cand[0],
                            ple_kvs_cand,
                            [],
                            core_kvs_cand or kvs0,
                            src_tensors=core_tensors_cand,
                        )
                        mf_confirmed_missing_ple = True
                    except ValueError:
                        mf_confirmed_missing_ple = False

            if mf_confirmed_missing_ple:
                used_ple_fallback = True
                validate_seq = opened_list + [ple_open]
            elif auto_missing_final_cand is not None:
                raise FileNotFoundError(
                    f"Missing split GGUF shard: {auto_missing_final_cand} "
                    "(cannot prove missing shard was PLE-only without checkpoint manifest)"
                )
            else:
                validate_seq = opened_list
        else:
            validate_seq = opened_list

        if len(validate_seq) != expected_shards:
            raise ValueError(
                f"Incomplete split GGUF set: expected {expected_shards} shard(s), received {len(validate_seq)}"
            )

        prefix0 = m0.group(1) if m0 is not None else None
        global_names: set[str] = set()
        global_ple_roles: set[str] = set()
        total_loaded_tensors = 0
        core_kvs_for_ple: list[tuple[str, int, object]] = []
        if expected_shards > 1:
            seen_core_kv: set[str] = set()
            for c_sh in validate_seq[:-1]:
                for ck, cvt, cv in c_sh.parsed[1]:
                    if ck not in seen_core_kv:
                        seen_core_kv.add(ck)
                        core_kvs_for_ple.append((ck, cvt, cv))

        seen_core_model_kvs: dict[str, tuple[int, object]] = {}
        for ck, cvt, cv in kvs0:
            if not ck.startswith("split.") and ck not in PER_SHARD_ALLOWED_DIFF_KVS:
                seen_core_model_kvs[ck] = (cvt, cv)
        seen_split_tensors_cnt: tuple[int, str] | None = None

        for idx, sh in enumerate(validate_seq):
            _, s_kvs, s_ts, _, _ = sh.parsed
            skv = {k: v for (k, _, v) in s_kvs}
            ms = SPLIT_RE.match(Path(sh.path).name)
            is_final_ple_slot = (
                expected_shards > 1
                and idx == expected_shards - 1
                and len(s_ts) == 1
                and _is_ple_token_embd_name(s_ts[0]["name"])
            )
            mf_confirmed_ple = False
            if (
                is_final_ple_slot
                and s_ts[0]["name"] not in global_names
                and _canonical_tensor_role(s_ts[0]["name"]) not in global_ple_roles
                and bool(s_ts[0]["dims"])
                and all(int(d) > 0 for d in s_ts[0]["dims"])
                and not (used_ple_fallback and sh is ple_open)
                and not Path(sh.path).is_symlink()
                and not _same_open_file(sh, ple_open)
                and _manifest_confirms_final_ple_shard(Path(sh0.path), Path(sh.path).name, expected_shards)
            ):
                try:
                    core_tensors_prev = [t for c_sh in validate_seq[:-1] for t in c_sh.parsed[2]]
                    _validate_ple_dimensions(
                        s_ts[0],
                        s_kvs,
                        [],
                        core_kvs_for_ple or kvs0,
                        src_tensors=core_tensors_prev,
                    )
                    mf_confirmed_ple = True
                except ValueError:
                    mf_confirmed_ple = False

            is_external_ple_slot = is_final_ple_slot and (
                (used_ple_fallback and sh is ple_open)
                or Path(sh.path).is_symlink()
                or _same_open_file(sh, ple_open)
                or mf_confirmed_ple
            )
            sh.is_external_ple_slot = bool(is_external_ple_slot)

            if ms is not None and not (used_ple_fallback and sh is ple_open):
                if int(ms.group(2)) - 1 != idx or int(ms.group(3)) != expected_shards:
                    raise ValueError(
                        f"Split shard order/count mismatch on {Path(sh.path).name} at index {idx} "
                        f"(expected {expected_shards} shards)"
                    )
                if prefix0 is not None and ms.group(1) != prefix0:
                    raise ValueError(f"Mismatched split shard prefix: {ms.group(1)!r} vs {prefix0!r}")

            is_user_supplied_ple = bool(
                is_final_ple_slot
                and ple_open is not None
                and ((used_ple_fallback and sh is ple_open) or _same_open_file(sh, ple_open))
            )
            seen_vtq_ver = _validate_shard_vtq_version(
                idx=idx,
                sh_path=sh.path,
                s_kvs=s_kvs,
                sh0_has_ver=sh0_has_vtq_ver,
                seen_vtq_ver=seen_vtq_ver,
                managed_ver_id=managed_ver_id,
                is_final_ple_slot=is_final_ple_slot,
                is_external_ple_slot=is_external_ple_slot,
                is_user_supplied_ple=is_user_supplied_ple,
                is_merged_unsplit=is_merged_unsplit,
            )

            if not is_external_ple_slot and "split.tensors.count" in skv:
                sh_tcnt = int(skv["split.tensors.count"])
                if not (is_merged_unsplit and sh_tcnt == 0):
                    if sh_tcnt <= 0:
                        raise ValueError(f"Invalid split.tensors.count={sh_tcnt} on {sh.path}")
                    if seen_split_tensors_cnt is None:
                        seen_split_tensors_cnt = (sh_tcnt, str(sh.path))
                    elif sh_tcnt != seen_split_tensors_cnt[0]:
                        raise ValueError(
                            f"Conflicting split.tensors.count across split GGUF shards: "
                            f"{sh_tcnt} on {sh.path} != {seen_split_tensors_cnt[0]} on {seen_split_tensors_cnt[1]}"
                        )

            if not is_external_ple_slot and not is_merged_unsplit:
                if idx > 0 and "general.architecture" in skv and skv["general.architecture"] != kv0["general.architecture"]:
                    raise ValueError(
                        f"Mismatched general.architecture across split GGUF shards: "
                        f"{skv['general.architecture']!r} != {kv0['general.architecture']!r}"
                    )
                if "split.no" in skv and int(skv["split.no"]) != idx:
                    raise ValueError(f"Shard {sh.path} declares split.no={skv['split.no']}, expected {idx}")
                if "split.count" in skv and int(skv["split.count"]) != expected_shards:
                    raise ValueError(f"Shard {sh.path} declares split.count={skv['split.count']}, expected {expected_shards}")
                if expected_shards > 1 and ms is None and "split.no" not in skv:
                    raise ValueError(f"Multi-shard input {sh.path} lacks both split.no metadata and split filename")
                if idx > 0 and not is_final_ple_slot:
                    for ck, cvt, cv in s_kvs:
                        if ck.startswith("split.") or ck in PER_SHARD_ALLOWED_DIFF_KVS:
                            continue
                        if ck in seen_core_model_kvs:
                            prev_vt, prev_v = seen_core_model_kvs[ck]
                            if (cvt, cv) != (prev_vt, prev_v) or type(cv) is not type(prev_v):
                                raise ValueError(
                                    f"Conflicting model metadata key {ck!r} across split GGUF shards: "
                                    f"{(prev_vt, prev_v)!r} vs {(cvt, cv)!r}"
                                )
                        else:
                            seen_core_model_kvs[ck] = (cvt, cv)

            for t in s_ts:
                t_role = _canonical_tensor_role(t["name"])
                if t["name"] in global_names or (t_role == "per_layer_token_embd" and t_role in global_ple_roles):
                    raise ValueError(f"Duplicate tensor {t['name']!r} across source GGUF shards")
                global_names.add(t["name"])
                if t_role == "per_layer_token_embd":
                    global_ple_roles.add(t_role)
            total_loaded_tensors += len(s_ts)

        if seen_split_tensors_cnt is not None and total_loaded_tensors != seen_split_tensors_cnt[0]:
            raise ValueError(
                f"Split tensor count mismatch: shard {seen_split_tensors_cnt[1]} declares "
                f"split.tensors.count={seen_split_tensors_cnt[0]}, loaded {total_loaded_tensors}"
            )

        return opened_list
    except BaseException:
        for sh in opened_list:
            sh.close()
        raise


def _open_consistent_inputs(
    src_args: list[str],
    *,
    ple_gguf: str = "",
    preopened_ple: _OpenShard | None = None,
    opt_targets: tuple[str, ...] = (),
    lease_stack: contextlib.ExitStack | None = None,
    strict_ple: bool = True,
) -> tuple[list[_OpenShard], _OpenShard | None, Path | None, list[Path | None]]:
    """Pin `--src`, `--ple-gguf`, and auxiliary link inputs to a single coherent checkpoint version snapshot when they
    reference the same managed checkpoint root, retrying up to 3 times across concurrent version publishes."""
    if not src_args:
        raise ValueError("No --src GGUF files provided")
    was_explicit_src = _is_pinned_version_input(src_args[0])
    has_ple_arg = bool(ple_gguf.strip())
    was_explicit_ple = _is_pinned_version_input(ple_gguf) if has_ple_arg else False

    for attempt in range(3):
        local_stack = contextlib.ExitStack()
        ple_open_local: _OpenShard | None = None
        owns_ple_local = False
        was_pinned_any = was_explicit_src or was_explicit_ple
        dir_alias_cache: dict[str, Path] = {}

        def _cached_real_dir(dir_p: Path) -> Path:
            key = os.path.normcase(os.path.abspath(str(dir_p)))
            cached = dir_alias_cache.get(key)
            if cached is not None:
                return cached
            real_d = Path(os.path.realpath(str(dir_p))) if dir_p.exists() else dir_p
            dir_alias_cache[key] = real_d
            return real_d

        try:
            src0_p = Path(src_args[0])
            if src0_p.exists() and src0_p.is_dir():
                _cached_real_dir(src0_p)
            elif Path(os.path.abspath(str(src0_p))).parent.exists():
                _cached_real_dir(Path(os.path.abspath(str(src0_p))).parent)

            pinned_args, src_ver_dir, was_pinned_src = _pin_source_version_args(src_args, lease_stack=local_stack)
            was_pinned_any = was_pinned_any or was_pinned_src
            src_ckpt_root = src_ver_dir.parent.parent if src_ver_dir is not None else None
            if src0_p.exists() and src0_p.is_dir() and src_ver_dir is not None and _is_reparse_or_symlink(src0_p):
                dir_alias_cache[os.path.normcase(os.path.abspath(str(src0_p)))] = src_ver_dir
            src_declared: set[str] = set()
            if src_ver_dir is not None:
                vinfo_s = _resolve_version_dir_manifest(src_ver_dir)
                if vinfo_s is not None:
                    src_declared = _manifest_declared_logical_names(vinfo_s[0], str(vinfo_s[0]["model"]))

            ple_resolved_path: Path | None = None
            if has_ple_arg:
                raw_ple = Path(ple_gguf)
                if raw_ple.exists() and raw_ple.is_dir():
                    raise ValueError(f"--ple-gguf must be a GGUF file path, got directory: {ple_gguf}")
                ple_lex = Path(os.path.abspath(str(raw_ple)))
                if ple_lex.name.endswith(".manifest.json"):
                    raise ValueError(f"--ple-gguf must be a GGUF shard file, got manifest: {ple_gguf}")
                ple_parent_real = _cached_real_dir(ple_lex.parent)
                if (
                    src_ver_dir is not None
                    and src_ckpt_root is not None
                    and not was_explicit_ple
                    and ple_parent_real == src_ckpt_root
                    and ple_lex.name in src_declared
                ):
                    cand_ple = src_ver_dir / ple_lex.name
                    if not (cand_ple.is_file() or cand_ple.is_symlink()):
                        raise FileNotFoundError(
                            f"--ple-gguf shard {ple_lex.name!r} not found in pinned source version {src_ver_dir.name}"
                        )
                    ple_resolved_path = cand_ple
                else:
                    ple_lookup_arg = (ple_parent_real / ple_lex.name) if not was_explicit_ple else raw_ple
                    try:
                        ple_entry, ple_ver_dir, was_pinned_ple = _resolve_serving_target(ple_lookup_arg)
                    except FileNotFoundError:
                        if not strict_ple:
                            ple_entry, ple_ver_dir, was_pinned_ple = None, None, False  # type: ignore[assignment]
                        else:
                            raise
                    if ple_entry is not None:
                        if ple_ver_dir is not None:
                            if src_ver_dir is not None and ple_ver_dir.parent.parent == src_ckpt_root:
                                if ple_ver_dir != src_ver_dir:
                                    both_unpinned = not (was_explicit_src or was_pinned_src) and not (
                                        was_explicit_ple
                                    )
                                    if both_unpinned and attempt < 2:
                                        raise _TransientVersionSkewError(
                                            f"Concurrent publish skew between --src ({src_ver_dir.name}) "
                                            f"and --ple-gguf ({ple_ver_dir.name})"
                                        )
                                    raise ValueError(
                                        f"Conflicting checkpoint versions between --src ({src_ver_dir.name}) and "
                                        f"--ple-gguf ({ple_ver_dir.name}) under {src_ckpt_root}"
                                    )
                            else:
                                local_stack.enter_context(_hold_version_dir_lease_if_any(ple_ver_dir))
                        if not ple_entry.is_file():
                            if strict_ple:
                                raise FileNotFoundError(f"--ple-gguf file not found: {ple_gguf}")
                        else:
                            ple_resolved_path = ple_entry

                if ple_resolved_path is not None:
                    ple_open_local = _OpenShard(str(ple_resolved_path))
                    owns_ple_local = True
                    if strict_ple:
                        ple_ts = ple_open_local.parsed[2]
                        if len(ple_ts) != 1 or not _is_ple_token_embd_name(ple_ts[0]["name"]):
                            raise ValueError(
                                f"--ple-gguf must contain exactly 1 per-layer embedding tensor, "
                                f"got {[t['name'] for t in ple_ts]}"
                            )
            elif preopened_ple is not None:
                ple_open_local = preopened_ple

            resolved_opts: list[Path | None] = []
            for opt_s in opt_targets:
                if not opt_s:
                    resolved_opts.append(None)
                    continue
                opt_raw = Path(opt_s)
                opt_lex = Path(os.path.abspath(str(opt_raw)))
                opt_was_explicit = _is_pinned_version_input(opt_raw)
                opt_parent_real = _cached_real_dir(opt_lex.parent)

                cand_opt: Path
                opt_ver_dir: Path | None = None
                if opt_parent_real.parent.name == ".vtq_versions":
                    if (
                        _is_reparse_or_symlink(opt_parent_real)
                        or _is_reparse_or_symlink(opt_parent_real.parent)
                        or _is_reparse_or_symlink(opt_parent_real.parent.parent)
                    ):
                        raise FileNotFoundError(f"Invalid version directory container: {opt_parent_real}")
                    cand_opt = opt_parent_real / opt_lex.name
                    opt_ver_dir = opt_parent_real
                elif (
                    src_ver_dir is not None
                    and src_ckpt_root is not None
                    and not opt_was_explicit
                    and opt_parent_real == src_ckpt_root
                    and opt_lex.name in src_declared
                ):
                    cand_opt = src_ver_dir / opt_lex.name
                    opt_ver_dir = src_ver_dir
                else:
                    cand_in_parent = opt_parent_real / opt_lex.name
                    msym_opt = (
                        _resolve_managed_file_symlink(cand_in_parent, allow_dir=True)
                        if _is_reparse_or_symlink(cand_in_parent)
                        else None
                    )
                    if msym_opt is not None:
                        cand_opt, opt_ver_dir = msym_opt
                    else:
                        cand_opt = cand_in_parent

                def _enforce_opt_version_and_lease(vdir_cand: Path) -> None:
                    if src_ver_dir is not None and vdir_cand.parent.parent == src_ckpt_root and vdir_cand != src_ver_dir:
                        both_unpinned_opt = not (was_explicit_src or was_pinned_src) and not opt_was_explicit
                        if both_unpinned_opt and attempt < 2:
                            raise _TransientVersionSkewError(
                                f"Concurrent publish skew between --src ({src_ver_dir.name}) and {opt_raw} ({vdir_cand.name})"
                            )
                        raise ValueError(
                            f"Conflicting checkpoint versions between --src ({src_ver_dir.name}) "
                            f"and auxiliary target ({vdir_cand.name}) under {src_ckpt_root}"
                        )
                    if vdir_cand != src_ver_dir:
                        local_stack.enter_context(_hold_version_dir_lease_if_any(vdir_cand))

                if opt_ver_dir is not None:
                    _enforce_opt_version_and_lease(opt_ver_dir)

                if not (cand_opt.exists() or _is_reparse_or_symlink(cand_opt)):
                    raise FileNotFoundError(f"Optional link target not found: {opt_raw}")
                try:
                    pinned_opt = cand_opt.resolve(strict=True)
                except FileNotFoundError as fnf_exc:
                    raise FileNotFoundError(f"Optional link target not found: {opt_raw}") from fnf_exc

                if opt_ver_dir is None and ".vtq_versions" in pinned_opt.parts:
                    v_idx = pinned_opt.parts.index(".vtq_versions")
                    if v_idx >= 1 and v_idx + 1 < len(pinned_opt.parts):
                        inferred_vdir = Path(*pinned_opt.parts[: v_idx + 2])
                        if (
                            inferred_vdir.is_dir()
                            and not _is_reparse_or_symlink(inferred_vdir)
                            and not _is_reparse_or_symlink(inferred_vdir.parent)
                        ):
                            _enforce_opt_version_and_lease(inferred_vdir)
                            if not pinned_opt.exists():
                                raise FileNotFoundError(f"Optional link target not found: {opt_raw}")

                resolved_opts.append(pinned_opt)

            opened = _open_and_validate_source_shards_once(pinned_args, ple_open=ple_open_local)
            if lease_stack is not None:
                lease_stack.push(local_stack.pop_all())
            else:
                local_stack.close()
            return opened, (ple_open_local if owns_ple_local else None), ple_resolved_path, resolved_opts
        except _TransientVersionSkewError:
            if owns_ple_local and ple_open_local is not None:
                ple_open_local.close()
            local_stack.close()
            continue
        except FileNotFoundError:
            if owns_ple_local and ple_open_local is not None:
                ple_open_local.close()
            local_stack.close()
            if not was_pinned_any and attempt < 2 and _current_version_dir_for_source(src_args[0]) is not None:
                continue
            raise
        except BaseException:
            if owns_ple_local and ple_open_local is not None:
                ple_open_local.close()
            local_stack.close()
            raise
    raise AssertionError("unreachable")


class _TransientVersionSkewError(Exception):
    """Internal retry signal when two unpinned aliases to the same checkpoint observed a concurrent publish."""


def _open_and_validate_source_shards(
    src_args: list[str],
    ple_open: _OpenShard | None = None,
    lease_stack: contextlib.ExitStack | None = None,
) -> list[_OpenShard]:
    """Pin active version snapshot at load start and retry if a concurrent publish retired that snapshot mid-open."""
    opened, _, _, _ = _open_consistent_inputs(
        src_args,
        preopened_ple=ple_open,
        lease_stack=lease_stack,
    )
    return opened


def discover_source_shards(
    src_args: list[str], skip_ple_shard: bool = True, ple_gguf: str = ""
) -> list[str]:
    """Validate and order source shards, optionally omitting a trailing single-tensor PLE shard."""
    opened, ple_open, _, _ = _open_consistent_inputs(src_args, ple_gguf=ple_gguf, strict_ple=False)
    try:
        paths = [sh.path for sh in opened]
        if ple_open is not None and len(opened) >= 1 and not skip_ple_shard:
            m0 = SPLIT_RE.match(Path(opened[0].path).name)
            kv0_disc = {k: v for (k, _, v) in opened[0].parsed[1]}
            exp_disc = (
                int(kv0_disc["split.count"])
                if ("split.count" in kv0_disc and int(kv0_disc["split.count"]) > 0)
                else (int(m0.group(3)) if m0 is not None else 1)
            )
            if exp_disc > 1 and len(opened) == exp_disc - 1:
                paths.append(ple_open.path)
        if skip_ple_shard and len(opened) > 1:
            last_ts = opened[-1].parsed[2]
            if len(last_ts) == 1 and _is_ple_token_embd_name(last_ts[0]["name"]):
                paths = paths[:-1]
        return paths
    finally:
        for sh in opened:
            sh.close()
        if ple_open is not None:
            ple_open.close()


def detect_preserve_prefixes(kvs: list, tensors: list, user_prefixes: str) -> tuple[str, ...]:
    if user_prefixes.strip():
        return tuple(x.strip() for x in user_prefixes.split(",") if x.strip())

    kv_map = {k: v for (k, _, v) in kvs}
    arch = kv_map.get("general.architecture")
    block_count = None
    nextn_layers = None
    if isinstance(arch, str):
        bc = kv_map.get(f"{arch}.block_count")
        if isinstance(bc, int):
            block_count = bc
        nl = kv_map.get(f"{arch}.nextn_predict_layers")
        if isinstance(nl, int):
            nextn_layers = nl
    if block_count is None:
        for k, _, v in kvs:
            if k.endswith(".block_count") and isinstance(v, int):
                block_count = int(v)
                break
    if nextn_layers is None:
        for k, _, v in kvs:
            if k.endswith(".nextn_predict_layers") and isinstance(v, int):
                nextn_layers = int(v)
                break

    block_indices: set[int] = set()
    marker_mtp_blocks: set[int] = set()
    mtp_markers = (".eh_proj.", ".enorm.", ".hnorm.", ".mtp_", ".nextn_", ".shared_head_")

    for t in tensors:
        name = t["name"]
        m = re.match(r"^blk\.(\d+)\.", name)
        if not m:
            continue
        bidx = int(m.group(1))
        block_indices.add(bidx)
        if any(tok in name for tok in mtp_markers):
            marker_mtp_blocks.add(bidx)

    mtp_blocks: set[int] = set(marker_mtp_blocks)

    # 1. Explicit metadata range (`block_count` and `nextn_predict_layers`):
    #    - Any `bidx >= block_count` lies past the `0 .. block_count - 1` trunk (e.g. trunk `0..39`,
    #      `block_count=40`, `nextn_predict_layers=1`, MTP at `blk.40`).
    #    - Subtract `nextn_predict_layers` from `block_count` only when `block_count` itself includes the
    #      embedded MTP layers (no blocks `>= block_count` exist, and MTP marker tensors have not already
    #      identified all `nextn_predict_layers` MTP blocks).
    if block_count is not None:
        blocks_beyond_bc = {bidx for bidx in block_indices if bidx >= block_count}
        mtp_blocks.update(blocks_beyond_bc)
        if nextn_layers is not None and nextn_layers > 0 and not blocks_beyond_bc:
            if len(marker_mtp_blocks) < nextn_layers:
                rem = nextn_layers - len(marker_mtp_blocks)
                trunk_end = max(0, block_count - nextn_layers) if marker_mtp_blocks else max(0, block_count - rem)
                for bidx in block_indices:
                    if bidx >= trunk_end:
                        mtp_blocks.add(bidx)

    # 2. Fallback heuristic when `nextn_predict_layers` was not recorded: preserve terminal blk.40
    #    for Qwen4 40-layer trunk + blk.40 MTP (whether block_count is 40 or incremented to 41):
    if nextn_layers is None and 40 in block_indices and 41 not in block_indices:
        if block_count in (None, 40, 41):
            mtp_blocks.add(40)

    return tuple(f"blk.{b}." for b in sorted(mtp_blocks))


def pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def pack_val(vt: int, v) -> bytes:
    if vt == 0: return struct.pack("<B", int(v))
    if vt == 1: return struct.pack("<b", int(v))
    if vt == 2: return struct.pack("<H", int(v))
    if vt == 3: return struct.pack("<h", int(v))
    if vt == 4: return struct.pack("<I", int(v))
    if vt == 5: return struct.pack("<i", int(v))
    if vt == 6: return struct.pack("<f", float(v))
    if vt == 7: return struct.pack("<B", 1 if v else 0)
    if vt == 8: return pack_str(str(v))
    if vt == 9:
        et, items = v
        out = [struct.pack("<IQ", et, len(items))]
        for it in items:
            out.append(pack_val(et, it))
        return b"".join(out)
    if vt == 10: return struct.pack("<Q", int(v))
    if vt == 11: return struct.pack("<q", int(v))
    if vt == 12: return struct.pack("<d", float(v))
    raise ValueError(vt)


def write_gguf_shard(path: Path, kvs: list, tensors_meta: list, write_payload_fn, align: int = GGUF_ALIGN):
    hdr = [b"GGUF", struct.pack("<IQQ", 3, len(tensors_meta), len(kvs))]
    for k, vt, v in kvs:
        hdr.append(pack_str(k))
        hdr.append(struct.pack("<I", vt))
        hdr.append(pack_val(vt, v))

    cur_off = 0
    offs = []
    for t in tensors_meta:
        cur_off = align_up(cur_off, align)
        offs.append(cur_off)
        hdr.append(pack_str(t["name"]))
        hdr.append(struct.pack("<I", len(t["dims"])))
        hdr.append(struct.pack(f"<{len(t['dims'])}Q", *t["dims"]))
        hdr.append(struct.pack("<IQ", t["out_type"], cur_off))
        cur_off += t["out_nbytes"]

    hdr_bytes = b"".join(hdr)
    data_start = align_up(len(hdr_bytes), align) if tensors_meta else len(hdr_bytes)
    with open(path, "wb") as out:
        out.write(hdr_bytes)
        if data_start > len(hdr_bytes):
            out.write(b"\x00" * (data_start - len(hdr_bytes)))
        written = 0
        for idx, t in enumerate(tensors_meta):
            pad = offs[idx] - written
            if pad > 0:
                out.write(b"\x00" * pad)
                written += pad
            n_pay = write_payload_fn(out, t)
            assert n_pay == t["out_nbytes"], f"Size mismatch {t['name']}: {n_pay} != {t['out_nbytes']}"
            written += n_pay
        if tensors_meta:
            tail_pad = align_up(written, align) - written
            if tail_pad > 0:
                out.write(b"\x00" * tail_pad)
                written += tail_pad
        out.flush()
        os.fsync(out.fileno())


def _is_dense_gu_tensor(name: str) -> bool:
    role = _canonical_tensor_role(name)
    return role.startswith("blk.") and role.endswith(DENSE_GU_ROLE_SUFFIXES)


def _is_dense_dn_tensor(name: str) -> bool:
    role = _canonical_tensor_role(name)
    return role.startswith("blk.") and role.endswith(DENSE_DN_ROLE_SUFFIXES)


def classify_moe_tensor(
    name: str,
    src_type: int,
    dims: tuple[int, ...],
    tier_cfg: dict,
    preserve_prefixes: tuple[str, ...],
    *,
    include_dense: bool = False,
    allow_existing_vtq: bool = False,
) -> int:
    if _matches_preserve_prefix(name, preserve_prefixes):
        return src_type
    is_gu = _is_moe_gu_tensor(name)
    is_dn = _is_moe_dn_tensor(name)
    is_dense_cand = False
    if not (is_gu or is_dn) and include_dense and len(dims) == 2:
        if _is_dense_gu_tensor(name):
            is_gu = True
            is_dense_cand = True
        elif _is_dense_dn_tensor(name):
            is_dn = True
            is_dense_cand = True
    if is_gu or is_dn:
        target_vtq = tier_cfg["gu"] if is_gu else tier_cfg["dn"]
        if not dims or (dims[0] % 128 != 0):
            if not is_dense_cand and src_type in VTQ_INFO and (allow_existing_vtq or src_type != target_vtq):
                raise ValueError(
                    f"MoE tensor {name!r} has invalid VTQ shape {dims} for requested tier ({VTQ_INFO[target_vtq][0]})"
                )
            return src_type
        if src_type in ENCODABLE_SRC_TYPES:
            return target_vtq
        if src_type in VTQ_INFO:
            if allow_existing_vtq or src_type == target_vtq:
                return src_type
            raise ValueError(
                f"Unsupported re-quantization of tensor {name!r} from {VTQ_INFO[src_type][0]} to "
                f"{VTQ_INFO[target_vtq][0]}; provide an unquantized/Q8_0 source or matching --tier"
            )
        # Preserve non-VTQ pre-quantized GGML MoE tensors (e.g. mixed Q8_0 + IQ4_NL checkpoints) as passthrough:
        return src_type
    return src_type


def _validate_planned_moe_pairs(planned: list[dict]) -> None:
    """Verify that within every layer, paired `ffn_gate_exps` and `ffn_up_exps` tensors share identical output format and byte size."""
    layer_pairs: dict[str, dict[str, dict]] = {}
    for rec in planned:
        role = _canonical_tensor_role(str(rec["name"]))
        if role.endswith(".ffn_gate_exps"):
            layer_key = role[: -len(".ffn_gate_exps")]
            layer_pairs.setdefault(layer_key, {})["gate"] = rec
        elif role.endswith(".ffn_up_exps"):
            layer_key = role[: -len(".ffn_up_exps")]
            layer_pairs.setdefault(layer_key, {})["up"] = rec
    for layer_key, slots in layer_pairs.items():
        if "gate" in slots and "up" in slots:
            g_rec = slots["gate"]
            u_rec = slots["up"]
            if (
                g_rec["out_type"] != u_rec["out_type"]
                or g_rec["out_nbytes"] != u_rec["out_nbytes"]
                or tuple(g_rec["dims"]) != tuple(u_rec["dims"])
            ):
                g_tn = GGML_TYPE_NAMES.get(g_rec["out_type"], f"ggml_type={g_rec['out_type']}")
                u_tn = GGML_TYPE_NAMES.get(u_rec["out_type"], f"ggml_type={u_rec['out_type']}")
                raise ValueError(
                    f"Incompatible MoE gate/up expert format in {layer_key}: "
                    f"{g_rec['name']!r} -> {g_tn} ({g_rec['out_nbytes']} B, dims={g_rec['dims']}) vs "
                    f"{u_rec['name']!r} -> {u_tn} ({u_rec['out_nbytes']} B, dims={u_rec['dims']}); "
                    f"gate and up experts in the same layer must share identical format and size"
                )


def bind_encoder_lib(lib_path: str, required_src_types: set[int] | None = None):
    lib = ctypes.CDLL(lib_path)
    sig = [
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int64,
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_double),
    ]
    types_to_bind = set(ENCODER_SYMBOLS.keys()) if required_src_types is None else set(required_src_types)
    fns = {}
    for src_t in sorted(types_to_bind):
        sym = ENCODER_SYMBOLS[src_t]
        fn = getattr(lib, sym)
        fn.argtypes = sig
        fn.restype = ctypes.c_int
        fns[src_t] = fn
    return lib, fns


def bind_encoder_lib_v11(
    lib_path: str,
    required_src_types: set[int],
    *,
    need_imatrix_types: set[int] | None = None,
    need_eval_types: set[int] | None = None,
):
    lib, enc_fns = bind_encoder_lib(lib_path, required_src_types)
    imat_sig = [
        ctypes.c_int,                     # gpu_id
        ctypes.c_int,                     # type
        ctypes.c_void_p,                  # src_host
        ctypes.c_int64,                   # n_blocks
        ctypes.c_int,                     # k_cols
        ctypes.c_int64,                   # rows_per_group
        ctypes.c_int,                     # n_groups
        ctypes.POINTER(ctypes.c_float),   # imatrix_host
        ctypes.c_void_p,                  # out_host (nullable for distortion eval)
        ctypes.POINTER(ctypes.c_double),  # out_weighted_err
        ctypes.POINTER(ctypes.c_double),  # out_weighted_sig
    ]
    eval_sig = [
        ctypes.c_int,                     # gpu_id
        ctypes.c_int,                     # type
        ctypes.c_void_p,                  # src_host
        ctypes.c_int64,                   # n_blocks
        ctypes.POINTER(ctypes.c_double),  # out_err
        ctypes.POINTER(ctypes.c_double),  # out_sig
    ]
    imat_fns = {}
    for src_t in sorted(need_imatrix_types or ()):
        fn = getattr(lib, IMATRIX_ENCODER_SYMBOLS[src_t])
        fn.argtypes = imat_sig
        fn.restype = ctypes.c_int
        imat_fns[src_t] = fn
    eval_fns = {}
    for src_t in sorted(need_eval_types or ()):
        fn = getattr(lib, EVAL_SYMBOLS[src_t])
        fn.argtypes = eval_sig
        fn.restype = ctypes.c_int
        eval_fns[src_t] = fn
    return lib, enc_fns, imat_fns, eval_fns


def _run_gpu_worker_pool(
    worker_ids: list[int],
    target_fn,
    stop_event: threading.Event,
) -> None:
    """Run one worker thread per ID in `worker_ids` and guarantee every started thread exits before returning,
    even if `KeyboardInterrupt` or another `BaseException` interrupts the main thread (protecting open mmaps)."""
    started_workers: list[tuple[threading.Thread, threading.Event]] = []

    def make_worker_entry(wid: int, done_ev: threading.Event):
        def _entry():
            try:
                target_fn(wid)
            finally:
                done_ev.set()

        return _entry

    try:
        for wid in worker_ids:
            done_ev = threading.Event()
            th = threading.Thread(target=make_worker_entry(wid, done_ev))
            started_workers.append((th, done_ev))
            try:
                th.start()
            except RuntimeError:
                done_ev.set()
                raise
        for th, done_ev in started_workers:
            while not done_ev.is_set():
                done_ev.wait(0.05)
            th.join()
    finally:
        stop_event.set()
        deferred_exc: BaseException | None = None
        for th, done_ev in started_workers:
            while not done_ev.is_set():
                try:
                    done_ev.wait()
                except BaseException as wait_exc:
                    if deferred_exc is None:
                        deferred_exc = wait_exc
            try:
                th.join()
            except BaseException as join_exc:
                if deferred_exc is None:
                    deferred_exc = join_exc
        if deferred_exc is not None:
            raise deferred_exc


def _python_stream_encode_or_eval(
    vc_mod,
    sh_obj: _OpenShard,
    src_ref,
    is_mmap_off: bool,
    src_type: int,
    vtype: int,
    m_rows: int,
    k_cols: int,
    h_arr,
    *,
    encode_bytes: bool,
    stop_event: threading.Event | None = None,
    max_chunk_blocks: int = 2048,
) -> tuple[bytearray | None, float, float]:
    """Stream-unpack and encode/evaluate a tensor in bounded row chunks (`<= max_chunk_blocks`) so large
    MoE tensors never materialize multi-GiB float32 weight or candidate temporary arrays in Python."""
    nb_row = k_cols // 128
    row_src_bytes = ggml_nbytes((k_cols,), src_type)
    bb_out = VTQ_INFO[vtype][1]
    rows_step = max(1, max_chunk_blocks // max(1, nb_row))
    h_san = vc_mod._validate_imatrix_for_matrix(h_arr, m_rows, k_cols) if h_arr is not None else None
    out_ba = bytearray(m_rows * nb_row * bb_out) if encode_bytes else None
    total_err = 0.0
    total_sig = 0.0

    for r0 in range(0, m_rows, rows_step):
        if stop_event is not None and stop_event.is_set():
            return None, 0.0, 0.0
        r1 = min(m_rows, r0 + rows_step)
        cur_rows = r1 - r0
        b_off0 = r0 * row_src_bytes
        b_off1 = r1 * row_src_bytes
        if is_mmap_off:
            raw_sl = sh_obj.read_slice(int(src_ref) + b_off0, int(src_ref) + b_off1)
        else:
            raw_sl = memoryview(src_ref)[b_off0:b_off1]
        w_chunk = _unpack_ggml_raw_to_f32(raw_sl, src_type, cur_rows, k_cols)
        if h_san is not None:
            h_chunk = vc_mod._slice_imatrix_for_row_range(h_san, m_rows, k_cols, r0, r1)
            c_blob, _, c_err, c_sig = vc_mod.encode_canonical_vtq_imatrix_stats(
                w_chunk,
                vtype,
                h_chunk,
                top_m=vc_mod.DEFAULT_IMATRIX_TOP_M,
                bcd_sweeps=vc_mod.DEFAULT_IMATRIX_BCD_SWEEPS,
                damping=vc_mod.DEFAULT_IMATRIX_DAMPING,
                max_chunk_blocks=max_chunk_blocks,
                encode_bytes=encode_bytes,
                return_reconstructed=False,
            )
        else:
            c_blob, _, c_err, c_sig = vc_mod.encode_canonical_vtq_stats(
                w_chunk,
                vtype,
                max_chunk_blocks=max(max_chunk_blocks, 8192),
                encode_bytes=encode_bytes,
                return_reconstructed=False,
            )
        if out_ba is not None and c_blob is not None:
            dst_off = r0 * nb_row * bb_out
            out_ba[dst_off : dst_off + len(c_blob)] = c_blob
        total_err += c_err
        total_sig += c_sig

    return out_ba, total_err, total_sig


def _unpack_ggml_raw_to_f32(raw_bytes: bytes | memoryview, src_type: int, m_rows: int, k_cols: int):
    """Unpack contiguous raw `F32`, `F16`, `BF16`, or `Q8_0` tensor bytes into an `[m_rows, k_cols]` float32 array."""
    import numpy as np

    if src_type == 0:  # F32
        return np.frombuffer(raw_bytes, dtype="<f4").reshape(m_rows, k_cols).astype(np.float32, copy=True)
    if src_type == 1:  # F16
        return np.frombuffer(raw_bytes, dtype="<f2").reshape(m_rows, k_cols).astype(np.float32)
    if src_type == 30:  # BF16
        u16 = np.frombuffer(raw_bytes, dtype="<u2")
        return (u16.astype(np.uint32) << 16).view("<f4").reshape(m_rows, k_cols).copy()
    if src_type == 8:  # Q8_0 (34 B per 32 elements: [2B fp16 d][32B int8 qs])
        blks = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(-1, 34)
        d = blks[:, 0:2].copy().view("<f2").astype(np.float32)
        qs = blks[:, 2:34].view(np.int8).astype(np.float32)
        return (d * qs).reshape(m_rows, k_cols)
    raise ValueError(f"Unsupported source GGML type {src_type} for FP32 unpack")


def _sample_rows_for_knapsack_profile(
    sh_obj: _OpenShard,
    rec: dict,
    h_arr,
    max_sample_blocks: int,
):
    """Return `(src_ptr_or_bytes, is_direct_mmap, sampled_blocks, sampled_rows, sub_rows_per_grp, sub_n_grps, h_sub, scale_factor)`."""
    import numpy as np

    dims = rec["dims"]
    k_cols = int(dims[0])
    nb_row = k_cols // 128
    m_rows = int(math.prod(dims[1:])) if len(dims) > 1 else 1
    total_blocks = m_rows * nb_row
    row_src_bytes = ggml_nbytes((k_cols,), rec["type"])
    off0 = rec["data_offset"] + rec["off"]

    if h_arr is not None:
        h_c = np.ascontiguousarray(h_arr, dtype=np.float32)
        n_groups = 1 if h_c.ndim == 1 else int(h_c.shape[0])
    else:
        h_c = None
        n_groups = 1
    rows_per_group = m_rows // n_groups

    if max_sample_blocks <= 0 or total_blocks <= max_sample_blocks:
        return (
            off0,
            True,
            total_blocks,
            m_rows,
            rows_per_group,
            n_groups,
            h_c,
            1.0,
        )

    target_rows = max(1, max_sample_blocks // max(1, nb_row))
    if n_groups == 1:
        s_rows = min(m_rows, target_rows)
        row_indices = np.linspace(0, m_rows - 1, num=s_rows, dtype=np.int64)
        buf = bytearray(s_rows * row_src_bytes)
        for dst_i, r_idx in enumerate(row_indices):
            r_off = off0 + int(r_idx) * row_src_bytes
            buf[dst_i * row_src_bytes : (dst_i + 1) * row_src_bytes] = sh_obj.read_slice(r_off, r_off + row_src_bytes)
        return (
            buf,
            False,
            s_rows * nb_row,
            s_rows,
            s_rows,
            1,
            h_c,
            float(m_rows) / float(s_rows),
        )

    # Stratified per-expert sampling preserving exact (sub_n_groups * sub_rows_per_group == sampled_rows) alignment:
    if target_rows >= n_groups:
        rpg_s = min(rows_per_group, max(1, target_rows // n_groups))
        local_idx = np.linspace(0, rows_per_group - 1, num=rpg_s, dtype=np.int64)
        s_rows = n_groups * rpg_s
        buf = bytearray(s_rows * row_src_bytes)
        pos_i = 0
        for g in range(n_groups):
            base_r = g * rows_per_group
            for lr in local_idx:
                r_off = off0 + int(base_r + int(lr)) * row_src_bytes
                buf[pos_i * row_src_bytes : (pos_i + 1) * row_src_bytes] = sh_obj.read_slice(r_off, r_off + row_src_bytes)
                pos_i += 1
        return (
            buf,
            False,
            s_rows * nb_row,
            s_rows,
            rpg_s,
            n_groups,
            h_c,
            float(m_rows) / float(s_rows),
        )

    # Fewer target rows than experts: sample `target_rows` experts evenly (1 representative row per sampled expert):
    grp_idx = np.linspace(0, n_groups - 1, num=target_rows, dtype=np.int64)
    s_rows = int(grp_idx.size)
    buf = bytearray(s_rows * row_src_bytes)
    mid_local = rows_per_group // 2
    for dst_i, g in enumerate(grp_idx):
        r_idx = int(g) * rows_per_group + mid_local
        r_off = off0 + r_idx * row_src_bytes
        buf[dst_i * row_src_bytes : (dst_i + 1) * row_src_bytes] = sh_obj.read_slice(r_off, r_off + row_src_bytes)
    h_sub = np.ascontiguousarray(h_c[grp_idx], dtype=np.float32) if h_c is not None else None
    return (
        buf,
        False,
        s_rows * nb_row,
        s_rows,
        1,
        s_rows,
        h_sub,
        float(m_rows) / float(s_rows),
    )


def _merge_ple_kvs_only(
    ple_kvs: list[tuple[str, int, object]],
    seen: dict[str, tuple[int, object]],
    merged: list[tuple[str, int, object]],
    source_desc: str,
) -> None:
    arch = seen.get("general.architecture", (0, None))[1]
    ple_prefixes = (f"{arch}.ple.",) if isinstance(arch, str) else ()
    ple_extra_keys = (
        {
            f"{arch}.embedding_length_per_layer_input",
            f"{arch}.embedding_length_per_layer",
            f"{arch}.vocab_size_per_layer_input",
        }
        if isinstance(arch, str)
        else set()
    )
    for k, vt, v in ple_kvs:
        if k == "general.architecture" and "general.architecture" in seen and seen["general.architecture"] != (vt, v):
            raise ValueError(
                f"Conflicting general.architecture between --src ({seen['general.architecture']!r}) and {source_desc} ({(vt, v)!r})"
            )
        is_ple_meta = (ple_prefixes and k.startswith(ple_prefixes)) or (k in ple_extra_keys) or (".ple." in k)
        if not is_ple_meta:
            continue
        if k not in seen:
            seen[k] = (vt, v)
            merged.append((k, vt, v))
        elif seen[k] != (vt, v):
            raise ValueError(
                f"Conflicting PLE metadata key {k!r} between --src ({seen[k]!r}) and {source_desc} ({(vt, v)!r})"
            )


def _merge_source_shard_kvs(
    opened_sources: list[_OpenShard],
    ple_open: _OpenShard | None = None,
) -> list[tuple[str, int, object]]:
    """Merge model metadata KVs across all input shards in shard order while checking consistency."""
    merged: list[tuple[str, int, object]] = []
    seen: dict[str, tuple[int, object]] = {}
    for s_idx, sh in enumerate(opened_sources):
        if sh.is_external_ple_slot:
            if ple_open is None:
                _merge_ple_kvs_only(sh.parsed[1], seen, merged, f"shared PLE shard {Path(sh.path).name}")
            continue
        for k, vt, v in sh.parsed[1]:
            if s_idx > 0 and (k.startswith("split.") or k in ("general.alignment", "vtq.version")):
                continue
            if k not in seen:
                seen[k] = (vt, v)
                merged.append((k, vt, v))
            elif seen[k] == (vt, v):
                continue
            elif k == "general.architecture":
                raise ValueError(
                    f"Conflicting general.architecture across input shards: {seen[k]!r} vs {(vt, v)!r}"
                )
            elif k.startswith("split.") or k in PER_SHARD_ALLOWED_DIFF_KVS:
                # Keep shard 0's per-file alignment / file_type / split header declarations
                continue
            else:
                raise ValueError(
                    f"Conflicting model metadata key {k!r} across input shards: {seen[k]!r} vs {(vt, v)!r}"
                )
    if ple_open is not None:
        _merge_ple_kvs_only(ple_open.parsed[1], seen, merged, "--ple-gguf")
    return merged


def _prepare_base_kvs(
    src_kvs: list[tuple[str, int, object]],
    model_prefix: str,
    did_quantize: bool,
    has_quantized_output: bool,
) -> list[tuple[str, int, object]]:
    out_kvs: list[tuple[str, int, object]] = []
    has_qver = False
    for k, vt, v in src_kvs:
        if k.startswith("split."):
            continue
        if did_quantize and k == "general.file_type":
            continue
        if k == "general.quantization_version":
            has_qver = True
            if has_quantized_output:
                out_kvs.append((k, 4, GGML_QNT_VERSION))
            else:
                out_kvs.append((k, vt, v))
            continue
        if k == "general.name" and vt == 8:
            out_kvs.append((k, 8, model_prefix))
            continue
        out_kvs.append((k, vt, v))
    if has_quantized_output and not has_qver:
        out_kvs.append(("general.quantization_version", 4, GGML_QNT_VERSION))
    return out_kvs


def _active_checkpoint_dir(out_dir: Path, model_prefix: str) -> Path | None:
    """Return the currently active version directory (or `out_dir` for legacy unversioned checkpoints)."""
    info = _read_checkpoint_manifest_info(out_dir)
    if info is None or info[0].get("model") != model_prefix:
        return None
    return info[2]


def _read_manifest_owned_entries(
    chk_dir: Path,
    mf: dict,
    model_prefix: str,
    requested_links: dict[str, Path] | None = None,
) -> set[str]:
    owned = {f"{model_prefix}.manifest.json"}
    for sh in mf["shards"]:
        if isinstance(sh, dict) and isinstance(sh.get("file"), str):
            fname = Path(sh["file"]).name
            if _is_valid_owned_shard_filename(fname, model_prefix):
                owned.add(fname)
    if "links" in mf:
        links = mf.get("links")
        if isinstance(links, list):
            for lnk in links:
                if isinstance(lnk, str) and lnk in KNOWN_AUX_LINKS and (chk_dir / lnk).is_symlink():
                    owned.add(lnk)
    elif requested_links:
        for lnk, req_target in requested_links.items():
            if lnk not in KNOWN_AUX_LINKS:
                continue
            cur_lnk = chk_dir / lnk
            if not cur_lnk.is_symlink():
                continue
            try:
                if cur_lnk.resolve() == req_target.resolve():
                    owned.add(lnk)
            except OSError:
                pass
    copied_aux = mf.get("copied_aux")
    if isinstance(copied_aux, list):
        for aux_name in copied_aux:
            if isinstance(aux_name, str) and aux_name in KNOWN_AUX_LINKS:
                ap = chk_dir / aux_name
                if not _is_reparse_or_symlink(ap) and ap.exists():
                    owned.add(aux_name)
    return owned


def _read_previous_owned_files(
    out_dir: Path,
    model_prefix: str,
    requested_links: dict[str, Path] | None = None,
) -> set[str]:
    """Identify strictly converter-owned files from a prior VTQ manifest matching `model_prefix`."""
    info = _read_checkpoint_manifest_info(out_dir)
    if info is None:
        return set()
    mf, _, chk_dir = info
    return _read_manifest_owned_entries(chk_dir, mf, model_prefix, requested_links)


def _validate_ple_dimensions(
    ple_t: dict,
    ple_kvs: list[tuple[str, int, object]],
    replaced_src_tensors: list[dict],
    src_kvs: list[tuple[str, int, object]],
    src_tensors: list[dict] | None = None,
) -> None:
    """Verify external PLE tensor dimensions, storage layout, and head ranges against source tensors and model KVs."""
    ple_dims = tuple(int(d) for d in ple_t["dims"])
    ple_role = _canonical_tensor_role(ple_t["name"])
    for st in replaced_src_tensors:
        if _canonical_tensor_role(st["name"]) != ple_role:
            raise ValueError(
                f"External --ple-gguf tensor name {ple_t['name']!r} does not match source {st['name']!r}"
            )
        src_dims = tuple(int(d) for d in st["dims"])
        if src_dims != ple_dims:
            raise ValueError(
                f"External --ple-gguf tensor {ple_t['name']!r} dims {ple_dims} "
                f"do not match source tensor dims {src_dims}"
            )

    if not replaced_src_tensors and len(ple_dims) != 2:
        raise ValueError(f"External --ple-gguf tensor must be 2D, got {ple_dims}")

    kv_map = {k: v for (k, _, v) in src_kvs}
    ple_kv_map = {k: v for (k, _, v) in ple_kvs}
    arch = kv_map.get("general.architecture")
    ple_arch = ple_kv_map.get("general.architecture")
    if isinstance(arch, str) and isinstance(ple_arch, str) and arch != ple_arch:
        raise ValueError(f"External --ple-gguf architecture {ple_arch!r} does not match source {arch!r}")

    if isinstance(arch, str):
        hoff_kv = kv_map.get(f"{arch}.ple.head_offsets")
        hsz_kv = kv_map.get(f"{arch}.ple.head_vocab_sizes")
        has_head_table = (
            isinstance(hoff_kv, tuple) and len(hoff_kv) == 2
            and isinstance(hsz_kv, tuple) and len(hsz_kv) == 2
        )

        # When no original PLE tensor is present in `--src`, derive valid PLE shapes from architecture layout KVs:
        if not replaced_src_tensors:
            in_dim = kv_map.get(f"{arch}.embedding_length_per_layer_input")
            pl_dim = kv_map.get(f"{arch}.embedding_length_per_layer")
            per_layer_w = in_dim if (isinstance(in_dim, int) and in_dim > 0) else (
                pl_dim if (isinstance(pl_dim, int) and pl_dim > 0) else None
            )
            if per_layer_w is not None:
                n_ple_candidates: set[int] = set()
                ple_layers_kv = kv_map.get(f"{arch}.ple.layers")
                if isinstance(ple_layers_kv, tuple) and len(ple_layers_kv) == 2 and len(ple_layers_kv[1]) > 0:
                    n_ple_candidates.add(len(ple_layers_kv[1]))
                blk_cnt = kv_map.get(f"{arch}.block_count")
                nextn_cnt = kv_map.get(f"{arch}.nextn_predict_layers")
                if isinstance(blk_cnt, int) and blk_cnt > 0:
                    n_ple_candidates.add(blk_cnt)
                    if isinstance(nextn_cnt, int) and 0 < nextn_cnt < blk_cnt:
                        n_ple_candidates.add(blk_cnt - nextn_cnt)
                    if arch == "qwen4exp" and blk_cnt == 41:
                        n_ple_candidates.add(40)

                if has_head_table:
                    valid_widths = {per_layer_w}
                elif arch in ("gemma3n", "gemma4") and n_ple_candidates:
                    # llama.cpp Gemma 3n / Gemma 4 packs [n_embd_per_layer * n_layer, n_vocab_per_layer]
                    valid_widths = {per_layer_w * n_l for n_l in n_ple_candidates}
                else:
                    valid_widths = {per_layer_w} | {per_layer_w * n_l for n_l in n_ple_candidates}

                if not ple_dims or ple_dims[0] not in valid_widths:
                    raise ValueError(
                        f"External --ple-gguf width {ple_dims[0] if ple_dims else 'none'} incompatible with "
                        f"{arch} PLE width metadata (expected one of {sorted(valid_widths)})"
                    )

            vocab_ple = kv_map.get(f"{arch}.vocab_size_per_layer_input")
            if not has_head_table:
                expected_ple_rows: int | None = None
                expected_rows_desc = ""
                if isinstance(vocab_ple, int) and vocab_ple > 0:
                    expected_ple_rows = vocab_ple
                    expected_rows_desc = f"{arch}.vocab_size_per_layer_input={vocab_ple}"
                elif arch in ("gemma3n", "gemma4"):
                    embd_rows: int | None = None
                    if src_tensors:
                        for st_c in src_tensors:
                            if _canonical_tensor_role(str(st_c.get("name", ""))) == "token_embd":
                                st_dims = tuple(int(d) for d in st_c.get("dims", ()))
                                if len(st_dims) >= 2 and st_dims[1] > 0:
                                    embd_rows = st_dims[1]
                                    break
                    tok_rows: int | None = None
                    tok_kv = kv_map.get("tokenizer.ggml.tokens")
                    if (
                        isinstance(tok_kv, tuple)
                        and len(tok_kv) == 2
                        and isinstance(tok_kv[1], (list, tuple))
                        and len(tok_kv[1]) > 0
                    ):
                        tok_rows = len(tok_kv[1])
                    elif isinstance(tok_kv, list) and len(tok_kv) > 0:
                        tok_rows = len(tok_kv)
                    vocab_kv = kv_map.get(f"{arch}.vocab_size")
                    if embd_rows is not None and tok_rows is not None and embd_rows != tok_rows:
                        raise ValueError(
                            f"Conflicting {arch} vocabulary size between token_embd ({embd_rows}) "
                            f"and tokenizer.ggml.tokens ({tok_rows})"
                        )
                    if embd_rows is not None:
                        expected_ple_rows = embd_rows
                        expected_rows_desc = f"{arch} token_embd rows ({embd_rows})"
                    elif tok_rows is not None:
                        expected_ple_rows = tok_rows
                        expected_rows_desc = f"{arch} tokenizer.ggml.tokens count ({tok_rows})"
                    elif isinstance(vocab_kv, int) and vocab_kv > 0:
                        expected_ple_rows = vocab_kv
                        expected_rows_desc = f"{arch}.vocab_size={vocab_kv}"
                    elif src_tensors is not None:
                        raise ValueError(
                            f"Cannot verify external --ple-gguf vocabulary rows for {arch}: "
                            f"source lacks token_embd.weight and tokenizer.ggml.tokens"
                        )
                if expected_ple_rows is not None and ple_dims[1] != expected_ple_rows:
                    raise ValueError(
                        f"External --ple-gguf vocab rows {ple_dims[1]} != {expected_rows_desc}"
                    )

        if has_head_table:
            if len(ple_dims) != 2:
                raise ValueError(f"External --ple-gguf tensor must be 2D for PLE head table lookup, got {ple_dims}")
            ple_rows = ple_dims[1]
            hoffs, hsizes = hoff_kv[1], hsz_kv[1]
            if len(hoffs) != len(hsizes):
                raise ValueError("Mismatched ple.head_offsets and ple.head_vocab_sizes lengths")
            for h_idx, (hoff, hsz) in enumerate(zip(hoffs, hsizes)):
                hoff_i, hsz_i = int(hoff), int(hsz)
                if hsz_i <= 0 or hoff_i < 0 or hoff_i + hsz_i > ple_rows:
                    raise ValueError(
                        f"External --ple-gguf rows={ple_rows} out of range for PLE head {h_idx} [{hoff_i}, +{hsz_i})"
                    )


def _apply_default_dir_mode(path: Path) -> None:
    if os.name != "nt":
        umask = os.umask(0)
        os.umask(umask)
        os.chmod(path, 0o777 & ~umask)


def _apply_win32_sd_dacl_to_dst(
    advapi32,
    p_sd: ctypes.c_void_p,
    p_dacl: ctypes.c_void_p,
    ref_desc: object,
    dst_path: Path,
    freeze_inherited: bool,
) -> None:
    se_file_object = 1
    dacl_sec_info = 0x00000004
    protected_dacl_sec_info = 0x80000000
    unprotected_dacl_sec_info = 0x20000000
    se_dacl_present = 0x0004
    se_dacl_protected = 0x1000
    inherited_ace_flag = 0x10
    no_acl_fs_errors = {1, 50}

    class _AclHeader(ctypes.Structure):
        _fields_ = [
            ("AclRevision", ctypes.c_ubyte),
            ("Sbz1", ctypes.c_ubyte),
            ("AclSize", _wintypes.WORD),
            ("AceCount", _wintypes.WORD),
            ("Sbz2", _wintypes.WORD),
        ]

    get_ctrl = advapi32.GetSecurityDescriptorControl
    get_ctrl.argtypes = [ctypes.c_void_p, ctypes.POINTER(_wintypes.WORD), ctypes.POINTER(_wintypes.DWORD)]
    get_ctrl.restype = _wintypes.BOOL

    get_ace = advapi32.GetAce
    get_ace.argtypes = [ctypes.c_void_p, _wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p)]
    get_ace.restype = _wintypes.BOOL

    set_sec = advapi32.SetNamedSecurityInfoW
    set_sec.argtypes = [
        _wintypes.LPWSTR, ctypes.c_int, _wintypes.DWORD,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    set_sec.restype = _wintypes.DWORD

    ctrl = _wintypes.WORD()
    rev = _wintypes.DWORD()
    if not get_ctrl(p_sd, ctypes.byref(ctrl), ctypes.byref(rev)):
        err = ctypes.get_last_error()
        raise PermissionError(err, f"GetSecurityDescriptorControl failed on {ref_desc} (WinError {err})")
    if not (ctrl.value & se_dacl_present):
        return
    if freeze_inherited:
        if p_dacl.value:
            acl_hdr = _AclHeader.from_address(p_dacl.value)
            for ace_idx in range(int(acl_hdr.AceCount)):
                p_ace = ctypes.c_void_p()
                if not get_ace(p_dacl, ace_idx, ctypes.byref(p_ace)) or not p_ace.value:
                    err = ctypes.get_last_error()
                    raise PermissionError(err, f"GetAce({ace_idx}) failed on {ref_desc} (WinError {err})")
                ace_bytes = ctypes.cast(p_ace.value, ctypes.POINTER(ctypes.c_ubyte))
                ace_bytes[1] &= (~inherited_ace_flag) & 0xFF
        sec_flags = dacl_sec_info | protected_dacl_sec_info
        want_protected = True
    else:
        want_protected = bool(ctrl.value & se_dacl_protected)
        sec_flags = dacl_sec_info | (
            protected_dacl_sec_info if want_protected else unprotected_dacl_sec_info
        )

    def _canonical_ace_tuples(p_acl_ptr: ctypes.c_void_p) -> list[tuple[int, int, bytes]] | None:
        if not p_acl_ptr.value:
            return []
        hdr = _AclHeader.from_address(p_acl_ptr.value)
        seen_aces: set[tuple[int, int, bytes]] = set()
        ordered: list[tuple[int, int, bytes]] = []
        flag_mask = 0xFF if freeze_inherited else ((~inherited_ace_flag) & 0xFF)
        for idx_a in range(int(hdr.AceCount)):
            pa = ctypes.c_void_p()
            if not get_ace(p_acl_ptr, idx_a, ctypes.byref(pa)) or not pa.value:
                return None
            raw_hdr = (ctypes.c_ubyte * 4).from_address(pa.value)
            ace_size = int(raw_hdr[2]) | (int(raw_hdr[3]) << 8)
            if ace_size < 4:
                return None
            payload = ctypes.string_at(pa.value + 4, ace_size - 4)
            key = (int(raw_hdr[0]), int(raw_hdr[1]) & flag_mask, payload)
            if key not in seen_aces:
                seen_aces.add(key)
                ordered.append(key)
        return ordered

    # Skip redundant `SetNamedSecurityInfoW` (`WRITE_DAC`) when `dst_path` already carries an equivalent DACL:
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    get_sec = advapi32.GetNamedSecurityInfoW
    get_sec.argtypes = [
        _wintypes.LPCWSTR, ctypes.c_int, _wintypes.DWORD,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    get_sec.restype = _wintypes.DWORD
    local_free = kernel32.LocalFree
    local_free.argtypes = [ctypes.c_void_p]
    local_free.restype = ctypes.c_void_p

    p_dst_dacl = ctypes.c_void_p()
    p_dst_sd = ctypes.c_void_p()
    rc_cur = get_sec(str(dst_path), se_file_object, dacl_sec_info, None, None, ctypes.byref(p_dst_dacl), None, ctypes.byref(p_dst_sd))
    if rc_cur == 0:
        try:
            dst_ctrl = _wintypes.WORD()
            dst_rev = _wintypes.DWORD()
            if get_ctrl(p_dst_sd, ctypes.byref(dst_ctrl), ctypes.byref(dst_rev)) and (dst_ctrl.value & se_dacl_present):
                dst_protected = bool(dst_ctrl.value & se_dacl_protected)
                if dst_protected == want_protected:
                    ref_aces = _canonical_ace_tuples(p_dacl)
                    dst_aces = _canonical_ace_tuples(p_dst_dacl)
                    if ref_aces is not None and ref_aces == dst_aces:
                        return
        finally:
            if p_dst_sd.value:
                local_free(p_dst_sd)

    rc2 = set_sec(str(dst_path), se_file_object, sec_flags, None, None, p_dacl, None)
    if rc2 != 0 and rc2 not in no_acl_fs_errors:
        raise PermissionError(rc2, f"SetNamedSecurityInfoW failed on {dst_path} (WinError {rc2})")


def _copy_win32_dacl_from_fd(src_fd: int, ref_desc: object, dst_path: Path, *, freeze_inherited: bool = False) -> None:
    """Copy the NTFS DACL directly from an already-open OS file descriptor (`GetSecurityInfo` without path TOCTOU)."""
    if os.name != "nt":
        return
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    get_sec_h = advapi32.GetSecurityInfo
    get_sec_h.argtypes = [
        _wintypes.HANDLE, ctypes.c_int, _wintypes.DWORD,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    get_sec_h.restype = _wintypes.DWORD
    local_free = kernel32.LocalFree
    local_free.argtypes = [ctypes.c_void_p]
    local_free.restype = ctypes.c_void_p

    h_os = msvcrt.get_osfhandle(src_fd)
    p_dacl = ctypes.c_void_p()
    p_sd = ctypes.c_void_p()
    rc = get_sec_h(_wintypes.HANDLE(h_os), 1, 0x00000004, None, None, ctypes.byref(p_dacl), None, ctypes.byref(p_sd))
    if rc != 0:
        if rc in (1, 50):
            return
        raise PermissionError(rc, f"GetSecurityInfo failed on open handle for {ref_desc} (WinError {rc})")
    try:
        _apply_win32_sd_dacl_to_dst(advapi32, p_sd, p_dacl, ref_desc, dst_path, freeze_inherited)
    finally:
        if p_sd.value:
            local_free(p_sd)


def _copy_win32_dacl(ref_path: Path, dst_path: Path, *, freeze_inherited: bool = False) -> None:
    """Copy the NTFS DACL from `ref_path` onto `dst_path` on Windows."""
    if os.name != "nt":
        return
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    get_sec = advapi32.GetNamedSecurityInfoW
    get_sec.argtypes = [
        _wintypes.LPCWSTR, ctypes.c_int, _wintypes.DWORD,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    get_sec.restype = _wintypes.DWORD
    local_free = kernel32.LocalFree
    local_free.argtypes = [ctypes.c_void_p]
    local_free.restype = ctypes.c_void_p

    p_dacl = ctypes.c_void_p()
    p_sd = ctypes.c_void_p()
    rc = get_sec(str(ref_path), 1, 0x00000004, None, None, ctypes.byref(p_dacl), None, ctypes.byref(p_sd))
    if rc != 0:
        if rc in (1, 50):
            return
        raise PermissionError(rc, f"GetNamedSecurityInfoW failed on {ref_path} (WinError {rc})")
    try:
        _apply_win32_sd_dacl_to_dst(advapi32, p_sd, p_dacl, ref_path, dst_path, freeze_inherited)
    finally:
        if p_sd.value:
            local_free(p_sd)


def _set_win32_owner_only_dacl(target_path: Path) -> int:
    """Apply a protected owner/SYSTEM/Administrators Full-Control DACL on Windows NTFS and return the Win32 status code."""
    if os.name != "nt":
        return 0
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    open_proc_tok = advapi32.OpenProcessToken
    open_proc_tok.argtypes = [_wintypes.HANDLE, _wintypes.DWORD, ctypes.POINTER(_wintypes.HANDLE)]
    open_proc_tok.restype = _wintypes.BOOL

    get_tok_info = advapi32.GetTokenInformation
    get_tok_info.argtypes = [_wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, _wintypes.DWORD, ctypes.POINTER(_wintypes.DWORD)]
    get_tok_info.restype = _wintypes.BOOL

    sid_to_str = advapi32.ConvertSidToStringSidW
    sid_to_str.argtypes = [ctypes.c_void_p, ctypes.POINTER(_wintypes.LPWSTR)]
    sid_to_str.restype = _wintypes.BOOL

    sddl_to_sd = advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW
    sddl_to_sd.argtypes = [_wintypes.LPCWSTR, _wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(_wintypes.ULONG)]
    sddl_to_sd.restype = _wintypes.BOOL

    get_sd_dacl = advapi32.GetSecurityDescriptorDacl
    get_sd_dacl.argtypes = [ctypes.c_void_p, ctypes.POINTER(_wintypes.BOOL), ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(_wintypes.BOOL)]
    get_sd_dacl.restype = _wintypes.BOOL

    set_sec = advapi32.SetNamedSecurityInfoW
    set_sec.argtypes = [
        _wintypes.LPWSTR, ctypes.c_int, _wintypes.DWORD,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    set_sec.restype = _wintypes.DWORD

    get_cur_proc = kernel32.GetCurrentProcess
    get_cur_proc.argtypes = []
    get_cur_proc.restype = _wintypes.HANDLE

    close_handle = kernel32.CloseHandle
    close_handle.argtypes = [_wintypes.HANDLE]
    close_handle.restype = _wintypes.BOOL

    local_free = kernel32.LocalFree
    local_free.argtypes = [ctypes.c_void_p]
    local_free.restype = ctypes.c_void_p

    tok = _wintypes.HANDLE()
    if not open_proc_tok(get_cur_proc(), 0x0008, ctypes.byref(tok)):
        return 0
    p_sid_str = _wintypes.LPWSTR()
    p_sd = ctypes.c_void_p()
    try:
        needed = _wintypes.DWORD(0)
        get_tok_info(tok, 1, None, 0, ctypes.byref(needed))
        if needed.value == 0:
            return 0
        buf = ctypes.create_string_buffer(needed.value)
        if not get_tok_info(tok, 1, buf, needed.value, ctypes.byref(needed)):
            return 0
        p_sid = ctypes.cast(buf, ctypes.POINTER(ctypes.c_void_p))[0]
        if not sid_to_str(p_sid, ctypes.byref(p_sid_str)):
            return 0
        sddl = f"D:P(A;OICI;FA;;;{p_sid_str.value})(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)"
        if not sddl_to_sd(sddl, 1, ctypes.byref(p_sd), None):
            return 0
        present = _wintypes.BOOL()
        defaulted = _wintypes.BOOL()
        p_dacl = ctypes.c_void_p()
        if not get_sd_dacl(p_sd, ctypes.byref(present), ctypes.byref(p_dacl), ctypes.byref(defaulted)) or not present.value:
            return 0
        return int(set_sec(str(target_path), 1, 0x00000004 | 0x80000000, None, None, p_dacl, None))
    finally:
        if p_sd.value:
            local_free(p_sd)
        if p_sid_str.value:
            local_free(ctypes.cast(p_sid_str, ctypes.c_void_p))
        close_handle(tok)


def _restrict_stage_dir_permissions(stage_dir: Path, ref_dir: Path | None = None) -> None:
    """Restrict `stage_dir` to owner-only access (`0700`/`02700` or protected owner DACL) while inheriting POSIX group/setgid."""
    st = os.lstat(stage_dir)
    if not stat.S_ISDIR(st.st_mode) or (hasattr(stage_dir, "is_junction") and stage_dir.is_junction()):
        raise ValueError(f"Staging directory must be a real directory: {stage_dir}")
    if os.name != "nt":
        stage_mode = 0o700
        if ref_dir is not None and ref_dir.exists() and not _is_reparse_or_symlink(ref_dir) and ref_dir.is_dir():
            ref_st = os.lstat(ref_dir)
            gid_ok = (st.st_gid == ref_st.st_gid)
            if not gid_ok and hasattr(os, "chown"):
                try:
                    os.chown(stage_dir, -1, ref_st.st_gid)
                    gid_ok = True
                except OSError:
                    gid_ok = False
            if gid_ok and (stat.S_IMODE(ref_st.st_mode) & stat.S_ISGID):
                stage_mode = 0o2700
        os.chmod(stage_dir, stage_mode)
        return

    rc = _set_win32_owner_only_dacl(stage_dir)
    if rc not in (0, 1, 50):
        raise PermissionError(rc, f"Failed to restrict Windows staging directory DACL on {stage_dir} (WinError {rc})")


_NO_ACL_XATTR_ERRNOS = {
    errno.ENODATA,
    getattr(errno, "ENOATTR", errno.ENODATA),
    errno.EOPNOTSUPP,
    errno.ENOTSUP,
    errno.ENOSYS,
}


def _read_posix_acl_xattr(path: Path, xname: str) -> bytes | None:
    """Return raw POSIX ACL xattr bytes if `path` carries one, or `None` if `path` has no POSIX ACL."""
    if os.name == "nt" or not hasattr(os, "getxattr"):
        return None
    try:
        return os.getxattr(path, xname, follow_symlinks=False)
    except OSError as exc:
        if exc.errno in _NO_ACL_XATTR_ERRNOS:
            return None
        raise


def _remove_posix_acl_xattr_if_any(path: Path, xname: str) -> None:
    if os.name == "nt" or not hasattr(os, "removexattr"):
        return
    try:
        os.removexattr(path, xname, follow_symlinks=False)
    except OSError as exc:
        if exc.errno in _NO_ACL_XATTR_ERRNOS:
            return
        raise


def _read_posix_acl_xattr_fd(src_fd: int, xname: str) -> bytes | None:
    """Read raw POSIX ACL xattr directly from an open file descriptor (`fgetxattr`)."""
    if os.name == "nt" or not hasattr(os, "getxattr"):
        return None
    try:
        return os.getxattr(src_fd, xname)
    except TypeError:
        proc_fd = Path(f"/proc/self/fd/{src_fd}")
        if proc_fd.exists():
            try:
                return os.getxattr(proc_fd, xname, follow_symlinks=True)
            except OSError as exc:
                if exc.errno in _NO_ACL_XATTR_ERRNOS:
                    return None
                raise
        return None
    except OSError as exc:
        if exc.errno in _NO_ACL_XATTR_ERRNOS:
            return None
        raise


def _build_posix_acl_for_ownership_change(
    ref_acl: bytes | None,
    mode: int,
    src_uid: int,
    add_former_owner: bool,
    gid_ok: bool,
    former_perm: int | None = None,
    force_owner_rwx: bool = False,
) -> bytes:
    """Synthesize or adapt a Linux v2 `system.posix_acl_access` blob so a former/target owner (`src_uid`) retains
    access across UID boundaries, while clamping `ACL_GROUP_OBJ` to `other` if group ownership could not match."""
    u_obj_perm = (mode >> 6) & 0o7
    o_perm = mode & 0o7
    g_obj_perm = (mode >> 3) & 0o7
    named_users: dict[int, int] = {}
    named_groups: dict[int, int] = {}
    old_mask: int | None = None

    if ref_acl is not None:
        if len(ref_acl) < 4 or ((len(ref_acl) - 4) % 8) != 0 or struct.unpack_from("<I", ref_acl, 0)[0] != 2:
            raise PermissionError("Unsupported non-v2 POSIX access ACL layout across UID/GID boundary")
        for off in range(4, len(ref_acl), 8):
            tag, perm, eid = struct.unpack_from("<HHI", ref_acl, off)
            p_bits = int(perm) & 0o7
            if tag == 0x01:
                u_obj_perm = p_bits
            elif tag == 0x02:
                named_users[int(eid)] = p_bits
            elif tag == 0x04:
                g_obj_perm = p_bits
            elif tag == 0x08:
                named_groups[int(eid)] = p_bits
            elif tag == 0x10:
                old_mask = p_bits
            elif tag == 0x20:
                o_perm = p_bits
            else:
                raise PermissionError(f"Unsupported POSIX ACL tag 0x{tag:x}")
        if old_mask is not None:
            g_obj_perm &= old_mask
            for uid_k in list(named_users.keys()):
                named_users[uid_k] &= old_mask
            for gid_k in list(named_groups.keys()):
                named_groups[gid_k] &= old_mask

    if not gid_ok:
        g_obj_perm &= o_perm

    if add_former_owner:
        former_rx = (u_obj_perm & 0o5) if former_perm is None else (int(former_perm) & 0o7)
        if former_rx:
            named_users[src_uid] = named_users.get(src_uid, 0) | former_rx

    if force_owner_rwx:
        u_obj_perm = 0o7

    new_mask = g_obj_perm
    for p_u in named_users.values():
        new_mask |= p_u
    for p_g in named_groups.values():
        new_mask |= p_g

    undef_id = 0xFFFFFFFF
    parts = [struct.pack("<I", 2), struct.pack("<HHI", 0x01, u_obj_perm, undef_id)]
    for uid_k in sorted(named_users.keys()):
        parts.append(struct.pack("<HHI", 0x02, named_users[uid_k], uid_k))
    parts.append(struct.pack("<HHI", 0x04, g_obj_perm, undef_id))
    for gid_k in sorted(named_groups.keys()):
        parts.append(struct.pack("<HHI", 0x08, named_groups[gid_k], gid_k))
    parts.append(struct.pack("<HHI", 0x10, new_mask, undef_id))
    parts.append(struct.pack("<HHI", 0x20, o_perm, undef_id))
    return b"".join(parts)


def _apply_posix_file_security(
    st: os.stat_result,
    ref_acl: bytes | None,
    ref_desc: object,
    dst_file: Path,
) -> None:
    dst_st = os.lstat(dst_file)
    if not stat.S_ISREG(st.st_mode) or not stat.S_ISREG(dst_st.st_mode):
        raise ValueError(f"Security metadata sync requires regular files: {ref_desc} -> {dst_file}")
    # Strip S_ISUID / S_ISGID / S_ISVTX unconditionally on copied regular files:
    mode = stat.S_IMODE(st.st_mode) & 0o0777
    uid_ok = (dst_st.st_uid == st.st_uid)
    gid_ok = (dst_st.st_gid == st.st_gid)
    if (not uid_ok or not gid_ok) and hasattr(os, "chown"):
        if not uid_ok:
            try:
                os.chown(dst_file, st.st_uid, st.st_gid)
                uid_ok = True
                gid_ok = True
            except OSError:
                pass
        if not gid_ok:
            try:
                os.chown(dst_file, -1, st.st_gid)
                gid_ok = True
            except OSError:
                gid_ok = False

    orig_owner_rx = (mode >> 6) & 0o005
    other_bits = mode & 0o007
    need_former_owner_acl = (not uid_ok) and ((orig_owner_rx & ~other_bits) != 0)

    if ref_acl is not None or need_former_owner_acl:
        if not hasattr(os, "setxattr"):
            raise PermissionError(f"Cannot preserve POSIX access ACL (setxattr unavailable): {ref_desc} -> {dst_file}")
        if uid_ok and gid_ok and ref_acl is not None:
            acl_to_set = ref_acl
        else:
            acl_to_set = _build_posix_acl_for_ownership_change(
                ref_acl=ref_acl,
                mode=mode,
                src_uid=st.st_uid,
                add_former_owner=need_former_owner_acl,
                gid_ok=gid_ok,
            )
        try:
            os.setxattr(dst_file, "system.posix_acl_access", acl_to_set, follow_symlinks=False)
        except OSError as exc:
            raise PermissionError(
                f"Cannot preserve POSIX access ACL onto destination {dst_file}: {exc}"
            ) from exc
        cur_m = stat.S_IMODE(os.lstat(dst_file).st_mode)
        if cur_m & 0o7000:
            os.chmod(dst_file, cur_m & 0o0777)
    else:
        if not gid_ok:
            grp_bits = (mode >> 3) & 0o007
            mode = (mode & ~0o070) | ((grp_bits & other_bits) << 3)
        _remove_posix_acl_xattr_if_any(dst_file, "system.posix_acl_access")
        os.chmod(dst_file, mode)


def _copy_security_metadata_from_fd(
    src_fd: int,
    dst_file: Path,
    *,
    ref_desc: object = "<fd>",
    freeze_inherited: bool = False,
) -> None:
    """Preserve permissions, ownership/former-owner read access, and POSIX/NTFS ACLs directly from an open `src_fd`."""
    st = os.fstat(src_fd)
    dst_st = os.lstat(dst_file)
    if not stat.S_ISREG(st.st_mode) or not stat.S_ISREG(dst_st.st_mode):
        raise ValueError(f"Security metadata sync requires regular files: {ref_desc} -> {dst_file}")
    mode = stat.S_IMODE(st.st_mode) & 0o0777
    if os.name != "nt":
        ref_acl = _read_posix_acl_xattr_fd(src_fd, "system.posix_acl_access")
        _apply_posix_file_security(st, ref_acl, ref_desc, dst_file)
    else:
        os.chmod(dst_file, mode)
        _copy_win32_dacl_from_fd(src_fd, ref_desc, dst_file, freeze_inherited=freeze_inherited)


def _copy_security_metadata(ref_file: Path, dst_file: Path, *, freeze_inherited: bool = False) -> None:
    """Preserve permissions, group ownership, and POSIX/NTFS access ACLs from `ref_file` onto `dst_file`."""
    st = os.lstat(ref_file)
    dst_st = os.lstat(dst_file)
    if not stat.S_ISREG(st.st_mode) or not stat.S_ISREG(dst_st.st_mode):
        raise ValueError(f"Security metadata sync requires regular files: {ref_file} -> {dst_file}")
    mode = stat.S_IMODE(st.st_mode) & 0o0777
    if os.name != "nt":
        ref_acl = _read_posix_acl_xattr(ref_file, "system.posix_acl_access")
        _apply_posix_file_security(st, ref_acl, ref_file, dst_file)
    else:
        os.chmod(dst_file, mode)
        _copy_win32_dacl(ref_file, dst_file, freeze_inherited=freeze_inherited)


def _sync_dir_traverse_metadata(
    ref_dir: Path,
    dst_dir: Path,
    *,
    freeze_inherited: bool = False,
    preserve_owner_write: bool = False,
) -> None:
    """Propagate directory read/traverse permissions, sticky/setgid bits, ownership/group, and ACLs from `ref_dir` to `dst_dir`.

    Avoids redundant `chmod`/`setxattr` mutations when an existing shared directory (such as `.vtq_versions`) already
    matches the target mode, group, and ACLs, and preserves access for `ref_dir`'s owner across UID boundaries.
    """
    st = os.lstat(ref_dir)
    dst_st = os.lstat(dst_dir)
    if (
        not stat.S_ISDIR(st.st_mode)
        or not stat.S_ISDIR(dst_st.st_mode)
        or (hasattr(ref_dir, "is_junction") and ref_dir.is_junction())
        or (hasattr(dst_dir, "is_junction") and dst_dir.is_junction())
    ):
        raise ValueError(f"Directory permission sync requires real non-symlink directories: {ref_dir} -> {dst_dir}")
    if os.name == "nt":
        _copy_win32_dacl(ref_dir, dst_dir, freeze_inherited=freeze_inherited)
        return
    ref_imode = stat.S_IMODE(st.st_mode)
    uid_ok = (dst_st.st_uid == st.st_uid)
    gid_ok = (dst_st.st_gid == st.st_gid)
    if (not uid_ok or not gid_ok) and hasattr(os, "chown"):
        if not uid_ok:
            try:
                os.chown(dst_dir, st.st_uid, st.st_gid)
                uid_ok = True
                gid_ok = True
            except OSError:
                pass
        if not gid_ok:
            try:
                os.chown(dst_dir, -1, st.st_gid)
                gid_ok = True
            except OSError:
                gid_ok = False
    sticky_bit = ref_imode & stat.S_ISVTX
    sgid_bit = (ref_imode & stat.S_ISGID) if gid_ok else 0
    special_bits = sticky_bit | sgid_bit

    ref_access_acl = _read_posix_acl_xattr(ref_dir, "system.posix_acl_access")
    ref_default_acl = _read_posix_acl_xattr(ref_dir, "system.posix_acl_default")
    cur_default_acl = _read_posix_acl_xattr(dst_dir, "system.posix_acl_default")

    if ref_default_acl is not None:
        if not gid_ok or not hasattr(os, "setxattr"):
            raise PermissionError(f"Cannot preserve POSIX default ACL on directory: {ref_dir} -> {dst_dir}")
        if cur_default_acl != ref_default_acl:
            try:
                os.setxattr(dst_dir, "system.posix_acl_default", ref_default_acl, follow_symlinks=False)
            except OSError as exc:
                raise PermissionError(f"Cannot preserve POSIX default ACL onto {dst_dir}: {exc}") from exc
    elif cur_default_acl is not None:
        _remove_posix_acl_xattr_if_any(dst_dir, "system.posix_acl_default")

    euid = os.geteuid() if hasattr(os, "geteuid") else dst_st.st_uid
    can_mutate_dst_attrs = (dst_st.st_uid == euid or euid == 0)
    orig_owner_rx = (ref_imode >> 6) & 0o005
    orig_owner_grant = (ref_imode >> 6) & (0o007 if preserve_owner_write else 0o005)
    other_bits = ref_imode & 0o007
    want_former_owner_acl = (not uid_ok) and ((orig_owner_rx & ~other_bits) != 0)

    def _existing_posix_acl_satisfies_non_owner(acl_blob: bytes, dst_uid: int) -> bool:
        if ref_access_acl is not None:
            return False
        if len(acl_blob) < 4 or ((len(acl_blob) - 4) % 8) != 0 or struct.unpack_from("<I", acl_blob, 0)[0] != 2:
            return False
        u_obj = 0
        g_obj = 0
        o_obj = 0
        mask_bits: int | None = None
        named_u: dict[int, int] = {}
        named_g: dict[int, int] = {}
        for off in range(4, len(acl_blob), 8):
            tag, perm, eid = struct.unpack_from("<HHI", acl_blob, off)
            p_b = int(perm) & 0o7
            if tag == 0x01:
                u_obj = p_b
            elif tag == 0x02:
                named_u[int(eid)] = p_b
            elif tag == 0x04:
                g_obj = p_b
            elif tag == 0x08:
                named_g[int(eid)] = p_b
            elif tag == 0x10:
                mask_bits = p_b
            elif tag == 0x20:
                o_obj = p_b
            else:
                return False
        eff_mask = 0o7 if mask_bits is None else mask_bits
        req_g = ((ref_imode >> 3) & 0o7) if gid_ok else other_bits
        if o_obj != other_bits or (g_obj & eff_mask) != req_g or named_g:
            return False
        for uid_k, u_perm in named_u.items():
            if uid_k != st.st_uid and ((u_perm & eff_mask) & ~req_g) != 0:
                return False
        if st.st_uid == dst_uid:
            owner_eff = u_obj
        elif st.st_uid in named_u:
            owner_eff = named_u[st.st_uid] & eff_mask
        elif gid_ok:
            owner_eff = g_obj & eff_mask
        else:
            owner_eff = o_obj
        return (owner_eff & orig_owner_grant) == orig_owner_grant

    if ref_access_acl is not None or want_former_owner_acl:
        if ref_access_acl is not None and not gid_ok:
            raise PermissionError(f"Cannot preserve POSIX access ACL on directory: {ref_dir} -> {dst_dir}")
        if uid_ok and gid_ok and ref_access_acl is not None:
            target_access_acl = ref_access_acl
        else:
            target_access_acl = _build_posix_acl_for_ownership_change(
                ref_acl=ref_access_acl,
                mode=0o700 | (ref_imode & 0o077),
                src_uid=st.st_uid,
                add_former_owner=want_former_owner_acl,
                gid_ok=gid_ok,
                former_perm=orig_owner_grant if ref_access_acl is None else None,
                force_owner_rwx=True,
            )
        cur_access_acl = _read_posix_acl_xattr(dst_dir, "system.posix_acl_access")
        if not can_mutate_dst_attrs:
            cur_m = stat.S_IMODE(os.lstat(dst_dir).st_mode)
            grp_cov = ((ref_imode >> 3) & 0o007) if gid_ok else other_bits
            req_g = ((ref_imode >> 3) & 0o007) if gid_ok else other_bits
            acl_ok = (
                cur_access_acl == target_access_acl
                or (cur_access_acl is not None and _existing_posix_acl_satisfies_non_owner(cur_access_acl, dst_st.st_uid))
                or (
                    cur_access_acl is None
                    and ref_access_acl is None
                    and (orig_owner_rx & ~grp_cov) == 0
                    and ((cur_m >> 3) & 0o007) == req_g
                    and (cur_m & 0o007) == other_bits
                )
            )
            if acl_ok and (cur_m & 0o7000) == special_bits:
                return
            raise PermissionError(
                f"Cannot update POSIX ACL/mode on non-owned directory {dst_dir} (owned by UID {dst_st.st_uid}, euid={euid})"
            )
        if not hasattr(os, "setxattr"):
            raise PermissionError(f"Cannot preserve POSIX access ACL (setxattr unavailable): {ref_dir} -> {dst_dir}")
        acl_applied = True
        if cur_access_acl != target_access_acl:
            try:
                os.setxattr(dst_dir, "system.posix_acl_access", target_access_acl, follow_symlinks=False)
            except OSError as exc:
                grp_cov = ((ref_imode >> 3) & 0o007) if gid_ok else other_bits
                if (
                    ref_access_acl is None
                    and exc.errno in (errno.EOPNOTSUPP, errno.ENOTSUP)
                    and (orig_owner_rx & ~grp_cov) == 0
                ):
                    acl_applied = False
                else:
                    raise PermissionError(f"Cannot preserve POSIX access ACL onto {dst_dir}: {exc}") from exc
        if acl_applied:
            cur_m = stat.S_IMODE(os.lstat(dst_dir).st_mode)
            target_m = (cur_m & 0o0777) | special_bits
            if cur_m != target_m:
                os.chmod(dst_dir, target_m)
            return

    mode = 0o700 | (ref_imode & 0o077) | special_bits
    if not gid_ok:
        grp_bits = (mode >> 3) & 0o007
        mode = (mode & ~0o070) | ((grp_bits & other_bits) << 3)
    cur_access_acl = _read_posix_acl_xattr(dst_dir, "system.posix_acl_access")
    if cur_access_acl is not None:
        if not can_mutate_dst_attrs and _existing_posix_acl_satisfies_non_owner(cur_access_acl, dst_st.st_uid):
            cur_m = stat.S_IMODE(os.lstat(dst_dir).st_mode)
            if (cur_m & 0o7000) == special_bits:
                return
        _remove_posix_acl_xattr_if_any(dst_dir, "system.posix_acl_access")
    cur_m = stat.S_IMODE(os.lstat(dst_dir).st_mode)
    if cur_m != mode:
        os.chmod(dst_dir, mode)


def _copy_regular_file_via_open_fd(src_path: Path, dst_path: Path, *, freeze_inherited: bool = True) -> None:
    """Open `src_path` once without following final symlinks, stream its contents to `dst_path`, and copy timestamps
    plus security metadata directly from the open file descriptor (stripping setuid/setgid and privilege xattrs)."""
    if _is_reparse_or_symlink(src_path):
        raise PermissionError(f"Refusing to copy unverified symlink or reparse point directly: {src_path}")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    src_fd = os.open(str(src_path), flags)
    try:
        st = os.fstat(src_fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Expected regular file, got mode {oct(st.st_mode)} on {src_path}")
        with os.fdopen(src_fd, "rb", closefd=False) as src_f:
            with open(dst_path, "wb") as dst_f:
                shutil.copyfileobj(src_f, dst_f, length=16 * 1024 * 1024)
                dst_f.flush()
                os.fsync(dst_f.fileno())
        try:
            os.utime(dst_path, ns=(st.st_atime_ns, st.st_mtime_ns))
        except OSError:
            pass
        _copy_security_metadata_from_fd(src_fd, dst_path, ref_desc=src_path, freeze_inherited=freeze_inherited)
    finally:
        os.close(src_fd)


def _copy_tree_preserving_security(src_dir: Path, dst_dir: Path) -> None:
    """Copy an auxiliary directory tree while enforcing containment inside `real_root`, rejecting cycles, stripping
    setuid/setgid bits, and applying frozen directory DACLs/ACLs bottom-up after all children are written."""
    real_root = src_dir.resolve(strict=True)
    if not real_root.is_dir():
        raise ValueError(f"Auxiliary directory source is not a directory: {src_dir}")

    def _ensure_within_root(resolved_p: Path, orig_item: Path) -> None:
        if resolved_p != real_root and real_root not in resolved_p.parents:
            raise PermissionError(
                f"Refusing to copy link escaping auxiliary directory root ({real_root}): {orig_item} -> {resolved_p}"
            )

    def _walk_copy(cur_src: Path, cur_dst: Path, active_ancestors: frozenset[Path]) -> None:
        real_dir = cur_src.resolve(strict=True)
        _ensure_within_root(real_dir, cur_src)
        if real_dir in active_ancestors:
            raise ValueError(f"Directory symlink cycle detected while copying auxiliary tree: {cur_src}")
        next_ancestors = active_ancestors | {real_dir}
        cur_dst.mkdir(mode=0o700)

        entries = sorted(cur_src.iterdir(), key=lambda p: p.name)
        for item in entries:
            real_item = item.resolve(strict=True)
            _ensure_within_root(real_item, item)
            dst_item = cur_dst / item.name
            st_item = os.lstat(real_item)
            if stat.S_ISDIR(st_item.st_mode):
                _walk_copy(real_item, dst_item, next_ancestors)
            elif stat.S_ISREG(st_item.st_mode):
                _copy_regular_file_via_open_fd(real_item, dst_item, freeze_inherited=True)
            else:
                raise ValueError(f"Unsupported special file inside auxiliary directory: {item}")

        # Apply directory DACL / POSIX ACL bottom-up AFTER all child files and subdirectories are created:
        _sync_dir_traverse_metadata(real_dir, cur_dst, freeze_inherited=True)

    _walk_copy(real_root, dst_dir, frozenset())


def _propagate_posix_default_acl(ref_dir: Path, dst_dir: Path) -> None:
    """Copy `system.posix_acl_default` (if present on `ref_dir`) onto `dst_dir` while keeping `dst_dir` mode `0700`."""
    if os.name == "nt":
        return
    if _is_reparse_or_symlink(ref_dir) or _is_reparse_or_symlink(dst_dir):
        return
    def_acl = _read_posix_acl_xattr(ref_dir, "system.posix_acl_default")
    if def_acl is not None:
        if not hasattr(os, "setxattr"):
            raise PermissionError(f"Cannot propagate POSIX default ACL from {ref_dir} to {dst_dir}")
        try:
            os.setxattr(dst_dir, "system.posix_acl_default", def_acl, follow_symlinks=False)
        except OSError as exc:
            raise PermissionError(f"Cannot propagate POSIX default ACL onto {dst_dir}: {exc}") from exc


def _validate_out_dir_kind(out_dir: Path) -> None:
    if _is_reparse_or_symlink(out_dir):
        raise ValueError(f"--out-dir must not be a symlink or directory junction: {out_dir}")
    if out_dir.exists() and not out_dir.is_dir():
        raise ValueError(f"--out-dir must be a regular directory path: {out_dir}")


def _collect_legacy_retained_flat_files(out_dir: Path, model_prefix: str) -> set[str]:
    """Return converter-owned top-level filenames retained in `out_dir` from a pre-versioned flat checkpoint."""
    vroot = out_dir / ".vtq_versions"
    if not vroot.exists() or _is_reparse_or_symlink(vroot) or not vroot.is_dir():
        return set()
    mf_name = f"{model_prefix}.manifest.json"
    retained: set[str] = set()
    reg_p = vroot / ".legacy_flat_files.json"
    if not _is_reparse_or_symlink(reg_p) and reg_p.is_file():
        try:
            reg_obj = json.loads(_read_text_utf8_shared(reg_p))
            if isinstance(reg_obj, dict) and reg_obj.get("model") == model_prefix:
                reg_files = reg_obj.get("files")
                if isinstance(reg_files, list):
                    for fn in reg_files:
                        if isinstance(fn, str) and (
                            _is_valid_owned_shard_filename(fn, model_prefix) or fn in KNOWN_AUX_LINKS
                        ):
                            retained.add(fn)
        except Exception:
            pass
    try:
        for cand in vroot.iterdir():
            if not cand.name.startswith("v_legacy_") or _is_reparse_or_symlink(cand) or not cand.is_dir():
                continue
            mf_p = cand / mf_name
            if _is_reparse_or_symlink(mf_p) or not mf_p.is_file():
                continue
            mf = json.loads(_read_text_utf8_shared(mf_p))
            if not isinstance(mf, dict) or mf.get("model") != model_prefix:
                continue
            leg_list = mf.get("legacy_flat_files")
            if isinstance(leg_list, list):
                for fn in leg_list:
                    if isinstance(fn, str) and (
                        _is_valid_owned_shard_filename(fn, model_prefix) or fn in KNOWN_AUX_LINKS
                    ):
                        retained.add(fn)
    except Exception:
        pass
    return retained


def _verify_out_dir_ownership(
    out_dir: Path,
    model_prefix: str,
    planned_names: set[str],
    requested_links: dict[str, Path] | None = None,
) -> tuple[set[str], Path | None]:
    """Ensure `out_dir` contains no foreign/renamed checkpoint or colliding untracked files before publishing."""
    _validate_out_dir_kind(out_dir)
    if not out_dir.exists():
        return set(), None

    mf_name = f"{model_prefix}.manifest.json"
    for item in out_dir.iterdir():
        if item.name.endswith(".manifest.json") and item.name != mf_name:
            raise FileExistsError(
                f"Refusing to publish {model_prefix!r} into directory containing foreign manifest: {item}"
            )
        if item.name == ".vtq_current" and (_is_reparse_or_symlink(item) or item.exists()):
            raise FileExistsError(
                f"Refusing to overwrite unrecognized .vtq_current state in --out-dir: {item}"
            )

    mf_top = out_dir / mf_name
    vroot = out_dir / ".vtq_versions"
    if _is_reparse_or_symlink(vroot):
        raise FileExistsError(f"Refusing to follow symlinked or junction .vtq_versions entry: {vroot}")
    if vroot.exists() and not vroot.is_dir():
        raise FileExistsError(f"Refusing to use non-directory .vtq_versions entry: {vroot}")

    old_owned: set[str] = set()
    chk_dir: Path | None = None
    if mf_top.exists() or _is_reparse_or_symlink(mf_top):
        info = _read_checkpoint_manifest_info(out_dir, allow_renamed_dir=False)
        if info is None or info[0].get("model") != model_prefix:
            raise FileExistsError(
                f"Refusing to overwrite unrecognized or foreign manifest in --out-dir: {mf_top}"
            )
        mf, _, chk_dir = info
        if chk_dir == out_dir:
            raise FileExistsError(
                f"Refusing in-place conversion over legacy unversioned flat checkpoint in --out-dir: {out_dir}. "
                f"Publish into a new versioned --out-dir and launch serving via --exec-serving / --resolve-serving-path."
            )
        old_owned = _read_manifest_owned_entries(chk_dir, mf, model_prefix, requested_links)
    elif vroot.exists():
        existing_vers = [
            d for d in vroot.iterdir()
            if not d.name.startswith((".vtq_stage_", ".vtq_retiring_", ".vtq_tmp_", ".legacy_flat_files.json"))
        ]
        if existing_vers:
            recovered_candidates: list[tuple[float, set[str], Path]] = []
            for d in existing_vers:
                if _is_reparse_or_symlink(d) or not d.is_dir():
                    raise FileExistsError(
                        f"Refusing to publish {model_prefix!r} into unrecognized versioned --out-dir: {out_dir}"
                    )
                minfo_d = _read_manifest_file(d / mf_name, expected_model=model_prefix)
                if minfo_d is None:
                    raise FileExistsError(
                        f"Refusing to publish {model_prefix!r} into renamed or orphaned versioned --out-dir: {out_dir}"
                    )
                mf_d, _, _ = minfo_d
                owned_d = _read_manifest_owned_entries(d, mf_d, model_prefix, requested_links)
                present_d = {p.name for p in d.iterdir()}
                if not present_d.issubset(owned_d | {".reader.lock"}):
                    raise FileExistsError(
                        f"Refusing to publish {model_prefix!r} into versioned --out-dir with untracked files: {d}"
                    )
                recovered_candidates.append((d.stat().st_mtime, owned_d, d))
            recovered_candidates.sort(key=lambda x: x[0], reverse=True)
            _, old_owned, chk_dir = recovered_candidates[0]

    allowed_top = old_owned | _collect_legacy_retained_flat_files(out_dir, model_prefix)
    for item in out_dir.iterdir():
        if _is_valid_owned_shard_filename(item.name, model_prefix) and item.name not in allowed_top:
            raise FileExistsError(
                f"Refusing to publish {model_prefix!r} into --out-dir containing existing flat GGUF shard: {item}. "
                f"Publish into a new versioned --out-dir and launch serving via --exec-serving / --resolve-serving-path."
            )
    for fn in sorted(planned_names):
        existing_top = out_dir / fn
        if (existing_top.exists() or _is_reparse_or_symlink(existing_top)) and fn not in allowed_top:
            raise FileExistsError(
                f"Refusing to overwrite untracked existing file in --out-dir: {existing_top}"
            )

    return old_owned, chk_dir


_INPROC_PUBLISH_LOCKS_MU = threading.Lock()
_INPROC_PUBLISH_LOCKS: dict[str, threading.Lock] = {}


@contextlib.contextmanager
def _acquire_publish_lock(out_dir: Path):
    """Acquire the single fixed exclusive lock `out_dir / '.vtq.lock'` across threads and processes."""
    _validate_out_dir_kind(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    key = str(out_dir.resolve())
    with _INPROC_PUBLISH_LOCKS_MU:
        t_lock = _INPROC_PUBLISH_LOCKS.get(key)
        if t_lock is None:
            t_lock = threading.Lock()
            _INPROC_PUBLISH_LOCKS[key] = t_lock

    lock_path = out_dir / ".vtq.lock"
    fd: int | None = None
    with t_lock:
        try:
            if _is_reparse_or_symlink(lock_path):
                raise ValueError(f"Refusing to follow symlinked or reparse-point lock file: {lock_path}")
            if os.name == "nt":
                fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o666)
                os.lseek(fd, 0, os.SEEK_SET)
                while True:
                    try:
                        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                        break
                    except OSError as lock_err:
                        if lock_err.errno not in (errno.EACCES, errno.EDEADLK):
                            raise
                        time.sleep(0.02)
                        os.lseek(fd, 0, os.SEEK_SET)
            else:
                nofollow = getattr(os, "O_NOFOLLOW", 0)
                if lock_path.is_symlink():
                    raise ValueError(f"Refusing to follow symlinked lock file: {lock_path}")
                # Open `O_RDWR` so `flock(LOCK_EX)` also succeeds on Linux NFS mounts using server-side NLM/NFSv4 locks:
                try:
                    fd = os.open(str(lock_path), os.O_RDWR | nofollow)
                except FileNotFoundError:
                    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR | nofollow, 0o666)
                    if hasattr(os, "fchmod") and _read_posix_acl_xattr_fd(fd, "system.posix_acl_access") is None:
                        try:
                            dir_m = stat.S_IMODE(os.lstat(out_dir).st_mode)
                            cur_m = stat.S_IMODE(os.fstat(fd).st_mode)
                            need_rw = (
                                0o600
                                | (0o060 if (dir_m & 0o020) else 0)
                                | (0o006 if ((dir_m & 0o002) and not (dir_m & stat.S_ISVTX)) else 0)
                            )
                            if (cur_m | need_rw) != cur_m:
                                os.fchmod(fd, cur_m | need_rw)
                        except OSError:
                            pass
                fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            if fd is not None:
                try:
                    if os.name == "nt":
                        os.lseek(fd, 0, os.SEEK_SET)
                        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                    else:
                        fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
                try:
                    os.close(fd)
                except OSError:
                    pass


def _file_security_signature(fp: Path) -> tuple:
    """Return an equality-comparable security signature `(uid, gid, mode, acl_or_sddl)` for a regular file."""
    st = os.lstat(fp)
    mode = stat.S_IMODE(st.st_mode) & 0o0777
    if os.name != "nt":
        acl = _read_posix_acl_xattr(fp, "system.posix_acl_access")
        return ("posix", st.st_uid, st.st_gid, mode, acl)
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    get_sec = advapi32.GetNamedSecurityInfoW
    get_sec.argtypes = [
        _wintypes.LPWSTR, ctypes.c_int, _wintypes.DWORD,
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    get_sec.restype = _wintypes.DWORD
    sd_to_sddl = advapi32.ConvertSecurityDescriptorToStringSecurityDescriptorW
    sd_to_sddl.argtypes = [
        ctypes.c_void_p, _wintypes.DWORD, _wintypes.DWORD,
        ctypes.POINTER(_wintypes.LPWSTR), ctypes.POINTER(_wintypes.ULONG),
    ]
    sd_to_sddl.restype = _wintypes.BOOL
    local_free = kernel32.LocalFree
    local_free.argtypes = [ctypes.c_void_p]
    local_free.restype = ctypes.c_void_p

    sec_info = 0x00000001 | 0x00000002 | 0x00000004  # OWNER | GROUP | DACL
    p_sd = ctypes.c_void_p()
    p_str = _wintypes.LPWSTR()
    rc = get_sec(str(fp), 1, sec_info, None, None, None, None, ctypes.byref(p_sd))
    if rc != 0:
        return ("nt_mode_only", mode)
    try:
        if not sd_to_sddl(p_sd, 1, sec_info, ctypes.byref(p_str), None):
            return ("nt_mode_only", mode)
        return ("nt", p_str.value, mode)
    finally:
        if p_str.value:
            local_free(ctypes.cast(p_str, ctypes.c_void_p))
        if p_sd.value:
            local_free(p_sd)


def _extract_gguf_shard_tensor_names(shard_p: Path, mf_obj: dict | None = None) -> set[str] | None:
    """Return the set of GGUF tensor names contained in `shard_p` (from GGUF header or manifest `tensor_names`), or None."""
    if mf_obj is not None and isinstance(mf_obj.get("shards"), list):
        for sh_e in mf_obj["shards"]:
            if isinstance(sh_e, dict) and Path(str(sh_e.get("file", ""))).name == shard_p.name:
                tn = sh_e.get("tensor_names")
                if isinstance(tn, list) and all(isinstance(x, str) for x in tn):
                    return set(tn)
    try:
        _, _, ts, _, _ = parse_gguf(str(shard_p))
        return {str(t["name"]) for t in ts}
    except Exception:
        return None


def _apply_prior_permissions_to_stage(
    stage_dir: Path,
    prior_dir: Path | None,
    old_owned: set[str],
    new_names: set[str],
    manifest_name: str,
    exclude_template_files: set[str] | None = None,
) -> None:
    """On republish, preserve prior core shard and manifest permissions/ACLs; never copy PLE permissions onto core shards,
    and refuse merging or moving tensors across prior core shards that carry distinct security principals/ACLs."""
    if prior_dir is None or not prior_dir.is_dir() or _is_reparse_or_symlink(prior_dir):
        return
    excluded = exclude_template_files or set()
    prior_mf = prior_dir / manifest_name
    has_prior_mf = (manifest_name in old_owned and not _is_reparse_or_symlink(prior_mf) and prior_mf.is_file())
    stage_mf = stage_dir / manifest_name
    new_mf_obj: dict | None = None
    if not _is_reparse_or_symlink(stage_mf) and stage_mf.is_file():
        try:
            parsed_nmf = json.loads(_read_text_utf8_shared(stage_mf))
            if isinstance(parsed_nmf, dict):
                new_mf_obj = parsed_nmf
        except Exception:
            new_mf_obj = None

    pmf_obj: dict | None = None
    prior_ple_names: set[str] = set()
    prior_core_names_decl: set[str] = set()
    if has_prior_mf:
        try:
            parsed_pmf = json.loads(_read_text_utf8_shared(prior_mf))
            if isinstance(parsed_pmf, dict):
                pmf_obj = parsed_pmf
                if isinstance(pmf_obj.get("shards"), list):
                    for sh_e in pmf_obj["shards"]:
                        if not isinstance(sh_e, dict) or not isinstance(sh_e.get("file"), str):
                            continue
                        bn = Path(sh_e["file"]).name
                        if bool(sh_e.get("shared_ple")) or bool(sh_e.get("symlink")) or sh_e.get("role") == "ple":
                            prior_ple_names.add(bn)
                        else:
                            prior_core_names_decl.add(bn)
        except Exception:
            pmf_obj = None

    prior_core_files: dict[str, Path] = {}
    for fn in sorted(old_owned):
        if fn in prior_ple_names or not fn.endswith(".gguf"):
            continue
        if prior_core_names_decl and fn not in prior_core_names_decl:
            continue
        cand = prior_dir / fn
        if not _is_reparse_or_symlink(cand) and cand.is_file():
            prior_core_files[fn] = cand

    prior_sigs: dict[str, tuple] = {fn: _file_security_signature(cp) for fn, cp in prior_core_files.items()}
    unique_sigs = set(prior_sigs.values())
    uniform_template: Path | None = next(iter(prior_core_files.values()), None) if len(unique_sigs) == 1 else None

    prior_core_tensors: dict[str, set[str] | None] = {}
    if len(unique_sigs) > 1:
        for fn, cp in prior_core_files.items():
            prior_core_tensors[fn] = _extract_gguf_shard_tensor_names(cp, pmf_obj)

    new_core_names = {fn for fn in new_names if fn.endswith(".gguf") and fn not in excluded}
    same_core_partition = (new_core_names == set(prior_core_files.keys()))

    for fn in sorted(new_names):
        if fn in excluded:
            continue
        staged_p = stage_dir / fn
        if _is_reparse_or_symlink(staged_p) or not staged_p.is_file():
            continue
        if fn.endswith(".gguf"):
            if uniform_template is not None:
                src_tpl = prior_core_files[fn] if (same_core_partition and fn in prior_core_files) else uniform_template
                _copy_security_metadata(src_tpl, staged_p)
            elif len(unique_sigs) > 1:
                new_ts = _extract_gguf_shard_tensor_names(staged_p, new_mf_obj)
                if new_ts is not None and all(ots is not None for ots in prior_core_tensors.values()):
                    donors = [
                        ofn for ofn, ots in prior_core_tensors.items()
                        if ots is not None and bool(ots & new_ts)
                    ]
                    if not donors or not new_ts.issubset(set().union(*(prior_core_tensors[d] for d in donors))):  # type: ignore[arg-type]
                        donors = list(prior_core_files.keys())
                else:
                    donors = [fn] if (same_core_partition and fn in prior_core_files) else list(prior_core_files.keys())
                donor_sigs = {prior_sigs[d] for d in donors}
                if len(donor_sigs) != 1:
                    raise PermissionError(
                        f"Refusing to merge or move core tensors across prior shards with distinct security "
                        f"principals/ACLs ({donors}) into {fn}; publish into a fresh --out-dir with explicit permissions"
                    )
                _copy_security_metadata(prior_core_files[donors[0]], staged_p)
        elif fn == ".reader.lock":
            if uniform_template is not None:
                _copy_security_metadata(uniform_template, staged_p)
            elif has_prior_mf:
                _copy_security_metadata(prior_mf, staged_p)
        elif fn == manifest_name and has_prior_mf:
            _copy_security_metadata(prior_mf, staged_p)


def _restore_win32_owner_dacl_for_cleanup(fp: Path) -> None:
    """As NTFS object owner (`WRITE_DAC`), restore owner Full Control on a non-symlink converter-owned copy so read-only
    or `(RX)`-only copied artifacts can be cleanly deleted during version retirement."""
    if os.name != "nt" or _is_reparse_or_symlink(fp):
        return
    _set_win32_owner_only_dacl(fp)


def _make_bounded_rmtree_onerror(cleanup_root: Path):
    """Build a `shutil.rmtree` `onerror` callback that NEVER modifies DACLs or permissions outside `cleanup_root`."""
    root_abs = Path(os.path.abspath(str(cleanup_root)))

    def _onerror(func, failed_path: str, _exc_info) -> None:
        fp = Path(failed_path)
        fp_abs = Path(os.path.abspath(failed_path))
        if fp_abs != root_abs and root_abs not in fp_abs.parents:
            raise PermissionError(f"Refusing to modify path outside cleanup root ({root_abs}): {fp}")
        if _is_reparse_or_symlink(fp):
            raise PermissionError(f"Refusing to chmod symlink or reparse point during cleanup: {fp}")
        mode = stat.S_IWRITE | stat.S_IREAD | (stat.S_IEXEC if os.path.isdir(failed_path) else 0)
        try:
            os.chmod(failed_path, mode)
        except PermissionError:
            _restore_win32_owner_dacl_for_cleanup(fp)
            os.chmod(failed_path, mode)
        try:
            func(failed_path)
            return
        except PermissionError:
            _restore_win32_owner_dacl_for_cleanup(fp)
            # Only restore parent DACL when `fp_abs.parent` is STILL strictly inside or equal to `root_abs`
            # (NEVER touch `out_dir.parent` or `.vtq_versions` above `root_abs`!):
            if fp_abs != root_abs and (fp_abs.parent == root_abs or root_abs in fp_abs.parent.parents):
                if fp.parent.is_dir() and not _is_reparse_or_symlink(fp.parent):
                    _restore_win32_owner_dacl_for_cleanup(fp.parent)
            os.chmod(failed_path, mode)
            for attempt in range(5 if (os.name == "nt" and fp_abs == root_abs) else 1):
                try:
                    func(failed_path)
                    return
                except PermissionError:
                    if attempt + 1 >= (5 if (os.name == "nt" and fp_abs == root_abs) else 1):
                        raise
                    time.sleep(0.02 * (attempt + 1))

    return _onerror


def _unlink_owned_regular_or_link(fp: Path) -> None:
    if _is_reparse_or_symlink(fp):
        if os.name == "nt" and hasattr(fp, "is_junction") and fp.is_junction():
            os.rmdir(fp)
        else:
            fp.unlink()
        return
    try:
        fp.unlink()
    except PermissionError:
        try:
            os.chmod(fp, stat.S_IWRITE | stat.S_IREAD)
        except PermissionError:
            _restore_win32_owner_dacl_for_cleanup(fp)
            os.chmod(fp, stat.S_IWRITE | stat.S_IREAD)
        try:
            fp.unlink()
        except PermissionError:
            _restore_win32_owner_dacl_for_cleanup(fp)
            os.chmod(fp, stat.S_IWRITE | stat.S_IREAD)
            fp.unlink()


def _remove_owned_version_entry(fp: Path) -> None:
    if _is_reparse_or_symlink(fp) or fp.is_file():
        _unlink_owned_regular_or_link(fp)
    elif fp.is_dir() and fp.name in KNOWN_AUX_LINKS:
        shutil.rmtree(fp, onerror=_make_bounded_rmtree_onerror(fp))


def _resolve_symlink_lexical_target(link_path: Path) -> Path:
    raw_target = os.readlink(link_path)
    tp = Path(raw_target)
    if tp.is_absolute():
        return Path(os.path.normpath(str(tp)))
    return Path(os.path.normpath(str(link_path.parent / tp)))


def _delete_retired_dir_contents(retiring_dir: Path, non_meta_names: list[str], manifest_name: str) -> bool:
    if _is_reparse_or_symlink(retiring_dir):
        return False
    all_removed = True
    for fname in non_meta_names:
        target_fp = retiring_dir / fname
        if not (target_fp.exists() or _is_reparse_or_symlink(target_fp)):
            continue
        try:
            _remove_owned_version_entry(target_fp)
        except OSError:
            all_removed = False
    if not all_removed:
        return False
    for meta_fn in (manifest_name, ".reader.lock"):
        meta_fp = retiring_dir / meta_fn
        if meta_fp.exists() or _is_reparse_or_symlink(meta_fp):
            try:
                _unlink_owned_regular_or_link(meta_fp)
            except OSError:
                return False
    try:
        os.rmdir(retiring_dir)
    except OSError:
        return False
    return True


def _try_retire_and_delete_version(
    vroot: Path,
    cand: Path,
    entries: set[str],
    manifest_name: str,
) -> bool:
    """Atomically retire `cand` inside `.vtq_versions` while holding `.reader.lock` exclusively.

    Deletes `manifest_name` and `.reader.lock` ONLY after all shard/aux entries are removed so any interrupted cleanup
    remains identifiable and retryable on subsequent runs.
    """
    if _is_reparse_or_symlink(vroot) or _is_reparse_or_symlink(cand) or not cand.is_dir():
        return False
    allowed_names = set(entries) | {".reader.lock"}
    try:
        present_names = {p.name for p in cand.iterdir()}
    except OSError:
        return False
    if not present_names.issubset(allowed_names):
        return False

    already_retiring = cand.name.startswith(".vtq_retiring_")
    retiring_dir = cand if already_retiring else (vroot / f".vtq_retiring_{cand.name}_{uuid.uuid4().hex[:6]}")
    non_meta_names = sorted(fn for fn in present_names if fn not in (manifest_name, ".reader.lock"))

    if os.name == "nt":
        if not already_retiring:
            try:
                if _is_reparse_or_symlink(cand):
                    return False
                os.rename(cand, retiring_dir)
            except OSError:
                return False
        return _delete_retired_dir_contents(retiring_dir, non_meta_names, manifest_name)

    lease_path = cand / ".reader.lock"
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    fd: int | None = None
    try:
        if _is_reparse_or_symlink(lease_path):
            return False
        try:
            fd = os.open(str(lease_path), os.O_RDWR | nofollow)
        except PermissionError:
            fd = os.open(str(lease_path), os.O_RDONLY | nofollow)
        except FileNotFoundError:
            fd = os.open(str(lease_path), os.O_CREAT | os.O_RDWR | nofollow, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False

        if not already_retiring:
            if _is_reparse_or_symlink(cand):
                return False
            try:
                os.rename(cand, retiring_dir)
            except OSError:
                return False
        return _delete_retired_dir_contents(retiring_dir, non_meta_names, manifest_name)
    except OSError:
        return False
    finally:
        if fd is not None:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                os.close(fd)
            except OSError:
                pass


def _prune_retired_versions(
    out_dir: Path,
    model_prefix: str,
    active_ver_dir: Path,
    keep_versions: int,
    skip_legacy_prune: bool = False,
) -> None:
    """Best-effort cleanup of retired converter-owned versions older than `keep_versions` with no active readers."""
    if keep_versions <= 0:
        return
    vroot = out_dir / ".vtq_versions"
    if not vroot.is_dir() or _is_reparse_or_symlink(vroot):
        return
    mf_name = f"{model_prefix}.manifest.json"
    owned_vers: list[tuple[tuple[int, int, str], Path, set[str]]] = []
    pending_retiring: list[tuple[Path, set[str]]] = []
    for cand in vroot.iterdir():
        if _is_reparse_or_symlink(cand) or not cand.is_dir() or cand.name.startswith((".vtq_stage_", ".vtq_tmp_")):
            continue
        mf_p = cand / mf_name
        if _is_reparse_or_symlink(mf_p) or not mf_p.is_file():
            continue
        try:
            mf = json.loads(_read_text_utf8_shared(mf_p))
            if (
                not isinstance(mf, dict)
                or mf.get("model") != model_prefix
                or not str(mf.get("format", "")).startswith("VTQ ")
                or not isinstance(mf.get("shards"), list)
            ):
                continue
            entries = _read_manifest_owned_entries(cand, mf, model_prefix, None)
            if cand.name.startswith(".vtq_retiring_"):
                pending_retiring.append((cand, entries))
            else:
                gen_rank = 0 if cand.name.startswith("v_legacy_") else 1
                owned_vers.append(((gen_rank, cand.stat().st_mtime_ns, cand.name), cand, entries))
        except Exception:
            continue

    for r_cand, r_entries in pending_retiring:
        _try_retire_and_delete_version(vroot, r_cand, r_entries, mf_name)

    # Reserve the active version's retention slot first, and rank `v_legacy_*` older than all versioned `v_*` publishes:
    owned_vers.sort(key=lambda x: x[0], reverse=True)
    kept = 1 if any(cand == active_ver_dir for _, cand, _ in owned_vers) else 0
    for _, cand, entries in owned_vers:
        if cand == active_ver_dir:
            continue
        if kept < keep_versions:
            kept += 1
            continue
        if skip_legacy_prune and cand.name.startswith("v_legacy_"):
            continue
        _try_retire_and_delete_version(vroot, cand, entries, mf_name)


def _build_root_pointer_manifest_bytes(ver_mf_path: Path, ver_id: str) -> bytes:
    """Rewrite root active-pointer manifest `shards[].file` to `.vtq_versions/<ver_id>/<basename>`."""
    mf_obj = json.loads(_read_text_utf8_shared(ver_mf_path))
    if isinstance(mf_obj, dict) and isinstance(mf_obj.get("shards"), list):
        root_shards = []
        for sh in mf_obj["shards"]:
            if isinstance(sh, dict) and isinstance(sh.get("file"), str):
                sh_copy = dict(sh)
                bn = Path(sh["file"]).name
                sh_copy["file"] = f".vtq_versions/{ver_id}/{bn}"
                root_shards.append(sh_copy)
            else:
                root_shards.append(sh)
        mf_obj["shards"] = root_shards
    return json.dumps(mf_obj, indent=2).encode("utf-8")


def _win32_try_posix_replace(src: Path, dst: Path) -> bool:
    """Attempt atomic POSIX-semantics rename on Windows 10+ NTFS (`FILE_RENAME_FLAG_POSIX_SEMANTICS`), which replaces
    `dst` immediately even while concurrent readers hold `dst` open with `FILE_SHARE_DELETE`."""
    if os.name != "nt":
        return False
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    if not hasattr(kernel32, "SetFileInformationByHandle"):
        return False

    create_file = kernel32.CreateFileW
    create_file.argtypes = [
        _wintypes.LPCWSTR, _wintypes.DWORD, _wintypes.DWORD,
        ctypes.c_void_p, _wintypes.DWORD, _wintypes.DWORD, _wintypes.HANDLE,
    ]
    create_file.restype = _wintypes.HANDLE
    set_info = kernel32.SetFileInformationByHandle
    set_info.argtypes = [_wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, _wintypes.DWORD]
    set_info.restype = _wintypes.BOOL
    close_handle = kernel32.CloseHandle
    close_handle.argtypes = [_wintypes.HANDLE]
    close_handle.restype = _wintypes.BOOL

    delete_sync = 0x00010000 | 0x00100000  # DELETE | SYNCHRONIZE
    share_rwd = 0x00000001 | 0x00000002 | 0x00000004
    open_existing = 3
    open_reparse = 0x00200000
    invalid_handle = ctypes.c_void_p(-1).value
    file_rename_info_ex = 22
    rename_flags = 0x00000001 | 0x00000002  # FILE_RENAME_FLAG_REPLACE_IF_EXISTS | FILE_RENAME_FLAG_POSIX_SEMANTICS

    dst_abs = os.path.abspath(str(dst))
    dst_utf16 = dst_abs.encode("utf-16-le")
    n_bytes = len(dst_utf16)

    class _FileRenameInfoEx(ctypes.Structure):
        _fields_ = [
            ("Flags", _wintypes.DWORD),
            ("RootDirectory", _wintypes.HANDLE),
            ("FileNameLength", _wintypes.DWORD),
            ("FileName", ctypes.c_ubyte * (n_bytes + 2)),
        ]

    h_src = create_file(str(src), delete_sync, share_rwd, None, open_existing, open_reparse, None)
    h_val = ctypes.cast(h_src, ctypes.c_void_p).value
    if h_val is None or h_val == invalid_handle:
        return False
    try:
        info = _FileRenameInfoEx()
        info.Flags = rename_flags
        info.RootDirectory = None
        info.FileNameLength = n_bytes
        ctypes.memmove(ctypes.addressof(info) + _FileRenameInfoEx.FileName.offset, dst_utf16, n_bytes)
        return bool(set_info(h_src, file_rename_info_ex, ctypes.byref(info), ctypes.sizeof(info)))
    finally:
        close_handle(h_src)


def _replace_file_with_win_retry(src: Path, dst: Path) -> None:
    """Atomically replace `dst` with `src` (using NTFS POSIX rename when supported and retrying transient sharing locks)."""
    max_attempts = 20 if os.name == "nt" else 1
    for attempt in range(max_attempts):
        if os.name == "nt" and _win32_try_posix_replace(src, dst):
            return
        try:
            os.replace(src, dst)
            return
        except PermissionError as exc:
            winerr = getattr(exc, "winerror", None)
            if os.name == "nt" and winerr in (5, 32) and attempt + 1 < max_attempts:
                time.sleep(min(0.05, 0.005 * (attempt + 1)))
                continue
            raise


def _atomic_write_bytes_to_target(
    vroot: Path,
    ref_dir: Path,
    payload: bytes,
    ref_sec_file: Path | None,
    dst_path: Path,
    switched_out: list[bool] | None = None,
) -> None:
    """Write `payload` into an exclusively created (`O_CREAT|O_EXCL`) file inside a private `0700`/protected-DACL
    directory under `vroot`, apply `ref_sec_file` security metadata, and atomically replace `dst_path`."""
    tmp_box = Path(tempfile.mkdtemp(prefix=".vtq_tmp_", dir=str(vroot)))
    tmp_file = tmp_box / "payload.tmp"
    try:
        _restrict_stage_dir_permissions(tmp_box, ref_dir=ref_dir)
        flags = (
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_BINARY", 0)
            | getattr(os, "O_NOFOLLOW", 0)
        )
        fd = os.open(str(tmp_file), flags, 0o600)
        try:
            mv = memoryview(payload)
            off = 0
            while off < len(mv):
                off += os.write(fd, mv[off:])
            os.fsync(fd)
        finally:
            os.close(fd)
        if ref_sec_file is not None and not _is_reparse_or_symlink(ref_sec_file) and ref_sec_file.is_file():
            _copy_security_metadata(ref_sec_file, tmp_file)
        _replace_file_with_win_retry(tmp_file, dst_path)
        if switched_out is not None:
            switched_out[0] = True
    finally:
        try:
            if tmp_file.exists() or _is_reparse_or_symlink(tmp_file):
                _unlink_owned_regular_or_link(tmp_file)
        except OSError:
            pass
        try:
            os.rmdir(tmp_box)
        except OSError:
            pass


def _root_manifest_may_reference_version(root_mf: Path, ver_id: str, switched_flag: bool) -> bool:
    """Return True if `root_mf` already points to `ver_id` or cannot be proven to point elsewhere."""
    if switched_flag:
        return True
    try:
        if not root_mf.exists() and not _is_reparse_or_symlink(root_mf):
            return False
        mf_cur = json.loads(_read_text_utf8_shared(root_mf))
        if not isinstance(mf_cur, dict):
            return True
        if mf_cur.get("version_id") == ver_id or mf_cur.get("version_dir") == f".vtq_versions/{ver_id}":
            return True
        return False
    except BaseException:
        return True


def _ensure_posix_reader_lock_readable(lock_file: Path, dir_ref: Path) -> None:
    """Ensure `.reader.lock` is readable by any principal granted traverse permission on `dir_ref` (and writable by group deployers)."""
    if os.name == "nt" or _is_reparse_or_symlink(lock_file) or not lock_file.is_file():
        return
    if _read_posix_acl_xattr(lock_file, "system.posix_acl_access") is not None:
        return
    dir_m = stat.S_IMODE(os.lstat(dir_ref).st_mode)
    cur_m = stat.S_IMODE(os.lstat(lock_file).st_mode)
    need_r = (
        0o600
        | (0o040 if (dir_m & 0o010) else 0)
        | (0o020 if (dir_m & 0o020) else 0)
        | (0o004 if (dir_m & 0o001) else 0)
    )
    if (cur_m | need_r) != cur_m:
        os.chmod(lock_file, cur_m | need_r)


def _ensure_out_dir_owner_can_read_stage(
    out_dir: Path,
    stage_dir: Path,
    new_names: set[str],
    exclude_template_files: set[str] | None = None,
    *,
    is_republish: bool = False,
) -> None:
    """Ensure converter-generated files in `stage_dir` remain readable by `out_dir`'s owner on POSIX without overwriting
    ownership or group permissions restored from a prior published checkpoint."""
    if os.name == "nt" or _is_reparse_or_symlink(out_dir) or not out_dir.is_dir():
        return
    out_st = os.lstat(out_dir)
    out_imode = stat.S_IMODE(out_st.st_mode)
    if (out_imode & 0o500) != 0o500:
        return
    excluded = exclude_template_files or set()
    for fn in sorted(new_names):
        if fn in excluded:
            continue
        staged_p = stage_dir / fn
        if _is_reparse_or_symlink(staged_p) or not staged_p.is_file():
            continue
        p_st = os.lstat(staged_p)
        uid_ok = (p_st.st_uid == out_st.st_uid)
        if uid_ok:
            continue
        if not is_republish and hasattr(os, "chown"):
            target_gid = out_st.st_gid if (out_imode & stat.S_ISGID) else p_st.st_gid
            try:
                os.chown(staged_p, out_st.st_uid, target_gid if (out_imode & stat.S_ISGID) else out_st.st_gid)
                uid_ok = True
            except OSError:
                pass
        if not uid_ok:
            p_cur_st = os.lstat(staged_p)
            p_mode = stat.S_IMODE(p_cur_st.st_mode) & 0o0777
            ref_acl = _read_posix_acl_xattr(staged_p, "system.posix_acl_access")
            already_has_owner_acl = False
            if ref_acl is not None and len(ref_acl) >= 4 and ((len(ref_acl) - 4) % 8) == 0:
                if struct.unpack_from("<I", ref_acl, 0)[0] == 2:
                    acl_mask_bits: int | None = None
                    acl_user_bits: int | None = None
                    for off in range(4, len(ref_acl), 8):
                        tag, perm, eid = struct.unpack_from("<HHI", ref_acl, off)
                        if tag == 0x02 and int(eid) == out_st.st_uid:
                            acl_user_bits = int(perm) & 0o7
                        elif tag == 0x10:
                            acl_mask_bits = int(perm) & 0o7
                    if acl_user_bits is not None:
                        eff_u = acl_user_bits & (acl_mask_bits if acl_mask_bits is not None else 0o7)
                        already_has_owner_acl = bool(eff_u & 0o4)
            if not already_has_owner_acl and (p_mode & 0o004) == 0 and hasattr(os, "setxattr"):
                acl_blob = _build_posix_acl_for_ownership_change(
                    ref_acl=ref_acl,
                    mode=p_mode,
                    src_uid=out_st.st_uid,
                    add_former_owner=True,
                    gid_ok=True,
                    former_perm=0o4,
                )
                try:
                    os.setxattr(staged_p, "system.posix_acl_access", acl_blob, follow_symlinks=False)
                except OSError as exc:
                    grp_r = (p_mode & 0o040) if (p_cur_st.st_gid == out_st.st_gid) else 0
                    if not (exc.errno in (errno.EOPNOTSUPP, errno.ENOTSUP) and grp_r != 0):
                        raise PermissionError(
                            f"Cannot grant directory owner {out_st.st_uid} read access on {staged_p}: {exc}"
                        ) from exc


def _fsync_regular_file(fp: Path) -> None:
    """Flush `fp` data and metadata to durable storage."""
    if _is_reparse_or_symlink(fp):
        return
    if os.name == "nt":
        try:
            fd = os.open(str(fp), os.O_RDWR | getattr(os, "O_BINARY", 0))
        except PermissionError:
            return
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        return
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(fp), flags)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_dir_if_supported(dir_p: Path) -> None:
    """Flush directory entries of `dir_p` to durable storage on POSIX filesystems."""
    if os.name == "nt":
        return
    if _is_reparse_or_symlink(dir_p):
        raise PermissionError(f"Refusing to fsync symlink or reparse-point directory: {dir_p}")
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    dfd = os.open(str(dir_p), flags)
    try:
        os.fsync(dfd)
    except OSError as exc:
        if exc.errno not in (errno.EINVAL, errno.EBADF, errno.EROFS, errno.ENOTSUP, errno.EOPNOTSUPP):
            raise
    finally:
        os.close(dfd)


def _fsync_tree_durable(root_dir: Path) -> None:
    """Recursively fsync all regular files and directories inside `root_dir` before atomic rename/pointer switch."""
    if _is_reparse_or_symlink(root_dir) or not root_dir.is_dir():
        raise ValueError(f"Expected real directory for fsync barrier: {root_dir}")
    for entry in sorted(root_dir.iterdir(), key=lambda p: p.name):
        if _is_reparse_or_symlink(entry):
            continue
        st = os.lstat(entry)
        if stat.S_ISDIR(st.st_mode):
            _fsync_tree_durable(entry)
        elif stat.S_ISREG(st.st_mode):
            _fsync_regular_file(entry)
    _fsync_dir_if_supported(root_dir)


def _publish_staged_files(
    stage_dir: Path,
    out_dir: Path,
    model_prefix: str,
    manifest_name: str,
    ver_id: str,
    requested_links: dict[str, Path],
    preserve_stage_state: dict[str, bool],
    keep_versions: int = 2,
    exclude_template_files: set[str] | None = None,
) -> Path:
    """Publish staged files into `out_dir/.vtq_versions/<ver_id>` and atomically update `out_dir/<model>.manifest.json`."""
    with _acquire_publish_lock(out_dir):
        lease_stage = stage_dir / ".reader.lock"
        if _is_reparse_or_symlink(lease_stage):
            raise ValueError(f"Refusing to publish staged symlinked .reader.lock: {lease_stage}")
        if not lease_stage.exists():
            lease_stage.write_bytes(b"")

        staged_entries = [p.name for p in stage_dir.iterdir()]
        new_names = set(staged_entries)
        if manifest_name not in new_names:
            raise ValueError(f"Staged directory is missing manifest {manifest_name}")
        planned_public_names = {n for n in new_names if n != ".reader.lock"}
        old_owned, prior_dir = _verify_out_dir_ownership(out_dir, model_prefix, planned_public_names, requested_links)

        vroot = out_dir / ".vtq_versions"
        if _is_reparse_or_symlink(vroot):
            raise FileExistsError(f"Refusing to follow symlinked or junction .vtq_versions entry: {vroot}")
        vroot.mkdir(exist_ok=True)

        # Apply prior file modes & DACLs (republish only) BEFORE opening `stage_dir` traversal permissions:
        _apply_prior_permissions_to_stage(
            stage_dir,
            prior_dir,
            old_owned,
            new_names,
            manifest_name,
            exclude_template_files=exclude_template_files,
        )
        _ensure_out_dir_owner_can_read_stage(
            out_dir,
            stage_dir,
            new_names,
            exclude_template_files=exclude_template_files,
            is_republish=(prior_dir is not None),
        )
        _sync_dir_traverse_metadata(out_dir, vroot, preserve_owner_write=True)
        _sync_dir_traverse_metadata(out_dir, stage_dir)
        _ensure_posix_reader_lock_readable(lease_stage, stage_dir)

        # Durability barrier 1: sync all new shards, version manifest, `.reader.lock`, and `stage_dir` before publishing:
        _fsync_tree_durable(stage_dir)

        new_ver_dir = vroot / ver_id
        os.replace(stage_dir, new_ver_dir)

        preserve_stage_state["keep"] = True
        root_switched = [False]
        try:
            # Durability barrier 2: persist `.vtq_versions/<ver_id>` directory rename before switching active pointer:
            _fsync_dir_if_supported(vroot)
            mf_bytes = _build_root_pointer_manifest_bytes(new_ver_dir / manifest_name, ver_id)
            ref_mf = (
                (out_dir / manifest_name)
                if ((out_dir / manifest_name).is_file() and not _is_reparse_or_symlink(out_dir / manifest_name))
                else (new_ver_dir / manifest_name)
            )
            _atomic_write_bytes_to_target(
                vroot, out_dir, mf_bytes, ref_mf, out_dir / manifest_name, switched_out=root_switched
            )
        except BaseException:
            if _root_manifest_may_reference_version(out_dir / manifest_name, ver_id, root_switched[0]):
                raise
            rollback_failed = False
            for fn in sorted(fn_i for fn_i in new_names if fn_i not in (manifest_name, ".reader.lock")):
                try:
                    _remove_owned_version_entry(new_ver_dir / fn)
                except BaseException:
                    rollback_failed = True
            if not rollback_failed:
                for meta_fn in (manifest_name, ".reader.lock"):
                    meta_p = new_ver_dir / meta_fn
                    if meta_p.exists() or _is_reparse_or_symlink(meta_p):
                        try:
                            _remove_owned_version_entry(meta_p)
                        except BaseException:
                            rollback_failed = True
                try:
                    os.rmdir(new_ver_dir)
                except BaseException:
                    rollback_failed = True
            if not rollback_failed:
                preserve_stage_state["keep"] = False
            else:
                print(
                    f"[VTQ] Rollback encountered errors; preserving staged version in {new_ver_dir}",
                    file=sys.stderr,
                )
            raise

        preserve_stage_state["keep"] = False

        # Durability barrier 3: persist `out_dir/<model>.manifest.json` pointer update BEFORE retiring any old version:
        _fsync_dir_if_supported(out_dir)

        try:
            _prune_retired_versions(
                out_dir,
                model_prefix,
                new_ver_dir,
                keep_versions,
            )
            _fsync_dir_if_supported(vroot)
        except OSError:
            pass

        return new_ver_dir


def _classify_ple_shard_header(
    ple_t_name: str,
    ple_kvs: list[tuple[str, int, object]],
    out_ple_tensor_name: str,
    total_shards: int,
    total_tensors_all: int,
    ver_id: str,
    *,
    require_symlink_compat: bool = False,
    allow_ephemeral_version_rewrite: bool = False,
) -> bool:
    """Validate `--symlink-ple` header invariants (when requested) and return True iff `ple_open` can be byte-cloned
    verbatim without leaving stale `vtq.version`, tensor-name, or `split.*` metadata in the output shard."""
    ple_kv_typed = {k: (vt, v) for (k, vt, v) in ple_kvs}
    exp_split_no = total_shards - 1
    ple_name_exact = (ple_t_name == out_ple_tensor_name)
    ple_split_no_ok = (ple_kv_typed.get("split.no") == (2, exp_split_no))
    ple_split_cnt_ok = ("split.count" not in ple_kv_typed or ple_kv_typed["split.count"] == (2, total_shards))
    ple_split_tcnt_ok = (
        "split.tensors.count" not in ple_kv_typed
        or ple_kv_typed["split.tensors.count"] == (5, total_tensors_all)
    )
    raw_ver = ple_kv_typed.get("vtq.version")
    ple_version_exact = (
        raw_ver is None
        or (raw_ver == (8, ver_id) and type(raw_ver[1]) is str)
    )
    if require_symlink_compat:
        if not ple_name_exact:
            raise ValueError(
                f"--symlink-ple requires --ple-gguf tensor name {ple_t_name!r} "
                f"to match target {out_ple_tensor_name!r}"
            )
        if total_shards > 1:
            if not ple_split_no_ok:
                raise ValueError(
                    f"--symlink-ple requires --ple-gguf to declare uint16 split.no={exp_split_no}, "
                    f"got {ple_kv_typed.get('split.no')!r}"
                )
            if not ple_split_cnt_ok:
                raise ValueError(
                    f"--symlink-ple requires --ple-gguf uint16 split.count={total_shards}, "
                    f"got {ple_kv_typed.get('split.count')!r}"
                )
            if not allow_ephemeral_version_rewrite and not ple_split_tcnt_ok:
                raise ValueError(
                    f"--symlink-ple requires --ple-gguf int32 split.tensors.count={total_tensors_all}, "
                    f"got {ple_kv_typed.get('split.tensors.count')!r}"
                )
        if not allow_ephemeral_version_rewrite and not ple_version_exact:
            raise ValueError(
                f"--symlink-ple requires an unversioned shared --ple-gguf (found foreign vtq.version={raw_ver!r})"
            )
    return (
        ple_name_exact
        and ple_version_exact
        and ple_split_no_ok
        and ple_kv_typed.get("split.count") == (2, total_shards)
        and ple_kv_typed.get("split.tensors.count") == (5, total_tensors_all)
    )


def _clone_or_copy_open_shard(src_open: _OpenShard, dst: Path, chunk_size: int) -> int:
    """Materialize `dst` as an independent inode (via CoW `FICLONE` reflink or fd stream copy, never `os.link`)."""
    end = src_open.file_size
    with open(dst, "wb") as out_f:
        cloned = False
        if os.name != "nt" and src_open.f_obj is not None:
            try:
                # Linux FICLONE (0x40049409): CoW reflink with a brand-new independent inode & permissions
                fcntl.ioctl(out_f.fileno(), 0x40049409, src_open.f_obj.fileno())
                out_f.flush()
                if os.fstat(out_f.fileno()).st_size == end:
                    cloned = True
            except (OSError, ValueError, AttributeError):
                out_f.seek(0)
                out_f.truncate(0)
        if not cloned:
            pos = 0
            while pos < end:
                nxt = min(pos + chunk_size, end)
                out_f.write(src_open.read_slice(pos, nxt))
                pos = nxt
        out_f.flush()
        os.fsync(out_f.fileno())
    return end


def main():
    raw_argv = list(sys.argv[1:])
    exec_cmd_tail: list[str] = []
    if "--" in raw_argv:
        sep_idx = raw_argv.index("--")
        exec_cmd_tail = raw_argv[sep_idx + 1 :]
        raw_argv = raw_argv[:sep_idx]

    ap = argparse.ArgumentParser(description="Convert BF16/FP16/FP32/Q8_0 GGUF -> Volta-Native VTQ 1.0/1.1 GGUF v3")
    ap.add_argument("--resolve-serving-path", default="",
                    help="Print the immutable version-unique shard-1 serving path for a VTQ checkpoint directory and exit")
    ap.add_argument("--exec-serving", default="",
                    help="Hold a shared .reader.lock on the checkpoint version while executing the command after '--' (replaces '{}' with shard-1 path)")
    ap.add_argument("--src", nargs="+",
                    help="Path(s) to source GGUF (passing *-00001-of-0000N.gguf or checkpoint dir auto-discovers shards)")
    ap.add_argument("--lib", default="", help="Path to compiled libvtq_enc.so / vtq_enc.dll")
    ap.add_argument("--encoder-backend", default="cuda", choices=["cuda", "python"],
                    help="Encoding backend: 'cuda' (default, uses --lib GPU encoder) or 'python' (pure NumPy CPU reference)")
    ap.add_argument("--out-dir", default="", help="Output directory for versioned VTQ GGUF v3 checkpoint")
    ap.add_argument("--tier", default="5.1bpw", choices=list(TIERS.keys()))
    ap.add_argument("--imatrix", default="",
                    help="VTQ 1.1: Optional activation importance file (llama.cpp imatrix.dat, GGUF imatrix, JSON, NPY, or NPZ)")
    ap.add_argument("--knapsack", action="store_true",
                    help="VTQ 1.1: Enable Pareto-optimal sensitivity-guided mixed-tier bit allocation across VTQ_T2..VTQ_T5")
    ap.add_argument("--target-bpw", type=float, default=None,
                    help="VTQ 1.1: Explicit target effective bits-per-weight for --knapsack (e.g. 2.8, 3.4, 3.7, 4.2, 4.5, 5.1)")
    ap.add_argument("--bpw-basis", default="quant", choices=["quant", "trunk"],
                    help="Denominator basis for --target-bpw: 'quant' (quantizable tensors, default) or 'trunk' (all non-preserved trunk tensors)")
    ap.add_argument("--knapsack-sample-blocks", type=int, default=16384,
                    help="Max 128-element blocks profiled per tensor during 6-tier knapsack distortion sweep (default: 16384; 0 = full tensor)")
    ap.add_argument("--include-dense", action="store_true",
                    help="Also quantize non-preserved 2D dense trunk linear weights (attn_q/k/v/output, ffn_gate/up/down) in addition to MoE experts")
    ap.add_argument("--gpus", default="0,1,2,3", help="Comma-separated visible GPU indices (0-based)")
    ap.add_argument("--preserve-prefix", default="",
                    help="Optional comma-separated tensor prefixes to leave untouched (default: auto-detect embedded MTP block)")
    ap.add_argument("--ple-gguf", default=os.environ.get("VTQ_PLE_GGUF", ""),
                    help="Optional path to external shared PLE GGUF shard to attach as the final shard")
    ap.add_argument("--symlink-ple", action="store_true",
                    help="Symlink --ple-gguf instead of hardlinking/copying when its uint16 split.no matches the final shard slot")
    ap.add_argument("--dmtp-dir", default=os.environ.get("VTQ_DMTP_DIR", ""),
                    help="Optional path to external drafter directory to symlink into the version directory")
    ap.add_argument("--vocab-link", default=os.environ.get("VTQ_VOCAB_FILE", ""),
                    help="Optional path to subset vocab IDs file to symlink into the version directory")
    ap.add_argument("--keep-versions", type=int, default=2,
                    help="Number of recent published versions to retain in .vtq_versions (default: 2; 0 retains all)")
    args = ap.parse_args(raw_argv)

    if args.exec_serving:
        rc = run_with_serving_version(args.exec_serving, exec_cmd_tail)
        if rc != 0:
            sys.exit(rc)
        return

    if args.resolve_serving_path:
        print(resolve_serving_path(args.resolve_serving_path))
        return

    use_python_backend = (args.encoder_backend == "python")
    if not args.src or not args.out_dir or (not use_python_backend and not args.lib):
        ap.error("--src, --lib, and --out-dir are required unless --resolve-serving-path or --exec-serving is used")
    if args.keep_versions < 0:
        raise ValueError("--keep-versions must be >= 0")
    if args.knapsack_sample_blocks < 0:
        raise ValueError("--knapsack-sample-blocks must be >= 0")
    if args.target_bpw is not None and (not math.isfinite(args.target_bpw) or args.target_bpw <= 0.0):
        raise ValueError(f"--target-bpw must be a finite positive float, got {args.target_bpw}")

    use_imatrix = bool(args.imatrix.strip())
    use_knapsack = bool(args.knapsack or (args.target_bpw is not None))
    imatrix_path: Path | None = None
    if use_imatrix:
        imatrix_path = Path(args.imatrix)
        if imatrix_path.exists() and imatrix_path.is_dir():
            raise ValueError(f"--imatrix must be a file path, got directory: {imatrix_path}")
        if not imatrix_path.is_file():
            raise FileNotFoundError(f"--imatrix file not found: {imatrix_path}")

    t_start = time.time()
    lib_path: Path | None = None
    if not use_python_backend:
        lib_path = Path(args.lib)
        if not lib_path.is_file():
            raise FileNotFoundError(f"Encoder shared library not found: {lib_path}")

    gpu_ids = [0] if use_python_backend else [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    if not gpu_ids:
        raise ValueError("At least one GPU index must be provided via --gpus")
    tier_cfg = TIERS[args.tier]

    raw_out_dir = Path(args.out_dir)
    _validate_out_dir_kind(raw_out_dir)
    out_dir = Path(os.path.abspath(str(raw_out_dir)))
    model_prefix = out_dir.name
    if not model_prefix or model_prefix in (".", ".."):
        raise ValueError(f"Invalid --out-dir name: {args.out_dir}")
    _validate_out_dir_kind(out_dir)

    has_ple = bool(args.ple_gguf.strip())
    ple_path: Path | None = None
    ple_open: _OpenShard | None = None
    ple_verified_target: Path | None = None
    ple_from_ephemeral_version = False
    ple_init_mode: int | None = None
    ple_tensor_name: str | None = None
    opened_sources: list[_OpenShard] = []
    stage_dir: Path | None = None
    publish_ok = False
    preserve_stage_state: dict[str, bool] = {"keep": False}
    ver_id = f"v_{int(time.time() * 1000)}_{uuid.uuid4().hex[:10]}"
    lease_stack = contextlib.ExitStack()

    try:
        opened_sources, ple_open, ple_path, resolved_opt_targets = _open_consistent_inputs(
            args.src,
            ple_gguf=args.ple_gguf,
            opt_targets=(args.dmtp_dir, args.vocab_link),
            lease_stack=lease_stack,
            strict_ple=True,
        )
        resolved_dmtp_target, resolved_vocab_target = resolved_opt_targets[0], resolved_opt_targets[1]
        if has_ple:
            if ple_open is None or ple_path is None:
                raise FileNotFoundError(f"--ple-gguf file not found: {args.ple_gguf}")
            ple_verified_target = Path(ple_open.path).resolve(strict=True)
            ple_from_ephemeral_version = (".vtq_versions" in ple_verified_target.parts)
            if ple_open.f_obj is not None:
                ple_init_mode = stat.S_IMODE(os.fstat(ple_open.f_obj.fileno()).st_mode)
            ple_tensor_name = ple_open.parsed[2][0]["name"]

        auto_ple_from_src = False
        if not has_ple and len(opened_sources) > 1:
            tail_sh = opened_sources[-1]
            tail_ts = tail_sh.parsed[2]
            if tail_sh.is_external_ple_slot or (len(tail_ts) == 1 and _is_ple_token_embd_name(tail_ts[0]["name"])):
                ple_open = opened_sources.pop()
                has_ple = True
                auto_ple_from_src = True
                ple_path = Path(ple_open.path)
                ple_verified_target = Path(ple_open.path).resolve(strict=True)
                ple_from_ephemeral_version = (".vtq_versions" in ple_verified_target.parts)
                if ple_open.f_obj is not None:
                    ple_init_mode = stat.S_IMODE(os.fstat(ple_open.f_obj.fileno()).st_mode)
                ple_tensor_name = ple_open.parsed[2][0]["name"]
        open_by_path: dict[str, _OpenShard] = {sh.path: sh for sh in opened_sources}

        protected_paths: set[Path] = (
            {Path(p).resolve() for p in args.src}
            | {Path(os.path.abspath(p)) for p in args.src}
            | {Path(sh.path).resolve() for sh in opened_sources}
        )
        if lib_path is not None:
            protected_paths.add(lib_path.resolve())
        if imatrix_path is not None:
            protected_paths.add(imatrix_path.resolve())
            protected_paths.add(Path(os.path.abspath(str(imatrix_path))))
        if ple_path is not None:
            protected_paths.add(ple_path.resolve())
            if args.ple_gguf.strip():
                protected_paths.add(Path(os.path.abspath(args.ple_gguf)))
            else:
                protected_paths.add(Path(os.path.abspath(str(ple_path))))
            if ple_verified_target is not None:
                protected_paths.add(ple_verified_target)
        for raw_opt, res_opt in ((args.dmtp_dir, resolved_dmtp_target), (args.vocab_link, resolved_vocab_target)):
            if raw_opt and res_opt is not None:
                protected_paths.add(Path(os.path.abspath(raw_opt)))
                protected_paths.add(res_opt.resolve())

        out_dir_lex = Path(os.path.abspath(str(out_dir)))
        out_dir_candidates = {out_dir_lex}
        if out_dir.exists():
            out_dir_candidates.add(out_dir.resolve())
        else:
            out_dir_candidates.add(out_dir.resolve().parent / out_dir.name)
        for od_c in out_dir_candidates:
            for pp in protected_paths:
                if pp == od_c or od_c in pp.parents or pp in od_c.parents:
                    raise ValueError(f"--out-dir ({out_dir}) overlaps with protected input path ({pp})")

        ver, _, _, _, align = opened_sources[0].parsed
        kvs = _merge_source_shard_kvs(opened_sources, ple_open=ple_open if has_ple else None)
        tensors = []
        replaced_ple_tensors = []
        used_src_paths: list[str] = []
        ple_role_target = _canonical_tensor_role(ple_tensor_name) if (has_ple and ple_tensor_name) else None
        for sh in opened_sources:
            _, _, s_tensors, _, _ = sh.parsed
            kept = []
            for t in s_tensors:
                if has_ple and ple_role_target is not None and _canonical_tensor_role(t["name"]) == ple_role_target:
                    replaced_ple_tensors.append(t)
                else:
                    kept.append(t)
            if kept:
                used_src_paths.append(sh.path)
                tensors.extend(kept)
            else:
                # Release unused PLE-only source shard handle immediately
                open_by_path.pop(sh.path, None)
                sh.close()

        if not tensors:
            raise ValueError("No core tensors remain to convert")

        arch_name = next((v for (k, _, v) in kvs if k == "general.architecture" and isinstance(v, str)), None)
        target_ple_tensor_name: str | None = None
        if has_ple and ple_open is not None:
            if replaced_ple_tensors:
                target_ple_tensor_name = str(replaced_ple_tensors[0]["name"])
            elif arch_name in ("gemma3n", "gemma4"):
                target_ple_tensor_name = "per_layer_token_embd.weight"
            else:
                target_ple_tensor_name = str(ple_open.parsed[2][0]["name"])
            kept_src_ple = [
                t for t in replaced_ple_tensors
                if ple_path is None or not _same_file_paths(Path(t["src_path"]), ple_path)
            ]
            _validate_ple_dimensions(
                ple_open.parsed[2][0],
                ple_open.parsed[1],
                kept_src_ple,
                kvs,
                src_tensors=tensors,
            )

        print(f"[VTQ] Source shards ({len(used_src_paths)}): {', '.join(Path(p).name for p in used_src_paths)}")
        preserve_prefixes = detect_preserve_prefixes(kvs, tensors, args.preserve_prefix)
        print(f"[VTQ] Loaded {len(tensors)} core tensors (GGUF v{ver}, align={align}, preserve={preserve_prefixes or 'none'})")

        planned = []
        total_jobs = 0
        src_types_seen = set()
        required_src_types: set[int] = set()
        for t in tensors:
            out_t = classify_moe_tensor(
                t["name"],
                t["type"],
                t["dims"],
                tier_cfg,
                preserve_prefixes,
                include_dense=bool(args.include_dense),
                allow_existing_vtq=bool(use_knapsack),
            )
            out_nb = ggml_nbytes(t["dims"], out_t)
            rec = dict(t)
            rec["out_type"] = out_t
            rec["out_nbytes"] = out_nb
            planned.append(rec)

        # In --knapsack mode, if one half of a paired MoE (ffn_gate_exps, ffn_up_exps) is already pre-quantized in VTQ
        # while its sibling is unquantized, pin the sibling to that pre-quantized VTQ tier before pair validation:
        fixed_moe_pair_tiers: dict[str, int] = {}
        if use_knapsack:
            all_moe_pairs: dict[str, dict[str, dict]] = {}
            for rec in planned:
                role = _canonical_tensor_role(str(rec["name"]))
                if role.endswith(".ffn_gate_exps"):
                    all_moe_pairs.setdefault(role[: -len(".ffn_gate_exps")], {})["gate"] = rec
                elif role.endswith(".ffn_up_exps"):
                    all_moe_pairs.setdefault(role[: -len(".ffn_up_exps")], {})["up"] = rec
            for sl in all_moe_pairs.values():
                if "gate" in sl and "up" in sl:
                    gr, ur = sl["gate"], sl["up"]
                    g_var = gr["out_type"] != gr["type"]
                    u_var = ur["out_type"] != ur["type"]
                    if g_var != u_var:
                        fixed_rec = ur if g_var else gr
                        var_rec = gr if g_var else ur
                        if fixed_rec["out_type"] in VTQ_INFO:
                            pinned_vt = int(fixed_rec["out_type"])
                            fixed_moe_pair_tiers[str(var_rec["name"])] = pinned_vt
                            var_rec["out_type"] = pinned_vt
                            var_rec["out_nbytes"] = ggml_nbytes(var_rec["dims"], pinned_vt)

        for rec in planned:
            if rec["out_type"] != rec["type"]:
                total_jobs += 1
                required_src_types.add(rec["type"])
                src_types_seen.add(ENCODABLE_SRC_TYPES[rec["type"]])
            elif (_is_moe_gu_tensor(rec["name"]) or _is_moe_dn_tensor(rec["name"])) and not _matches_preserve_prefix(
                rec["name"], preserve_prefixes
            ):
                src_types_seen.add(GGML_TYPE_NAMES.get(rec["type"], f"ggml_type={rec['type']}"))

        _validate_planned_moe_pairs(planned)

        vc_mod = _get_vtq_codec_module() if (use_imatrix or use_knapsack or use_python_backend) else None
        imatrix_matched_cnt = 0
        imatrix_fallback_cnt = 0
        need_imatrix_src_types: set[int] = set()
        need_plain_src_types: set[int] = set()
        need_eval_src_types: set[int] = set()

        if use_imatrix:
            assert vc_mod is not None and imatrix_path is not None
            imatrix_map = vc_mod.load_imatrix(imatrix_path)
            for rec in planned:
                if rec["out_type"] == rec["type"]:
                    continue
                h_matched = vc_mod.resolve_tensor_imatrix(imatrix_map, rec["name"], rec["dims"])
                if h_matched is not None:
                    rec["_imatrix"] = h_matched
                    imatrix_matched_cnt += 1
                    need_imatrix_src_types.add(rec["type"])
                else:
                    imatrix_fallback_cnt += 1
                    need_plain_src_types.add(rec["type"])
            if total_jobs > 0 and imatrix_matched_cnt == 0:
                raise ValueError(
                    f"--imatrix ({imatrix_path.name}) matched 0 of {total_jobs} quantizable tensors in source GGUF"
                )
            print(
                f"[VTQ 1.1] Loaded --imatrix {imatrix_path.name}: matched {imatrix_matched_cnt}/{total_jobs} "
                f"quantizable tensors (data-free fallback: {imatrix_fallback_cnt})"
            )
        else:
            need_plain_src_types = set(required_src_types)

        if use_knapsack:
            for rec in planned:
                if (
                    rec["out_type"] != rec["type"]
                    and rec["name"] not in fixed_moe_pair_tiers
                    and "_imatrix" not in rec
                ):
                    need_eval_src_types.add(rec["type"])

        enc_fns: dict[int, object] = {}
        imat_fns: dict[int, object] = {}
        eval_fns: dict[int, object] = {}
        if not use_python_backend:
            assert lib_path is not None
            _, enc_fns, imat_fns, eval_fns = bind_encoder_lib_v11(
                str(lib_path.resolve()),
                need_plain_src_types,
                need_imatrix_types=need_imatrix_src_types,
                need_eval_types=need_eval_src_types,
            )

        knapsack_summary: dict[str, object] | None = None
        if use_knapsack:
            assert vc_mod is not None
            quant_recs = [r for r in planned if r["out_type"] != r["type"] and r["name"] not in fixed_moe_pair_tiers]
            var_rec_names = {qr["name"] for qr in quant_recs}
            all_vtq_recs = [
                r
                for r in planned
                if r["out_type"] in VTQ_INFO and not _matches_preserve_prefix(r["name"], preserve_prefixes)
            ]
            fixed_vtq_recs = [r for r in all_vtq_recs if r["name"] not in var_rec_names]
            pinned_quant_bytes = sum(r["out_nbytes"] for r in fixed_vtq_recs)
            quant_total_elems = sum(math.prod(r["dims"]) for r in all_vtq_recs)

            if not quant_recs:
                if args.target_bpw is not None:
                    if not all_vtq_recs:
                        raise ValueError("--target-bpw specified, but source GGUF contains 0 quantizable or VTQ tensors")
                    if args.bpw_basis == "quant":
                        lim_b = int(math.floor((float(args.target_bpw) * float(quant_total_elems)) / 8.0 + 1e-9))
                        if pinned_quant_bytes > lim_b:
                            raise ValueError(
                                f"--target-bpw {args.target_bpw:.4f} is infeasible under fixed/pinned VTQ pairs "
                                f"({(pinned_quant_bytes * 8.0) / max(1, quant_total_elems):.4f} bpw)"
                            )
                    else:
                        t_np = [r for r in planned if not _matches_preserve_prefix(r["name"], preserve_prefixes)]
                        t_b = sum(r["out_nbytes"] for r in t_np)
                        t_el = sum(math.prod(r["dims"]) for r in t_np)
                        lim_b_trunk = int(math.floor((float(args.target_bpw) * float(t_el)) / 8.0 + 1e-9))
                        if t_b > lim_b_trunk:
                            raise ValueError(
                                f"--target-bpw {args.target_bpw:.4f} (--bpw-basis trunk) is infeasible under "
                                f"fixed/pinned VTQ pairs ({(t_b * 8.0) / max(1, t_el):.4f} trunk bpw)"
                            )
                        lim_b = pinned_quant_bytes + (lim_b_trunk - t_b)
                else:
                    lim_b = pinned_quant_bytes
                if all_vtq_recs:
                    tier_hist_fixed: dict[str, int] = {}
                    for fr in fixed_vtq_recs:
                        lbl = VTQ_INFO[fr["out_type"]][0]
                        tier_hist_fixed[lbl] = int(tier_hist_fixed.get(lbl, 0)) + 1
                    eff_fixed_bpw = (pinned_quant_bytes * 8.0) / max(1, quant_total_elems)
                    knapsack_summary = {
                        "enabled": True,
                        "solver": "pinned_only",
                        "bpw_basis": args.bpw_basis,
                        "target_bpw": round(float(args.target_bpw), 4) if args.target_bpw is not None else None,
                        "quantized_effective_bpw": round(eff_fixed_bpw, 4),
                        "budget_bytes": int(lim_b),
                        "allocated_bytes": int(pinned_quant_bytes),
                        "tier_histogram": tier_hist_fixed,
                        "profile_sec": 0.0,
                    }
            else:
                t_ks0 = time.time()
                cand_tiers = tuple(sorted(VTQ_INFO.keys()))
                per_rec_bytes: dict[str, dict[int, int]] = {}
                per_rec_dist: dict[str, dict[int, float]] = {}

                # Profile 6-tier distortion across GPU worker threads (or CPU reference backend) with mmap-safe cleanup:
                prof_mu = threading.Lock()
                prof_stop = threading.Event()
                prof_q: queue.Queue = queue.Queue()
                for qr in quant_recs:
                    prof_q.put(qr)
                prof_errs: list[str] = []

                def profile_worker(gid: int):
                    while not prof_stop.is_set():
                        try:
                            qr = prof_q.get_nowait()
                        except queue.Empty:
                            return
                        try:
                            sh_obj = open_by_path[qr["src_path"]]
                            k_cols = int(qr["dims"][0])
                            h_arr = qr.get("_imatrix")
                            (
                                src_ref,
                                is_mmap_off,
                                samp_blocks,
                                samp_rows,
                                sub_rpg,
                                sub_ngrps,
                                h_sub,
                                scale_fac,
                            ) = _sample_rows_for_knapsack_profile(
                                sh_obj, qr, h_arr, int(args.knapsack_sample_blocks)
                            )
                            t_bytes_map: dict[int, int] = {}
                            t_dist_map: dict[int, float] = {}
                            for vt in cand_tiers:
                                t_bytes_map[vt] = ggml_nbytes(qr["dims"], vt)

                            if use_python_backend:
                                for vt in cand_tiers:
                                    if prof_stop.is_set():
                                        return
                                    _, dist_v, _ = _python_stream_encode_or_eval(
                                        vc_mod,
                                        sh_obj,
                                        src_ref,
                                        is_mmap_off,
                                        qr["type"],
                                        vt,
                                        samp_rows,
                                        k_cols,
                                        h_sub,
                                        encode_bytes=False,
                                        stop_event=prof_stop,
                                    )
                                    if prof_stop.is_set():
                                        return
                                    t_dist_map[vt] = dist_v * scale_fac
                            else:
                                if is_mmap_off:
                                    off_p = int(src_ref)
                                    end_p = off_p + qr["nbytes"]
                                    map_len = len(sh_obj.mm_obj) if sh_obj.mm_obj is not None else sh_obj.file_size
                                    if off_p < 0 or end_p > map_len or sh_obj.base_addr == 0:
                                        raise RuntimeError(
                                            f"Source mapping out of bounds for {qr['name']}: [{off_p}, {end_p}) > {map_len}"
                                        )
                                    c_src_ptr = ctypes.c_void_p(sh_obj.base_addr + off_p)
                                    keep_alive = None
                                else:
                                    keep_alive = (ctypes.c_uint8 * len(src_ref)).from_buffer(src_ref)
                                    c_src_ptr = ctypes.c_void_p(ctypes.addressof(keep_alive))
                                try:
                                    for vt in cand_tiers:
                                        if prof_stop.is_set():
                                            return
                                        err_c = ctypes.c_double(0.0)
                                        sig_c = ctypes.c_double(0.0)
                                        if h_sub is not None:
                                            rc = imat_fns[qr["type"]](
                                                gid,
                                                vt,
                                                c_src_ptr,
                                                samp_blocks,
                                                k_cols,
                                                sub_rpg,
                                                sub_ngrps,
                                                h_sub.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                                None,
                                                ctypes.byref(err_c),
                                                ctypes.byref(sig_c),
                                            )
                                        else:
                                            rc = eval_fns[qr["type"]](
                                                gid,
                                                vt,
                                                c_src_ptr,
                                                samp_blocks,
                                                ctypes.byref(err_c),
                                                ctypes.byref(sig_c),
                                            )
                                        if rc != 0:
                                            raise RuntimeError(
                                                f"Knapsack distortion eval failed on {qr['name']} tier={vt} gpu={gid} rc={rc}"
                                            )
                                        t_dist_map[vt] = float(err_c.value) * scale_fac
                                finally:
                                    del keep_alive

                            with prof_mu:
                                per_rec_bytes[qr["name"]] = t_bytes_map
                                per_rec_dist[qr["name"]] = t_dist_map
                        except Exception as ex:
                            with prof_mu:
                                prof_errs.append(str(ex))
                            prof_stop.set()
                            return
                        finally:
                            prof_q.task_done()

                _run_gpu_worker_pool(gpu_ids, profile_worker, prof_stop)
                if prof_errs:
                    raise RuntimeError("Knapsack profiling failed: " + "; ".join(prof_errs))

                # Group paired MoE (ffn_gate_exps, ffn_up_exps) in the same layer into a single tied KnapsackItem:
                pair_slots: dict[str, dict[str, dict]] = {}
                for qr in quant_recs:
                    role = _canonical_tensor_role(qr["name"])
                    if role.endswith(".ffn_gate_exps"):
                        pair_slots.setdefault(role[: -len(".ffn_gate_exps")], {})["gate"] = qr
                    elif role.endswith(".ffn_up_exps"):
                        pair_slots.setdefault(role[: -len(".ffn_up_exps")], {})["up"] = qr

                grouped_names: set[str] = set()
                ks_items = []
                for lkey in sorted(pair_slots.keys()):
                    sl = pair_slots[lkey]
                    if "gate" in sl and "up" in sl:
                        gr, ur = sl["gate"], sl["up"]
                        gn, un = gr["name"], ur["name"]
                        grouped_names.add(gn)
                        grouped_names.add(un)
                        ks_items.append(
                            vc_mod.KnapsackItem(
                                name=f"{lkey}.ffn_gate+up_exps",
                                n_elems=math.prod(gr["dims"]) + math.prod(ur["dims"]),
                                tier_bytes={vt: per_rec_bytes[gn][vt] + per_rec_bytes[un][vt] for vt in cand_tiers},
                                tier_distortions={vt: per_rec_dist[gn][vt] + per_rec_dist[un][vt] for vt in cand_tiers},
                                member_names=(gn, un),
                            )
                        )
                for qr in quant_recs:
                    qn = qr["name"]
                    if qn in grouped_names:
                        continue
                    ks_items.append(
                        vc_mod.KnapsackItem(
                            name=qn,
                            n_elems=math.prod(qr["dims"]),
                            tier_bytes=per_rec_bytes[qn],
                            tier_distortions=per_rec_dist[qn],
                            member_names=(qn,),
                        )
                    )

                static_quant_bytes = sum(qr["out_nbytes"] for qr in quant_recs)
                static_distortion = sum(per_rec_dist[qr["name"]][qr["out_type"]] for qr in quant_recs)

                if args.target_bpw is None:
                    budget_bytes = static_quant_bytes
                    req_bpw_desc = (
                        f"tier={args.tier} "
                        f"({((budget_bytes + pinned_quant_bytes) * 8.0) / max(1, quant_total_elems):.4f} quant bpw)"
                    )
                elif args.bpw_basis == "quant":
                    total_q_budget = int(math.floor((float(args.target_bpw) * float(quant_total_elems)) / 8.0 + 1e-9))
                    budget_bytes = total_q_budget - pinned_quant_bytes
                    if budget_bytes <= 0:
                        min_q_b = pinned_quant_bytes + sum(min(per_rec_bytes[qr["name"]].values()) for qr in quant_recs)
                        min_q_bpw = (min_q_b * 8.0) / max(1, quant_total_elems)
                        raise ValueError(
                            f"--target-bpw {args.target_bpw:.4f} is infeasible: minimum achievable quant bpw is {min_q_bpw:.4f}"
                        )
                    req_bpw_desc = f"target={args.target_bpw:.4f} quant bpw"
                else:
                    trunk_non_pres = [r for r in planned if not _matches_preserve_prefix(r["name"], preserve_prefixes)]
                    trunk_elems_all = sum(math.prod(r["dims"]) for r in trunk_non_pres)
                    fixed_trunk_b = sum(r["out_nbytes"] for r in trunk_non_pres if r["name"] not in var_rec_names)
                    total_trunk_budget = int(math.floor((float(args.target_bpw) * float(trunk_elems_all)) / 8.0 + 1e-9))
                    budget_bytes = total_trunk_budget - fixed_trunk_b
                    if budget_bytes <= 0:
                        min_q_b = sum(min(per_rec_bytes[qr["name"]].values()) for qr in quant_recs)
                        min_t_bpw = ((fixed_trunk_b + min_q_b) * 8.0) / max(1, trunk_elems_all)
                        raise ValueError(
                            f"--target-bpw {args.target_bpw:.4f} (--bpw-basis trunk) is infeasible: "
                            f"minimum achievable trunk bpw is {min_t_bpw:.4f}"
                        )
                    req_bpw_desc = f"target={args.target_bpw:.4f} trunk bpw"

                ks_res = vc_mod.solve_knapsack_tiers(ks_items, budget_bytes, candidate_tiers=cand_tiers)
                assigned_map: dict[str, int] = ks_res["tensor_tiers"]  # type: ignore[assignment]
                for qr in quant_recs:
                    new_vt = int(assigned_map[qr["name"]])
                    qr["out_type"] = new_vt
                    qr["out_nbytes"] = per_rec_bytes[qr["name"]][new_vt]

                dt_ks = time.time() - t_ks0
                opt_dist = float(ks_res["total_distortion"])
                ks_gain_db = (
                    10.0 * math.log10(static_distortion / opt_dist)
                    if (opt_dist > 1e-30 and static_distortion > 1e-30)
                    else 0.0
                )
                tier_hist = dict(ks_res["tier_histogram"])  # type: ignore[arg-type]
                for fr in fixed_vtq_recs:
                    lbl = VTQ_INFO[fr["out_type"]][0]
                    tier_hist[lbl] = int(tier_hist.get(lbl, 0)) + 1
                actual_all_quant_bytes = int(ks_res["total_bytes"]) + pinned_quant_bytes
                actual_all_quant_bpw = (actual_all_quant_bytes * 8.0) / max(1, quant_total_elems)
                knapsack_summary = {
                    "enabled": True,
                    "solver": ks_res["solver"],
                    "bpw_basis": args.bpw_basis,
                    "target_bpw": round(float(args.target_bpw), 4) if args.target_bpw is not None else None,
                    "quantized_effective_bpw": round(actual_all_quant_bpw, 4),
                    "budget_bytes": int(ks_res["budget_bytes"]) + pinned_quant_bytes,
                    "allocated_bytes": actual_all_quant_bytes,
                    "tier_histogram": tier_hist,
                    "profile_sec": round(dt_ks, 2),
                }
                print(
                    f"[VTQ 1.1] Knapsack solved ({ks_res['solver']}, {req_bpw_desc}) in {dt_ks:.2f}s -> "
                    f"quant_bpw={actual_all_quant_bpw:.4f}, tiers={tier_hist}, "
                    f"vs static {args.tier}: {ks_gain_db:+.2f} dB"
                )

        _validate_planned_moe_pairs(planned)

        core_shards = []
        cur_list, cur_bytes = [], 0
        for rec in planned:
            if cur_list and (cur_bytes + rec["out_nbytes"] > MAX_SHARD_BYTES):
                core_shards.append(cur_list)
                cur_list, cur_bytes = [], 0
            cur_list.append(rec)
            cur_bytes += align_up(rec["out_nbytes"], align)
        if cur_list:
            core_shards.append(cur_list)

        total_shards = len(core_shards) + (1 if has_ple else 0)
        total_tensors_all = len(planned) + (1 if has_ple else 0)
        has_quantized_output = any(r["out_type"] not in UNQUANTIZED_TYPES for r in planned) or (
            has_ple and ple_open is not None and ple_open.parsed[2][0]["type"] not in UNQUANTIZED_TYPES
        )
        if has_ple and ple_open is not None and args.symlink_ple:
            _classify_ple_shard_header(
                ple_open.parsed[2][0]["name"],
                ple_open.parsed[1],
                target_ple_tensor_name or str(ple_open.parsed[2][0]["name"]),
                total_shards,
                total_tensors_all,
                ver_id,
                require_symlink_compat=True,
                allow_ephemeral_version_rewrite=ple_from_ephemeral_version,
            )

        base_kvs = [
            (k, vt, v)
            for (k, vt, v) in _prepare_base_kvs(
                kvs,
                model_prefix=model_prefix,
                did_quantize=(total_jobs > 0),
                has_quantized_output=has_quantized_output,
            )
            if k != "vtq.version"
        ] + [("vtq.version", 8, ver_id)]

        mf_name = f"{model_prefix}.manifest.json"
        planned_names = {mf_name}
        for idx_s in range(total_shards):
            planned_names.add(_format_output_shard_filename(model_prefix, idx_s, total_shards)[0])
        requested_links: dict[str, Path] = {}
        for link_name, res_target in [("KO-DMTP-v3", resolved_dmtp_target), ("qwen4_ko_vocab64k_ids.txt", resolved_vocab_target)]:
            if res_target is not None:
                planned_names.add(link_name)
                requested_links[link_name] = res_target

        # Create staging directory with private owner-only permissions (`0700` / protected owner DACL) while shards
        # are being written; final file modes/DACLs are applied BEFORE `stage_dir` becomes traversable at publish:
        if out_dir.exists():
            with _acquire_publish_lock(out_dir):
                _verify_out_dir_ownership(out_dir, model_prefix, planned_names, requested_links)
                vroot_stage = out_dir / ".vtq_versions"
                vroot_stage.mkdir(exist_ok=True)
                _sync_dir_traverse_metadata(out_dir, vroot_stage, preserve_owner_write=True)
                stage_dir = vroot_stage / f".vtq_stage_{ver_id}"
                stage_dir.mkdir(mode=0o700)
                _restrict_stage_dir_permissions(stage_dir, ref_dir=out_dir)
                _propagate_posix_default_acl(out_dir, stage_dir)
        else:
            out_dir.parent.mkdir(parents=True, exist_ok=True)
            stage_dir = out_dir.parent / f".{model_prefix}.vtq_stage_{ver_id}"
            stage_dir.mkdir(mode=0o700)
            _restrict_stage_dir_permissions(stage_dir, ref_dir=out_dir.parent if out_dir.parent.is_dir() else None)
            if out_dir.parent.is_dir():
                _propagate_posix_default_acl(out_dir.parent, stage_dir)

        sqnr_gu, sqnr_dn = [], []
        done_total = 0
        dt_enc_total = 0.0
        shard_manifest = []
        copy_chunk = 64 * 1024 * 1024

        mode_tag = (
            f"knapsack({args.target_bpw}bpw)"
            if args.target_bpw is not None
            else (f"knapsack({args.tier})" if use_knapsack else args.tier)
        )
        if use_imatrix:
            mode_tag += "+imatrix"
        backend_desc = "Python CPU" if use_python_backend else f"{len(gpu_ids)} GPUs {gpu_ids}"
        print(
            f"[VTQ] Streaming conversion of {total_jobs} tensors "
            f"({'/'.join(sorted(src_types_seen)) or 'passthrough'} -> {mode_tag}) "
            f"across {backend_desc} into {len(core_shards)} core shard(s)..."
        )

        for s_idx, s_tensors in enumerate(core_shards):
            shard_jobs = [r for r in s_tensors if r["out_type"] != r["type"]]
            encoded_blobs: dict[str, bytearray] = {}

            if shard_jobs:
                mu = threading.Lock()
                q_jobs: queue.Queue = queue.Queue()
                for jb in shard_jobs:
                    q_jobs.put(jb)
                errors: list[str] = []

                stop_event = threading.Event()

                def worker(gid: int):
                    nonlocal done_total
                    import numpy as np

                    while not stop_event.is_set():
                        try:
                            jb = q_jobs.get_nowait()
                        except queue.Empty:
                            return
                        try:
                            sh_obj = open_by_path[jb["src_path"]]
                            off0 = jb["data_offset"] + jb["off"]
                            end0 = off0 + jb["nbytes"]
                            map_len = len(sh_obj.mm_obj) if sh_obj.mm_obj is not None else sh_obj.file_size
                            if off0 < 0 or end0 > map_len or sh_obj.base_addr == 0:
                                raise RuntimeError(
                                    f"Source mapping out of bounds for {jb['name']}: [{off0}, {end0}) > {map_len}"
                                )
                            n_blocks = math.prod(jb["dims"]) // 128
                            k_cols = int(jb["dims"][0])
                            m_rows = int(math.prod(jb["dims"][1:])) if len(jb["dims"]) > 1 else 1
                            h_arr = jb.get("_imatrix")

                            if use_python_backend:
                                assert vc_mod is not None
                                out_ba_opt, enc_err, enc_sig = _python_stream_encode_or_eval(
                                    vc_mod,
                                    sh_obj,
                                    off0,
                                    True,
                                    jb["type"],
                                    jb["out_type"],
                                    m_rows,
                                    k_cols,
                                    h_arr,
                                    encode_bytes=True,
                                    stop_event=stop_event,
                                )
                                if out_ba_opt is None:
                                    return
                                if len(out_ba_opt) != jb["out_nbytes"]:
                                    raise RuntimeError(
                                        f"Python VTQ size mismatch on {jb['name']}: {len(out_ba_opt)} != {jb['out_nbytes']}"
                                    )
                                out_ba = out_ba_opt
                                db = (
                                    10.0 * math.log10(enc_sig / enc_err)
                                    if (enc_err > 1e-30 and enc_sig > 1e-30)
                                    else 99.0
                                )
                            elif h_arr is not None:
                                h_c = np.ascontiguousarray(h_arr, dtype=np.float32)
                                n_grps = 1 if h_c.ndim == 1 else int(h_c.shape[0])
                                rpg = m_rows // n_grps
                                out_ba = bytearray(jb["out_nbytes"])
                                c_buf = (ctypes.c_uint8 * jb["out_nbytes"]).from_buffer(out_ba)
                                w_err_c = ctypes.c_double(0.0)
                                w_sig_c = ctypes.c_double(0.0)
                                rc = imat_fns[jb["type"]](
                                    gid,
                                    jb["out_type"],
                                    ctypes.c_void_p(sh_obj.base_addr + off0),
                                    n_blocks,
                                    k_cols,
                                    rpg,
                                    n_grps,
                                    h_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                    ctypes.addressof(c_buf),
                                    ctypes.byref(w_err_c),
                                    ctypes.byref(w_sig_c),
                                )
                                del c_buf
                                if rc != 0:
                                    raise RuntimeError(
                                        f"VTQ 1.1 imatrix encode failed on {jb['name']} (src_type={jb['type']}) gpu={gid} rc={rc}"
                                    )
                                db = (
                                    10.0 * math.log10(w_sig_c.value / w_err_c.value)
                                    if (w_err_c.value > 1e-30 and w_sig_c.value > 1e-30)
                                    else 99.0
                                )
                            else:
                                out_ba = bytearray(jb["out_nbytes"])
                                c_buf = (ctypes.c_uint8 * jb["out_nbytes"]).from_buffer(out_ba)
                                sqnr_c = ctypes.c_double(0.0)
                                enc_fn = enc_fns[jb["type"]]
                                rc = enc_fn(
                                    gid, jb["out_type"], ctypes.c_void_p(sh_obj.base_addr + off0), n_blocks,
                                    ctypes.addressof(c_buf), ctypes.byref(sqnr_c),
                                )
                                del c_buf
                                if rc != 0:
                                    raise RuntimeError(
                                        f"VTQ encode failed on {jb['name']} (src_type={jb['type']}) gpu={gid} rc={rc}"
                                    )
                                db = float(sqnr_c.value)

                            jb.pop("_imatrix", None)
                            with mu:
                                encoded_blobs[jb["name"]] = out_ba
                                if _is_moe_dn_tensor(jb["name"]) or _is_dense_dn_tensor(jb["name"]):
                                    sqnr_dn.append(db)
                                else:
                                    sqnr_gu.append(db)
                                done_total += 1
                                if done_total % 10 == 0 or done_total == total_jobs:
                                    sq_lbl = "h-SQNR" if h_arr is not None else "SQNR"
                                    print(
                                        f"  [{done_total:3d}/{total_jobs}] {jb['name']} "
                                        f"({ENCODABLE_SRC_TYPES[jb['type']]} -> {VTQ_INFO[jb['out_type']][0]}) "
                                        f"| {sq_lbl}={db:.3f} dB",
                                        flush=True,
                                    )
                        except Exception as ex:
                            with mu:
                                errors.append(str(ex))
                            stop_event.set()
                            return
                        finally:
                            q_jobs.task_done()

                t_e0 = time.time()
                _run_gpu_worker_pool(gpu_ids, worker, stop_event)
                if errors:
                    raise RuntimeError("Encoding failed: " + "; ".join(errors))
                dt_enc_total += (time.time() - t_e0)

            def write_payload(out_f, rec: dict) -> int:
                if rec["name"] in encoded_blobs:
                    blob = encoded_blobs[rec["name"]]
                    out_f.write(blob)
                    return len(blob)
                sh_obj = open_by_path[rec["src_path"]]
                pos = rec["data_offset"] + rec["off"]
                end = pos + rec["nbytes"]
                written_bytes = 0
                while pos < end:
                    nxt = min(pos + copy_chunk, end)
                    chunk = sh_obj.read_slice(pos, nxt)
                    out_f.write(chunk)
                    written_bytes += len(chunk)
                    pos = nxt
                return written_bytes

            s_fname, use_split_kvs = _format_output_shard_filename(model_prefix, s_idx, total_shards)
            s_file = stage_dir / s_fname
            if not use_split_kvs:
                s_kvs = list(base_kvs)
            else:
                s_kvs = list(base_kvs) + [
                    ("split.no", 2, s_idx),
                    ("split.count", 2, total_shards),
                    ("split.tensors.count", 5, total_tensors_all),
                ]
            print(f"[VTQ] Writing shard {s_idx+1}/{total_shards}: {s_file.name} ({len(s_tensors)} tensors)...")
            write_gguf_shard(s_file, s_kvs, s_tensors, write_payload, align=align)
            shard_manifest.append({
                "file": s_file.name,
                "version_path": f".vtq_versions/{ver_id}/{s_file.name}",
                "bytes": s_file.stat().st_size,
                "tensors": len(s_tensors),
            })
            encoded_blobs.clear()

        if total_jobs > 0:
            print(
                f"[VTQ] Encoded all {total_jobs} MoE tensors in {dt_enc_total:.2f}s! "
                f"(mean SQNR: gate/up={sum(sqnr_gu)/max(1,len(sqnr_gu)):.3f} dB, "
                f"down={sum(sqnr_dn)/max(1,len(sqnr_dn)):.3f} dB)"
            )

        materialized_ple_names: set[str] = set()
        if has_ple and ple_path is not None and ple_open is not None:
            _, ple_kvs, ple_tensors, ple_data_offset, ple_align = ple_open.parsed
            ple_t = ple_tensors[0]
            ple_name = f"{model_prefix}-{total_shards:05d}-of-{total_shards:05d}.gguf"
            ple_dst = stage_dir / ple_name
            exp_split_no = total_shards - 1
            out_ple_tensor_name = target_ple_tensor_name or str(ple_t["name"])
            ple_header_exact = _classify_ple_shard_header(
                ple_t["name"],
                ple_kvs,
                out_ple_tensor_name,
                total_shards,
                total_tensors_all,
                ver_id,
                require_symlink_compat=bool(args.symlink_ple),
                allow_ephemeral_version_rewrite=ple_from_ephemeral_version,
            )
            assert ple_verified_target is not None

            ple_was_materialized = False
            if args.symlink_ple and not ple_from_ephemeral_version:
                os.symlink(str(ple_verified_target), ple_dst)
                dst_follow_st = os.stat(ple_dst)
                if ple_open.f_obj is not None:
                    open_st = os.fstat(ple_open.f_obj.fileno())
                    if open_st.st_ino != 0 and not os.path.samestat(dst_follow_st, open_st):
                        raise ValueError(f"--symlink-ple target mismatch against verified PLE handle: {ple_dst}")
                elif dst_follow_st.st_size != ple_open.file_size:
                    raise ValueError(f"--symlink-ple size mismatch against verified PLE handle: {ple_dst}")
                ple_out_bytes = ple_open.file_size
            elif ple_header_exact:
                ple_out_bytes = _clone_or_copy_open_shard(ple_open, ple_dst, copy_chunk)
                ple_was_materialized = True
            else:
                ple_base = [
                    (k, vt, v)
                    for (k, vt, v) in _prepare_base_kvs(
                        ple_kvs,
                        model_prefix=model_prefix,
                        did_quantize=False,
                        has_quantized_output=(ple_t["type"] not in UNQUANTIZED_TYPES),
                    )
                    if k != "vtq.version"
                ]
                ple_out_kvs = ple_base + [
                    ("vtq.version", 8, ver_id),
                    ("split.no", 2, exp_split_no),
                    ("split.count", 2, total_shards),
                    ("split.tensors.count", 5, total_tensors_all),
                ]
                ple_meta = [{
                    "name": out_ple_tensor_name,
                    "dims": ple_t["dims"],
                    "out_type": ple_t["type"],
                    "out_nbytes": ple_t["nbytes"],
                }]

                def write_ple_payload(out_f, _rec: dict) -> int:
                    pos = ple_data_offset + ple_t["off"]
                    end = pos + ple_t["nbytes"]
                    written_b = 0
                    while pos < end:
                        nxt = min(pos + copy_chunk, end)
                        chunk = ple_open.read_slice(pos, nxt)
                        out_f.write(chunk)
                        written_b += len(chunk)
                        pos = nxt
                    return written_b

                print(f"[VTQ] Writing header-aligned PLE shard {total_shards}/{total_shards}: {ple_name}...")
                write_gguf_shard(ple_dst, ple_out_kvs, ple_meta, write_ple_payload, align=ple_align)
                ple_out_bytes = ple_dst.stat().st_size
                ple_was_materialized = True

            if ple_was_materialized:
                if ple_open.f_obj is not None:
                    _copy_security_metadata_from_fd(
                        ple_open.f_obj.fileno(),
                        ple_dst,
                        ref_desc=ple_verified_target,
                        freeze_inherited=True,
                    )
                    materialized_ple_names.add(ple_name)
                elif ple_verified_target.is_file() and not _is_reparse_or_symlink(ple_verified_target):
                    _copy_security_metadata(ple_verified_target, ple_dst, freeze_inherited=True)
                    materialized_ple_names.add(ple_name)

            shard_manifest.append({
                "file": ple_name,
                "version_path": f".vtq_versions/{ver_id}/{ple_name}",
                "bytes": ple_out_bytes,
                "tensors": 1,
                "shared_ple": (
                    ple_verified_target.name
                    if (auto_ple_from_src and ple_verified_target is not None)
                    else ple_path.name
                ),
            })

        created_links = []
        copied_aux = []
        for link_name, target_p in [("KO-DMTP-v3", resolved_dmtp_target), ("qwen4_ko_vocab64k_ids.txt", resolved_vocab_target)]:
            if target_p is not None:
                resolved_tp = target_p
                if not resolved_tp.exists():
                    raise FileNotFoundError(f"Pinned optional link target disappeared during conversion: {resolved_tp}")
                need_copy = (".vtq_versions" in resolved_tp.parts)
                if not need_copy:
                    try:
                        os.symlink(str(resolved_tp), stage_dir / link_name, target_is_directory=resolved_tp.is_dir())
                        created_links.append(link_name)
                    except OSError as sym_err:
                        if getattr(sym_err, "winerror", None) == 1314:
                            need_copy = True
                        else:
                            raise
                if need_copy:
                    if resolved_tp.is_dir():
                        _copy_tree_preserving_security(resolved_tp, stage_dir / link_name)
                        materialized_ple_names.add(link_name)
                    else:
                        _copy_regular_file_via_open_fd(resolved_tp, stage_dir / link_name, freeze_inherited=True)
                        materialized_ple_names.add(link_name)
                    copied_aux.append(link_name)

        total_core_bytes = sum(r["out_nbytes"] for r in planned)
        trunk_records = [r for r in planned if not _matches_preserve_prefix(r["name"], preserve_prefixes)]
        trunk_bytes = sum(r["out_nbytes"] for r in trunk_records)
        trunk_params = sum((math.prod(r["dims"]) if r["dims"] else 1) for r in trunk_records)
        gu_out_names = sorted(
            {
                GGML_TYPE_NAMES.get(r["out_type"], f"ggml_type={r['out_type']}")
                for r in trunk_records
                if _is_moe_gu_tensor(r["name"])
            }
        )
        dn_out_names = sorted(
            {
                GGML_TYPE_NAMES.get(r["out_type"], f"ggml_type={r['out_type']}")
                for r in trunk_records
                if _is_moe_dn_tensor(r["name"])
            }
        )
        dense_out_names = sorted(
            {
                GGML_TYPE_NAMES.get(r["out_type"], f"ggml_type={r['out_type']}")
                for r in trunk_records
                if (_is_dense_gu_tensor(r["name"]) or _is_dense_dn_tensor(r["name"])) and r["out_type"] in VTQ_INFO
            }
        )
        is_vtq_11 = bool(use_imatrix or use_knapsack or args.include_dense)
        serving_entry_rel = f".vtq_versions/{ver_id}/{shard_manifest[0]['file']}"
        manifest = {
            "model": model_prefix,
            "format": (
                "VTQ 1.1 (Apache-2.0, Volta sm_70 Native)"
                if is_vtq_11
                else "VTQ 1.0 (Apache-2.0, Volta sm_70 Native)"
            ),
            "version_id": ver_id,
            "version_dir": f".vtq_versions/{ver_id}",
            "serving_entrypoint": serving_entry_rel,
            "tier": (f"{args.target_bpw:g}bpw" if args.target_bpw is not None else args.tier),
            "source_types": sorted(src_types_seen),
            "preserved_prefixes": list(preserve_prefixes),
            "recipe": {
                "moe_gate_up": "+".join(gu_out_names) if gu_out_names else "passthrough",
                "moe_down": "+".join(dn_out_names) if dn_out_names else "passthrough",
                **({"dense_linear": "+".join(dense_out_names)} if dense_out_names else {}),
            },
            **(
                {
                    "imatrix": {
                        "enabled": True,
                        "file": imatrix_path.name if imatrix_path is not None else "",
                        "matched_tensors": imatrix_matched_cnt,
                        "fallback_tensors": imatrix_fallback_cnt,
                    }
                }
                if use_imatrix
                else {}
            ),
            **({"knapsack": knapsack_summary} if knapsack_summary is not None else {}),
            "trunk_core_params": trunk_params,
            "trunk_core_bytes": trunk_bytes,
            "trunk_core_gb": round(trunk_bytes / 1e9, 3),
            "trunk_effective_bpw": round((trunk_bytes * 8.0) / max(1, trunk_params), 4),
            "total_core_bytes": total_core_bytes,
            "total_core_gb": round(total_core_bytes / 1e9, 3),
            "encode_sec": round(dt_enc_total, 2),
            "total_sec": round(time.time() - t_start, 2),
            "sqnr_db": {
                "gu": {
                    "count": len(sqnr_gu),
                    "mean_db": round(sum(sqnr_gu) / max(1, len(sqnr_gu)), 3) if sqnr_gu else 0.0,
                    "min_db": round(min(sqnr_gu), 3) if sqnr_gu else 0.0,
                    "max_db": round(max(sqnr_gu), 3) if sqnr_gu else 0.0,
                },
                "dn": {
                    "count": len(sqnr_dn),
                    "mean_db": round(sum(sqnr_dn) / max(1, len(sqnr_dn)), 3) if sqnr_dn else 0.0,
                    "min_db": round(min(sqnr_dn), 3) if sqnr_dn else 0.0,
                    "max_db": round(max(sqnr_dn), 3) if sqnr_dn else 0.0,
                },
            },
            "shards": shard_manifest,
            "links": created_links,
            **({"copied_aux": copied_aux} if copied_aux else {}),
        }
        (stage_dir / mf_name).write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        for sh in opened_sources:
            sh.close()
        opened_sources.clear()
        open_by_path.clear()
        if ple_open is not None:
            ple_open.close()
            ple_open = None
        lease_stack.close()

        published_ver_dir = _publish_staged_files(
            stage_dir,
            out_dir,
            model_prefix,
            mf_name,
            ver_id,
            requested_links,
            preserve_stage_state,
            keep_versions=args.keep_versions,
            exclude_template_files=materialized_ple_names,
        )
        publish_ok = True
        print(
            f"[VTQ] DONE in {manifest['total_sec']:.2f}s -> {out_dir / mf_name} "
            f"(serving entrypoint: {published_ver_dir / shard_manifest[0]['file']})"
        )
    finally:
        for sh in opened_sources:
            sh.close()
        if ple_open is not None:
            ple_open.close()
        lease_stack.close()
        if not publish_ok and stage_dir is not None and not preserve_stage_state["keep"]:
            try:
                shutil.rmtree(stage_dir, onerror=_make_bounded_rmtree_onerror(stage_dir))
            except OSError:
                shutil.rmtree(stage_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
