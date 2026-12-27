# xq/python/xq/manifest.py
"""XQ v2.1 Portable Manifest (`xq_manifest.json`) for Mixed-Precision Dense & MoE Models."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import tempfile
from typing import Any, Dict, List, Optional


@dataclasses.dataclass
class XQTensorEntry:
    name: str
    codec: str            # "VXQ" | "ATXQ" | "AXQ-FP8" | "HXQ-FP8" | "BXQ-NVFP4" | "BXQ-MXFP6" | "BXQ-MXFP8" | "BF16"
    tier: str             # e.g. "T2.0", "T4.0", "T4.0-Fast", "FP4-HMS", "FP6-E2M3", "FP8-B128"
    shape: List[int]
    scale_mode: str       # "RowF32" | "Blk128F16" | "NVFP4-UE4M3" | "MX-UE8M0"
    rot_in: int           # 1 | 16 | 64 | 128 | 256
    bpw: float
    byte_size: int
    sha256: str = ""
    healed: bool = False
    gptaq: bool = False


@dataclasses.dataclass
class XQManifest:
    format_version: str = "2.1"
    model_id: str = ""
    target_arch: str = "auto"   # "volta" | "turing" | "ampere" | "ada" | "hopper" | "blackwell" | "cpu"
    avg_bpw: float = 0.0
    tensors: List[XQTensorEntry] = dataclasses.field(default_factory=list)
    metadata: Dict[str, Any] = dataclasses.field(default_factory=dict)

    def recompute_summary(self) -> None:
        tot_params = 0
        tot_bits = 0.0
        for t in self.tensors:
            n = 1
            for d in t.shape:
                n *= int(d)
            tot_params += n
            tot_bits += float(t.byte_size) * 8.0
        self.avg_bpw = (tot_bits / tot_params) if tot_params > 0 else 0.0

    def to_dict(self) -> Dict[str, Any]:
        self.recompute_summary()
        return {
            "format_version": self.format_version,
            "model_id": self.model_id,
            "target_arch": self.target_arch,
            "avg_bpw": round(self.avg_bpw, 4),
            "metadata": self.metadata,
            "tensors": [dataclasses.asdict(t) for t in self.tensors],
        }

    def save(self, path: str) -> None:
        payload = json.dumps(self.to_dict(), indent=2)
        abs_path = os.path.abspath(path)
        parent_dir = os.path.dirname(abs_path) or "."
        tmp_path: Optional[str] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=parent_dir,
                prefix=".xq_manifest_",
                suffix=".tmp",
                delete=False,
            ) as f:
                tmp_path = f.name
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, abs_path)
            tmp_path = None
        finally:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    @classmethod
    def load(cls, path: str) -> "XQManifest":
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        m = cls(
            format_version=raw.get("format_version", "2.1"),
            model_id=raw.get("model_id", ""),
            target_arch=raw.get("target_arch", "auto"),
            avg_bpw=float(raw.get("avg_bpw", 0.0)),
            metadata=raw.get("metadata", {}),
            tensors=[XQTensorEntry(**t) for t in raw.get("tensors", [])],
        )
        return m


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
