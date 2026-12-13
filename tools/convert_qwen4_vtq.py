#!/usr/bin/env python3
"""Multi-GPU Volta sm_70 Qwen4-35B-A3B VTQ 1.0 GGUF v3 Converter & Sharded Assembler.

Converts golden Q8_0 GGUF masters (e.g. VX-Qwen4-35B-A3B-KO-Q8_0) into VoltaXceed-native VTQ 1.0 GGUF v3
multi-shard models across the 2.2 .. 5.1 bpw ladder (defaulting to the 64 GB NVLink optimal 5.1bpw tier:
VTQ_T5 routed MoE experts + lossless Q8_0 dense + BF16 router/HC/indexer + embedded blk.40 MTP + shared PLE).

Copyright 2026 VTQ Contributors
SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import mmap
import os
import queue
import struct
import threading
import time
from pathlib import Path
import numpy as np

VTQ_INFO = {
    64: ("VTQ_T2",   34),
    65: ("VTQ_T2P5", 42),
    66: ("VTQ_T3",   50),
    67: ("VTQ_T3P5", 58),
    68: ("VTQ_T4",   66),
    69: ("VTQ_T5",   82),
}

TIERS = {
    "2.2bpw": {"gu": 64, "dn": 64},
    "2.8bpw": {"gu": 65, "dn": 66},
    "3.4bpw": {"gu": 66, "dn": 67},
    "3.7bpw": {"gu": 67, "dn": 67},
    "4.2bpw": {"gu": 68, "dn": 68},
    "4.5bpw": {"gu": 68, "dn": 69},
    "5.1bpw": {"gu": 69, "dn": 69},  # 64 GB 4x V100 NVLink optimal Q8-grade lossless tier (24.53 GB core)
}

GGUF_ALIGN = 32
MAX_SHARD_BYTES = 19_850_000_000  # ~19.85 GB per shard (matches VX-Qwen4 3-shard layout)


def align_up(v: int, a: int = GGUF_ALIGN) -> int:
    return (v + a - 1) & ~(a - 1)


def ggml_nbytes(dims: tuple[int, ...], ttype: int) -> int:
    n = 1
    for d in dims:
        n *= d
    if ttype == 0:   return n * 4                 # F32
    if ttype in (1, 30): return n * 2             # F16, BF16
    if ttype == 8:   return (n // 32) * 34        # Q8_0
    if ttype == 20:  return (n // 32) * 18        # IQ4_NL
    if ttype in VTQ_INFO:
        assert n % 128 == 0, f"VTQ tensor n={n} not divisible by 128"
        return (n // 128) * VTQ_INFO[ttype][1]
    raise ValueError(f"Unsupported GGUF tensor type {ttype}")


def parse_gguf(path: str):
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"Not a GGUF file: {path}")
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

        def rstr() -> str:
            ln = struct.unpack("<Q", f.read(8))[0]
            return f.read(ln).decode("utf-8")

        def rval(vt: int):
            if vt == 0: return struct.unpack("<B", f.read(1))[0]
            if vt == 1: return struct.unpack("<b", f.read(1))[0]
            if vt == 2: return struct.unpack("<H", f.read(2))[0]
            if vt == 3: return struct.unpack("<h", f.read(2))[0]
            if vt == 4: return struct.unpack("<I", f.read(4))[0]
            if vt == 5: return struct.unpack("<i", f.read(4))[0]
            if vt == 6: return struct.unpack("<f", f.read(4))[0]
            if vt == 7: return bool(struct.unpack("<B", f.read(1))[0])
            if vt == 8: return rstr()
            if vt == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                return (et, [rval(et) for _ in range(cnt)])
            if vt == 10: return struct.unpack("<Q", f.read(8))[0]
            if vt == 11: return struct.unpack("<q", f.read(8))[0]
            if vt == 12: return struct.unpack("<d", f.read(8))[0]
            raise ValueError(f"Unknown GGUF kv type {vt}")

        kvs = []
        for _ in range(n_kv):
            k = rstr()
            vt = struct.unpack("<I", f.read(4))[0]
            kvs.append((k, vt, rval(vt)))

        tensors = []
        for _ in range(n_tensors):
            name = rstr()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            tt, off = struct.unpack("<IQ", f.read(12))
            tensors.append({"name": name, "dims": dims, "type": tt, "off": off, "nbytes": ggml_nbytes(dims, tt)})

        align = GGUF_ALIGN
        for k, _, v in kvs:
            if k == "general.alignment":
                align = int(v)
        data_offset = align_up(f.tell(), align)
    return ver, kvs, tensors, data_offset, align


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


def write_gguf_shard(path: Path, kvs: list, tensors_meta: list, payload_fn, align: int = GGUF_ALIGN):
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
    data_start = align_up(len(hdr_bytes), align)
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
            buf = payload_fn(t)
            assert len(buf) == t["out_nbytes"], f"Size mismatch {t['name']}: {len(buf)} != {t['out_nbytes']}"
            out.write(buf)
            written += len(buf)


def classify_qwen4_tensor(name: str, src_type: int, dims: tuple[int, ...], tier_cfg: dict) -> int:
    # Keep embedded MTP (blk.40.*) untouched as in VX-Qwen4 reference manifests!
    if name.startswith("blk.40."):
        return src_type
    if src_type == 8 and dims and (dims[0] % 128 == 0):
        if name.endswith(".ffn_gate_exps.weight") or name.endswith(".ffn_up_exps.weight"):
            return tier_cfg["gu"]
        if name.endswith(".ffn_down_exps.weight"):
            return tier_cfg["dn"]
    return src_type


def main():
    ap = argparse.ArgumentParser(description="Convert Qwen4 Q8_0 GGUF -> Volta-Native VTQ GGUF v3")
    ap.add_argument("--src", required=True, help="Path to VX-Qwen4-35B-A3B-KO-Q8_0-00001-of-00002.gguf")
    ap.add_argument("--lib", required=True, help="Path to compiled libvtq_enc.so")
    ap.add_argument("--out-dir", required=True, help="Output directory for VX-Qwen4-35B-A3B-KO-VTQ-<tier>")
    ap.add_argument("--tier", default="5.1bpw", choices=list(TIERS.keys()))
    ap.add_argument("--gpus", default="0,1,2,3", help="Comma-separated visible GPU indices (0-based inside CUDA_VISIBLE_DEVICES)")
    ap.add_argument("--ple-gguf", default=os.environ.get("VTQ_PLE_GGUF", ""),
                    help="Optional path to external shared PLE GGUF shard to symlink as the final shard")
    ap.add_argument("--dmtp-dir", default=os.environ.get("VTQ_DMTP_DIR", ""),
                    help="Optional path to external drafter directory to symlink into --out-dir")
    ap.add_argument("--vocab-link", default=os.environ.get("VTQ_VOCAB_FILE", ""),
                    help="Optional path to subset vocab IDs file to symlink into --out-dir")
    args = ap.parse_args()

    t_start = time.time()
    lib = ctypes.CDLL(args.lib)
    lib.vtq128_encode_q8_0.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int64,
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_double),
    ]
    lib.vtq128_encode_q8_0.restype = ctypes.c_int

    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    tier_cfg = TIERS[args.tier]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_prefix = out_dir.name

    print(f"[VTQ] Parsing source GGUF: {args.src}")
    ver, kvs, tensors, data_offset, align = parse_gguf(args.src)
    print(f"[VTQ] Loaded {len(tensors)} tensors (GGUF v{ver}, data_offset={data_offset}, align={align})")

    jobs = []
    planned = []
    for t in tensors:
        out_t = classify_qwen4_tensor(t["name"], t["type"], t["dims"], tier_cfg)
        out_nb = ggml_nbytes(t["dims"], out_t)
        rec = dict(t)
        rec["out_type"] = out_t
        rec["out_nbytes"] = out_nb
        planned.append(rec)
        if out_t != t["type"]:
            jobs.append(rec)

    print(f"[VTQ] Encoding {len(jobs)} routed MoE tensors to {args.tier} across {len(gpu_ids)} Volta GPUs {gpu_ids}...")
    encoded_blobs: dict[str, bytes] = {}
    sqnr_gu, sqnr_dn = [], []
    mu = threading.Lock()
    q_jobs: queue.Queue = queue.Queue()
    for jb in jobs:
        q_jobs.put(jb)

    src_f = open(args.src, "rb")
    src_mm = mmap.mmap(src_f.fileno(), 0, access=mmap.ACCESS_READ)
    src_np = np.frombuffer(src_mm, dtype=np.uint8)
    src_base_addr = int(src_np.ctypes.data)
    errors = []

    def worker(gid: int):
        while True:
            try:
                jb = q_jobs.get_nowait()
            except queue.Empty:
                return
            try:
                off0 = data_offset + jb["off"]
                n_elems = 1
                for d in jb["dims"]:
                    n_elems *= d
                n_blocks = n_elems // 128
                out_buf = ctypes.create_string_buffer(jb["out_nbytes"])
                sqnr_c = ctypes.c_double(0.0)
                rc = lib.vtq128_encode_q8_0(
                    gid, jb["out_type"], ctypes.c_void_p(src_base_addr + off0), n_blocks,
                    ctypes.addressof(out_buf), ctypes.byref(sqnr_c),
                )
                if rc != 0:
                    raise RuntimeError(f"vtq128_encode_q8_0 failed on {jb['name']} gpu={gid} rc={rc}")
                db = float(sqnr_c.value)
                with mu:
                    encoded_blobs[jb["name"]] = out_buf.raw
                    if jb["name"].endswith(".ffn_down_exps.weight"):
                        sqnr_dn.append(db)
                    else:
                        sqnr_gu.append(db)
                    done = len(encoded_blobs)
                    if done % 10 == 0 or done == len(jobs):
                        print(f"  [{done:3d}/{len(jobs)}] {jb['name']} -> {VTQ_INFO[jb['out_type']][0]} | SQNR={db:.3f} dB", flush=True)
            except Exception as ex:
                with mu:
                    errors.append(str(ex))
                return
            finally:
                q_jobs.task_done()

    t_enc0 = time.time()
    threads = [threading.Thread(target=worker, args=(g,)) for g in gpu_ids]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    if errors:
        raise RuntimeError("Encoding failed: " + "; ".join(errors))
    dt_enc = time.time() - t_enc0
    print(f"[VTQ] Encoded all {len(jobs)} MoE tensors in {dt_enc:.2f}s! "
          f"(mean SQNR: gate/up={sum(sqnr_gu)/max(1,len(sqnr_gu)):.3f} dB, down={sum(sqnr_dn)/max(1,len(sqnr_dn)):.3f} dB)")

    # Partition planned tensors into shards <= MAX_SHARD_BYTES (+ external PLE symlink as final shard if present)
    has_ple = bool(args.ple_gguf) and os.path.exists(args.ple_gguf)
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

    # Filter split.* metadata from source KVs and inject clean split headers per shard
    base_kvs = [(k, vt, v) for (k, vt, v) in kvs if not k.startswith("split.")]

    def get_payload(rec: dict) -> bytes | memoryview:
        if rec["name"] in encoded_blobs:
            return encoded_blobs[rec["name"]]
        off0 = data_offset + rec["off"]
        return memoryview(src_mm)[off0 : off0 + rec["nbytes"]]

    shard_manifest = []
    for s_idx, s_tensors in enumerate(core_shards):
        s_file = out_dir / f"{model_prefix}-{s_idx+1:05d}-of-{total_shards:05d}.gguf"
        s_kvs = list(base_kvs) + [
            ("split.no", 2, s_idx),
            ("split.count", 2, total_shards),
            ("split.tensors.count", 5, total_tensors_all),
        ]
        print(f"[VTQ] Writing shard {s_idx+1}/{total_shards}: {s_file.name} ({len(s_tensors)} tensors)...")
        write_gguf_shard(s_file, s_kvs, s_tensors, get_payload, align=align)
        shard_manifest.append({"file": s_file.name, "bytes": s_file.stat().st_size, "tensors": len(s_tensors)})

    if has_ple:
        ple_dst = out_dir / f"{model_prefix}-{total_shards:05d}-of-{total_shards:05d}.gguf"
        if ple_dst.is_symlink() or ple_dst.exists():
            ple_dst.unlink()
        os.symlink(args.ple_gguf, ple_dst)
        shard_manifest.append({
            "file": ple_dst.name,
            "bytes": os.path.getsize(args.ple_gguf),
            "tensors": 1,
            "symlink": args.ple_gguf,
        })

    for link_name, target in [("KO-DMTP-v3", args.dmtp_dir), ("qwen4_ko_vocab64k_ids.txt", args.vocab_link)]:
        if target and os.path.exists(target):
            lp = out_dir / link_name
            if lp.is_symlink() or lp.exists():
                lp.unlink()
            os.symlink(target, lp)

    total_core_bytes = sum(r["out_nbytes"] for r in planned)
    trunk_bytes = sum(r["out_nbytes"] for r in planned if not r["name"].startswith("blk.40."))
    trunk_params = sum((math.prod(r["dims"]) if r["dims"] else 1) for r in planned if not r["name"].startswith("blk.40."))
    manifest = {
        "model": model_prefix,
        "format": "VTQ 1.0 (Apache-2.0, Volta sm_70 Native)",
        "tier": args.tier,
        "recipe": {
            "moe_gate_up": VTQ_INFO[tier_cfg["gu"]][0],
            "moe_down": VTQ_INFO[tier_cfg["dn"]][0],
            "dense_proj": "Q8_0 (KO-LoRA m=0.15 merged)",
            "router_hc_indexer": "BF16",
            "embedded_mtp": "blk.40 Q8_0 dense + IQ4_NL experts (@embedded)",
            "ple": "IQ4_NL (shared 11.52 GB RAM-resident shard)",
        },
        "trunk_core_params": trunk_params,
        "trunk_core_bytes": trunk_bytes,
        "trunk_core_gb": round(trunk_bytes / 1e9, 3),
        "trunk_effective_bpw": round((trunk_bytes * 8.0) / max(1, trunk_params), 4),
        "total_core_bytes": total_core_bytes,
        "total_core_gb": round(total_core_bytes / 1e9, 3),
        "encode_sec": round(dt_enc, 2),
        "total_sec": round(time.time() - t_start, 2),
        "sqnr_db": {
            "gu": {"count": len(sqnr_gu), "mean_db": round(sum(sqnr_gu)/max(1,len(sqnr_gu)), 3), "min_db": round(min(sqnr_gu), 3), "max_db": round(max(sqnr_gu), 3)},
            "dn": {"count": len(sqnr_dn), "mean_db": round(sum(sqnr_dn)/max(1,len(sqnr_dn)), 3), "min_db": round(min(sqnr_dn), 3), "max_db": round(max(sqnr_dn), 3)},
        },
        "shards": shard_manifest,
    }
    mf_path = out_dir / f"{model_prefix}.manifest.json"
    mf_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    del src_np
    src_mm.close()
    src_f.close()
    print(f"[VTQ] DONE in {manifest['total_sec']:.2f}s -> {mf_path}")


if __name__ == "__main__":
    main()
