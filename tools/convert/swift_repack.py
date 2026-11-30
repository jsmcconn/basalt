#!/usr/bin/env python3
"""Isolate Flash-Next pack precision changes; keep every unrelated tensor/section unchanged.

Source checkpoint must match the pack's original publisher manifest. No runtime changes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_file import ModelFile, ModelWriter, Stream, HEADER_BYTES
import checkpoint as C
import model_sections as S

PLE = "per_layer_token_embd.weight"


def blocks(path, offset, size):
    with open(path, "rb") as f:
        f.seek(offset)
        while size:
            b = f.read(min(size, 64 << 20))
            if not b:
                raise IOError(f"short read: {path}")
            yield b
            size -= len(b)


def digest(path, offset, size):
    h = hashlib.sha256()
    for b in blocks(path, offset, size):
        h.update(b)
    return h.hexdigest()


def bf16_table(ple):
    for path, off, rows in ple.shards:
        yield from blocks(path, off, rows * S.PLE_DIM * 2)


def verify_ple_order(base, info, ple):
    """Check samples in every shard against the existing Q8 rows before changing precision."""
    row_bytes = S.PLE_DIM // 32 * 34
    at = 0
    with open(base.path, "rb") as f:
        for path, off, rows in ple.shards:
            for row in sorted({0, rows // 2, rows - 1}):
                src = np.fromfile(path, dtype="<u2", count=S.PLE_DIM, offset=off + row*S.PLE_DIM*2)
                expected = S.q8_0(S._bf16_to_f32(src))
                f.seek(base.section("gguf")[0] + info["offset"] + (at + row)*row_bytes)
                if f.read(row_bytes) != expected:
                    raise S.ConvertError(f"PLE source differs at row {at + row}")
            at += rows
    if [S.PLE_DIM, at] != info["shape"]:
        raise S.ConvertError("PLE source shape differs")


# Reproduce the Q6_K quantizer of the original Swift pack (d19a7e37).
# Later conversion changes can move a rounding tie by one code; use the historical
# implementation only to verify the old control, never to produce the Q8 candidate.
def original_q6_k(x: np.ndarray) -> bytes:
    """Q6_K blocks of 256 over a float32 array (length a multiple of 256): per 16-value group the least-squares
    scale from the signed-max starting grid, 8-bit group scales against one fp16 super-scale, values re-rounded
    against the scales as stored. The layout is ggml block_q6_K."""
    nb = x.size // S.Q6K_BLOCK
    x = np.ascontiguousarray(x, dtype=np.float32).reshape(nb, 16, 16)
    with np.errstate(divide="ignore", invalid="ignore"):
        mx = np.take_along_axis(x, np.abs(x).argmax(-1)[..., None], -1)[..., 0]
        start = np.where(mx != 0, -32.0 / np.where(mx == 0, 1, mx), 0.0)
        l = np.clip(np.rint(x * start[..., None]), -32, 31)
        den, num = (l * l).sum(-1), (x * l).sum(-1)
        scale = np.where(den > 0, num / np.where(den == 0, 1, den), 0.0)
        smax = np.take_along_axis(scale, np.abs(scale).argmax(-1)[..., None], -1)[..., 0]
        d = smax / 127.0
        d16 = d.astype(np.float16)
        sc = np.clip(np.rint(scale / np.where(d == 0, 1, d)[..., None]), -128, 127)
        eff = d16.astype(np.float32)[..., None] * sc
        q = np.where(eff[..., None] != 0, np.rint(x / np.where(eff == 0, 1, eff)[..., None]), 0)
    q = np.clip(q, -32, 31).astype(np.int32) + 32
    q = q.reshape(nb, 2, 4, 32)
    ql = np.empty((nb, 2, 64), np.uint8)
    ql[..., :32] = (q[:, :, 0] & 15) | ((q[:, :, 2] & 15) << 4)
    ql[..., 32:] = (q[:, :, 1] & 15) | ((q[:, :, 3] & 15) << 4)
    qh = (q[:, :, 0] >> 4) | ((q[:, :, 1] >> 4) << 2) | ((q[:, :, 2] >> 4) << 4) | ((q[:, :, 3] >> 4) << 6)
    out = np.empty((nb, S.Q6K_BYTES), np.uint8)
    out[:, 0:128] = ql.reshape(nb, 128)
    out[:, 128:192] = qh.astype(np.uint8).reshape(nb, 64)
    out[:, 192:208] = sc.astype(np.int8).view(np.uint8).reshape(nb, 16)
    out[:, 208:210] = d16.view(np.uint8).reshape(nb, 2)
    return out.tobytes()


def verify_dense_source(base, info, dense, name):
    """Check sampled rows in existing pack against BF16 source, with the same layout transform."""
    job = next(dense.jobs(name))
    src, ne0, ne1, _, _, kind, first, _ = job
    if src["kind"] != "bf16" or list(info["shape"]) != [ne0, ne1]:
        raise S.ConvertError(f"{name}: expected original BF16 projection of matching shape")
    ty = info["type"]
    rb = ne0 // 256 * 210 if ty == "Q6_K" else ne0 // 32 * 34
    with open(base.path, "rb") as f:
        for row in sorted({0, ne1 // 2, ne1 - 1}):
            if ty == "Q6_K":
                idx = np.array([row])
                if kind == "rows":
                    idx = S.gdn_index(ne1, first)[idx]
                x = C._source_rows(src, ne0, ne1, idx)
                if kind == "cols":
                    x = x[:, S.gdn_index(ne0, 0)]
                wanted = original_q6_k(x)
            else:
                wanted = C._mat_job((src, ne0, ne1, row, 1, kind, first, ty))
            f.seek(base.section("gguf")[0] + info["offset"] + row*rb)
            if wanted != f.read(rb):
                raise S.ConvertError(f"{name}: source differs from existing {ty} at row {row}")


def repack(base_path: Path, source: Path, out: Path, bf16_ple: bool, q8_dense: bool, workers: int):
    if not (bf16_ple or q8_dense) or out.exists():
        raise ValueError("choose at least one change and a new output path")
    base = ModelFile(str(base_path))
    meta = json.loads(base.read("meta"))
    if meta["gguf_kv"]["general.architecture"] != "qwen4exp":
        raise S.ConvertError("only Flash-Next packs are supported")
    old = meta["tensors"]
    ck = C.Checkpoint(source)
    new = {n: dict(info) for n, info in old.items()}
    gg_off, _ = base.section("gguf")
    order = sorted(old, key=lambda n: old[n]["offset"])
    replacements = {}
    if bf16_ple:
        ple = C.PleBf16(ck)
        if old[PLE]["type"] != "Q8_0":
            raise S.ConvertError("expected a Q8_0 PLE table")
        verify_ple_order(base, old[PLE], ple)
        count = ple.rows * S.PLE_DIM * 2
        replacements[PLE] = Stream(count, bf16_table(ple))
        new[PLE].update(type="BF16", type_id=30, bytes=count)
        records = meta["conversions"]["tensors"]
        meta["conversions"]["tensors"] = [x for x in records if x["name"] != PLE]
        meta["conversions"]["tensors"].append({"name": PLE, "src_type": "BF16", "dst_type": "BF16",
                                                  "method": "numeric shard order, raw bytes unchanged"})
    partial = out.with_suffix(out.suffix + ".partial")
    if partial.exists():
        raise FileExistsError(partial)
    with multiprocessing.Pool(workers) as pool:
        if q8_dense:
            dense = C.CheckpointDense(ck, q6k=False)
            for n in order:
                if old[n]["type"] != "Q6_K":
                    continue
                verify_dense_source(base, old[n], dense, n)
                t = dense.tensors[n]
                if t.type_name != "Q8_0":
                    raise S.ConvertError(f"{n}: unexpected destination {t.type_name}")
                new[n].update(type="Q8_0", type_id=8, bytes=t.expected_bytes())
                replacements[n] = Stream(t.expected_bytes(), dense.chunks(n, pool))
            if not any(n != PLE for n in replacements):
                raise S.ConvertError("no Q6_K dense tensors")
            meta["checkpoint"]["dense"]["projections"] = "Q8_0"
            meta["gguf_kv"]["general.file_type"] = 7
        print(f"changing {len(replacements)} tensors, others copied byte-for-byte", flush=True)
        w = ModelWriter(str(partial))
        try:
            for name in base.names():
                if name == "meta":
                    continue
                if name == "gguf":
                    parts = [replacements[n] if n in replacements else
                             (base.path, gg_off + old[n]["offset"], old[n]["bytes"]) for n in order]
                    for n, off in zip(order, w.add_parts(name, parts)):
                        new[n]["offset"] = off
                else:
                    off, size = base.section(name)
                    w.add_file(name, base.path, off, size)
                    if w.entries[-1][3] != base.sections[name][2]:
                        raise S.ConvertError(f"{name}: original section digest differs")
                print(f"wrote {name}", flush=True)
            meta["tensors"] = new
            meta["converter"] = {"tool": "tools/convert/swift_repack.py"}
            meta["swift_repack"] = {"original_header_sha256": digest(base.path, 0, HEADER_BYTES),
                                     "bf16_ple": bf16_ple, "q8_dense": q8_dense,
                                     "changed_tensors": sorted(replacements)}
            w.add_bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
            w.close()
        except BaseException:
            w.f.close()
            raise
    candidate = ModelFile(str(partial))
    for name in candidate.names():
        if not candidate.verify(name):
            raise S.ConvertError(f"{name}: candidate section digest mismatch")
        print(f"verified {name}", flush=True)
    # Verify every unchanged tensor's raw bytes, even where its offset has moved.
    dst_off, _ = candidate.section("gguf")
    for n in order:
        if n in replacements:
            continue
        a, b = old[n], new[n]
        if digest(base.path, gg_off + a["offset"], a["bytes"]) != digest(candidate.path, dst_off + b["offset"], b["bytes"]):
            raise S.ConvertError(f"{n}: unchanged tensor bytes differ")
    if q8_dense:
        for n in replacements:
            if n != PLE:
                verify_dense_source(candidate, new[n], dense, n)
    if bf16_ple:
        h = hashlib.sha256()
        for b in bf16_table(ple):
            h.update(b)
        if h.hexdigest() != digest(candidate.path, dst_off+new[PLE]["offset"], new[PLE]["bytes"]):
            raise S.ConvertError("BF16 PLE bytes differ from source")
    os.replace(partial, out)
    print(f"verified unchanged tensors and selected precision changes: {out}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", required=True, type=Path)
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--bf16-ple", action="store_true")
    ap.add_argument("--q8-dense", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    repack(a.base, a.checkpoint, a.out, a.bf16_ple, a.q8_dense, a.workers)
