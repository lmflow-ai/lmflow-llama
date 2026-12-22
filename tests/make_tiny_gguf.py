#!/usr/bin/env python3
"""Generate a minimal, deterministic GGUF v3 Llama model (~75 KiB) for offline CI tests.

Uses only the Python standard library (zero pip dependencies) and writes a valid
1-layer Llama architecture model loadable by llama.cpp b13602+ on CPU/Metal/Vulkan.
"""

from __future__ import annotations

import math
import pathlib
import struct
import sys

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGNMENT = 32

# GGUF metadata value types
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

# GGML tensor type
GGML_TYPE_F32 = 0


def pack_string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def pack_kv_str(key: str, val: str) -> bytes:
    return pack_string(key) + struct.pack("<I", GGUF_TYPE_STRING) + pack_string(val)


def pack_kv_u32(key: str, val: int) -> bytes:
    return pack_string(key) + struct.pack("<II", GGUF_TYPE_UINT32, val)


def pack_kv_f32(key: str, val: float) -> bytes:
    return pack_string(key) + struct.pack("<If", GGUF_TYPE_FLOAT32, val)


def pack_kv_str_array(key: str, vals: list[str]) -> bytes:
    body = b"".join(pack_string(v) for v in vals)
    return (
        pack_string(key)
        + struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_STRING, len(vals))
        + body
    )


def pack_kv_f32_array(key: str, vals: list[float]) -> bytes:
    body = struct.pack(f"<{len(vals)}f", *vals)
    return (
        pack_string(key)
        + struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_FLOAT32, len(vals))
        + body
    )


def pack_kv_i32_array(key: str, vals: list[int]) -> bytes:
    body = struct.pack(f"<{len(vals)}i", *vals)
    return (
        pack_string(key)
        + struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_INT32, len(vals))
        + body
    )


def align_up(n: int, align: int = GGUF_ALIGNMENT) -> int:
    return (n + align - 1) // align * align


def make_weights(count: int, seed: int, scale: float = 0.05) -> list[float]:
    # Deterministic small pseudo-random values without external deps.
    out = []
    x = seed & 0xFFFFFFFF
    for _ in range(count):
        x = (1664525 * x + 1013904223) & 0xFFFFFFFF
        v = ((x / 0xFFFFFFFF) * 2.0 - 1.0) * scale
        out.append(v)
    return out


def build_tiny_gguf(out_path: pathlib.Path) -> None:
    n_embd = 32
    n_ff = 64
    n_head = 2
    n_head_kv = 2
    n_layer = 1
    n_ctx = 128

    # Standard SentencePiece vocab layout:
    #   0: <unk> (type 2), 1: <s> (type 3), 2: </s> (type 3)
    #   3..258: <0x00>..<0xFF> byte-fallback tokens (type 6 = BYTE)
    #   259..319: printable words & characters (type 1 = NORMAL)
    special = ["<unk>", "<s>", "</s>"]
    byte_tokens = [f"<0x{b:02X}>" for b in range(256)]
    normal_words = [
        "▁hello", "▁world", "▁lmflow", "▁llama", "▁vision",
        "▁audio", "▁scene", "▁stream", "▁token", "▁edge",
        "▁ok", "▁yes", "▁no", "▁the", "▁is",
        "▁a", "▁in", "▁on", "▁to", "▁of",
        "▁and", "▁for", "▁with", "▁ready", "▁fast",
        "▁local", "▁model", "▁detected", "▁person", "▁",
    ]
    for ch in "abcdefghijklmnopqrstuvwxyz0123456789.,!?:-/":
        if len(special) + len(byte_tokens) + len(normal_words) >= 320:
            break
        normal_words.append(ch)

    words = special + byte_tokens + normal_words
    n_vocab = len(words)
    assert n_vocab == 320

    scores = [0.0] * n_vocab
    token_types = [2, 3, 3] + [6] * 256 + [1] * len(normal_words)

    kvs = [
        pack_kv_str("general.architecture", "llama"),
        pack_kv_str("general.name", "lmflow-tiny-test-llama"),
        pack_kv_u32("general.file_type", 0),
        pack_kv_u32("llama.context_length", n_ctx),
        pack_kv_u32("llama.embedding_length", n_embd),
        pack_kv_u32("llama.block_count", n_layer),
        pack_kv_u32("llama.feed_forward_length", n_ff),
        pack_kv_u32("llama.attention.head_count", n_head),
        pack_kv_u32("llama.attention.head_count_kv", n_head_kv),
        pack_kv_f32("llama.attention.layer_norm_rms_epsilon", 1e-5),
        pack_kv_u32("llama.rope.dimension_count", n_embd // n_head),
        pack_kv_f32("llama.rope.freq_base", 10000.0),
        pack_kv_str("tokenizer.ggml.model", "llama"),
        pack_kv_str_array("tokenizer.ggml.tokens", words),
        pack_kv_f32_array("tokenizer.ggml.scores", scores),
        pack_kv_i32_array("tokenizer.ggml.token_type", token_types),
        pack_kv_u32("tokenizer.ggml.unknown_token_id", 0),
        pack_kv_u32("tokenizer.ggml.bos_token_id", 1),
        pack_kv_u32("tokenizer.ggml.eos_token_id", 2),
    ]

    # Bias output.weight rows so greedy decoding strongly favors printable normal
    # word tokens (ids 259..288) rather than byte tokens or EOS (id 2).
    out_w = make_weights(n_embd * n_vocab, seed=103, scale=0.04)
    for tok_id in range(259, 288):
        row_start = tok_id * n_embd
        for j in range(n_embd):
            out_w[row_start + j] += 0.35 * math.sin((tok_id + 1) * (j + 1))
    # Suppress special (0..2) and byte-fallback (3..258) tokens in output projection
    for tok_id in range(0, 259):
        row_start = tok_id * n_embd
        for j in range(n_embd):
            out_w[row_start + j] = -0.5

    # GGUF tensor dimensions are in ggml order (ne[0] is fastest-varying).
    tensors: list[tuple[str, tuple[int, ...], list[float]]] = [
        ("token_embd.weight", (n_embd, n_vocab), make_weights(n_embd * n_vocab, 101, 0.1)),
        ("output_norm.weight", (n_embd,), [1.0] * n_embd),
        ("output.weight", (n_embd, n_vocab), out_w),
        ("blk.0.attn_norm.weight", (n_embd,), [1.0] * n_embd),
        ("blk.0.attn_q.weight", (n_embd, n_embd), make_weights(n_embd * n_embd, 201, 0.08)),
        ("blk.0.attn_k.weight", (n_embd, n_embd), make_weights(n_embd * n_embd, 202, 0.08)),
        ("blk.0.attn_v.weight", (n_embd, n_embd), make_weights(n_embd * n_embd, 203, 0.08)),
        ("blk.0.attn_output.weight", (n_embd, n_embd), make_weights(n_embd * n_embd, 204, 0.08)),
        ("blk.0.ffn_norm.weight", (n_embd,), [1.0] * n_embd),
        ("blk.0.ffn_gate.weight", (n_embd, n_ff), make_weights(n_embd * n_ff, 301, 0.08)),
        ("blk.0.ffn_down.weight", (n_ff, n_embd), make_weights(n_ff * n_embd, 302, 0.08)),
        ("blk.0.ffn_up.weight", (n_embd, n_ff), make_weights(n_embd * n_ff, 303, 0.08)),
    ]

    header = bytearray()
    header += GGUF_MAGIC
    header += struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kvs))
    for kv in kvs:
        header += kv

    data_blob = bytearray()
    for name, dims, vals in tensors:
        offset = len(data_blob)
        header += pack_string(name)
        header += struct.pack("<I", len(dims))
        for d in dims:
            header += struct.pack("<Q", d)
        header += struct.pack("<IQ", GGML_TYPE_F32, offset)
        data_blob += struct.pack(f"<{len(vals)}f", *vals)
        pad = align_up(len(data_blob)) - len(data_blob)
        if pad:
            data_blob += b"\x00" * pad

    pad_hdr = align_up(len(header)) - len(header)
    if pad_hdr:
        header += b"\x00" * pad_hdr

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(bytes(header) + bytes(data_blob))


def main() -> int:
    if len(sys.argv) != 2:
        print(f"usage: {sys.argv[0]} <output.gguf>", file=sys.stderr)
        return 2
    out = pathlib.Path(sys.argv[1])
    build_tiny_gguf(out)
    print(f"wrote {out} ({out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
