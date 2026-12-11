"""Exact bit packing of integer codes and serialized-byte accounting for the CDQ groupwise affine format.

Format (frozen across all CDQ / baseline arms of a cell):
  W_q = s * (q - z),  q in {0..2^b-1} per weight, group of `gs` consecutive input channels per output row,
  s: float16 per (row, group), z: integer in {0..2^b-1} per (row, group) packed at b bits,
  codes packed little-endian bitstream (np.packbits bitorder='little') row-major, padded to whole bytes per tensor.
Nonquantized tensors (embeddings, lm_head, norms, biases) are counted at their stored dtype size.
"""
import numpy as np


def pack_codes(q, bits):
    """q: integer array (any shape) with values in [0, 2^bits). Returns uint8 bytes (1-D)."""
    q = np.asarray(q).reshape(-1)
    if q.size and (q.min() < 0 or q.max() >= (1 << bits)):
        raise ValueError("illegal code outside [0, 2^bits)")
    q = q.astype(np.uint16 if bits > 8 else np.uint8)
    shifts = np.arange(bits, dtype=q.dtype)
    bitarr = ((q[:, None] >> shifts[None, :]) & 1).astype(np.uint8)  # [N, bits], LSB first
    return np.packbits(bitarr.reshape(-1), bitorder="little")


def unpack_codes(buf, bits, n):
    bitarr = np.unpackbits(np.asarray(buf, dtype=np.uint8), bitorder="little")[: n * bits].reshape(n, bits)
    w = (1 << np.arange(bits, dtype=np.uint32))
    return (bitarr.astype(np.uint32) * w[None, :]).sum(1).astype(np.uint8 if bits <= 8 else np.uint16)


def packed_nbytes(n, bits):
    return (n * bits + 7) // 8


def tensor_payload_bytes(out_f, in_f, bits, gs):
    """Exact serialized bytes of one quantized [out_f, in_f] tensor in this format."""
    assert in_f % gs == 0, "group size must divide in_features"
    ng = out_f * (in_f // gs)
    return packed_nbytes(out_f * in_f, bits) + 2 * ng + packed_nbytes(ng, bits)


def theoretical_bits_per_weight(bits, gs):
    return bits + (16 + bits) / gs


def pack_tensor(q, s, z, bits):
    """q [out,in] uint8, s [out,G] float, z [out,G] int. Returns dict of bytes (the serialized form)."""
    q = np.asarray(q)
    return {"shape": list(q.shape), "bits": int(bits), "q": pack_codes(q, bits),
            "s": np.asarray(s, dtype=np.float16).reshape(-1).tobytes(), "z": pack_codes(np.asarray(z), bits)}


def unpack_tensor(d):
    out_f, in_f = d["shape"]
    bits = d["bits"]
    q = unpack_codes(d["q"], bits, out_f * in_f).reshape(out_f, in_f)
    s = np.frombuffer(d["s"], dtype=np.float16).reshape(out_f, -1)
    z = unpack_codes(d["z"], bits, s.size).reshape(s.shape)
    return q, s, z


def serialized_nbytes(d):
    return len(d["q"]) + len(d["s"]) + len(d["z"])
