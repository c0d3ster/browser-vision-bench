"""Pack an FP16 ONNX model for a small download, with its weights stored in 8 bits.

  python scripts/pack8.py public/models/seg-nano-fp16.onnx             # writes seg-nano-fp16.pack8 beside it
  python scripts/pack8.py public/models/seg-nano-fp16.onnx --check     # also writes the model a page rebuilds, to bench it

The page turns the weights back into FP16 before it starts the model, so the model runs as fast as before and needs no 8-bit support.
Rounding to 8 bits loses a little for good: measure the rebuilt model before you ship it. Serve the file with Brotli.

A .pack8 file, little endian:
  4 bytes   length of the header
  header    JSON, padded with spaces: {"format": "pack8", "version": 1, "size", "tensors": [[offset, count, stride, channels], ...]}
  scales    one FP32 for each channel of each tensor
  codes     one signed byte for each weight, -127 to 127
  rest      every other byte of the .onnx, in order

Tensor by tensor, weight i belongs to channel (i // stride) % channels, and is FP16(code * scale) at offset + 2 * i of the .onnx.
"""
import argparse
import json
import struct
from pathlib import Path

import numpy as np

# Smaller tensors are left alone: they save nothing, and biases and norms are the ones that mind.
MIN_WEIGHTS = 4096
# A channel's scale has to pay for itself.
MIN_PER_CHANNEL = 32


def quantize(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray, int] | None:
    """Codes, scales and the channel axis with the smallest error, or None when no axis fits."""
    values = weights.astype(np.float32)
    best = None
    for axis, channels in enumerate(weights.shape):
        if channels < 2 or channels * MIN_PER_CHANNEL > weights.size:
            continue
        others = tuple(i for i in range(weights.ndim) if i != axis)
        scales = (np.abs(values).max(axis=others, keepdims=True) / 127).astype(np.float32)
        scales[scales == 0] = 1
        codes = np.clip(np.rint(values / scales), -127, 127)
        error = float(((codes * scales - values) ** 2).mean())
        if best is None or error < best[0]:
            best = (error, codes.astype(np.int8), scales, axis)
    return best and best[1:]


def pack(model: bytes) -> bytes:
    import onnx

    tensors, scales, codes, rest = [], [], [], []
    position = 0
    for tensor in onnx.load_from_string(model).graph.initializer:
        if tensor.data_type != onnx.TensorProto.FLOAT16 or len(tensor.dims) < 2 or not tensor.raw_data:
            continue
        weights = np.frombuffer(tensor.raw_data, np.float16).reshape(tensor.dims)
        found = quantize(weights) if weights.size >= MIN_WEIGHTS and np.isfinite(weights).all() else None
        if not found:
            continue
        # The weights are in the file as they are, so the rest of it is copied without being understood.
        offset = model.index(tensor.raw_data, position)
        rest.append(model[position:offset])
        position = offset + len(tensor.raw_data)
        tensor_codes, tensor_scales, axis = found
        tensors.append([offset, weights.size, int(np.prod(weights.shape[axis + 1:], dtype=int)), weights.shape[axis]])
        scales.append(tensor_scales.astype('<f4').tobytes())
        codes.append(tensor_codes.tobytes())
    rest.append(model[position:])
    header = json.dumps({'format': 'pack8', 'version': 1, 'size': len(model), 'tensors': tensors}, separators=(',', ':')).encode()
    header += b' ' * (-(len(header) + 4) % 4)
    return b''.join([struct.pack('<I', len(header)), header, *scales, *codes, *rest])


def unpack(packed: bytes) -> bytes:
    """What the page does, for checking."""
    length, = struct.unpack_from('<I', packed)
    header = json.loads(packed[4:4 + length])
    tensors = header['tensors']
    scale_at = 4 + length
    code_at = scale_at + 4 * sum(channels for *_, channels in tensors)
    rest_at = code_at + sum(count for _, count, *_ in tensors)
    model = bytearray(header['size'])
    position = 0
    for offset, count, stride, channels in tensors:
        model[position:offset] = packed[rest_at:rest_at + offset - position]
        rest_at += offset - position
        position = offset + 2 * count
        scales = np.frombuffer(packed, '<f4', channels, scale_at)
        codes = np.frombuffer(packed, np.int8, count, code_at).astype(np.float32)
        model[offset:position] = (codes * scales[np.arange(count) // stride % channels]).astype('<f2').tobytes()
        scale_at += 4 * channels
        code_at += count
    model[position:] = packed[rest_at:]
    return bytes(model)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('model', type=Path)
    parser.add_argument('--check', action='store_true', help='also write <name>-from8.onnx, the model a page rebuilds')
    args = parser.parse_args()
    source = args.model.read_bytes()
    packed = pack(source)
    target = args.model.with_suffix('.pack8')
    target.write_bytes(packed)
    print(f'{target.name}: {len(packed) / 1e6:.1f} MB, from {len(source) / 1e6:.1f} MB, before Brotli')
    if args.check:
        args.model.with_name(f'{args.model.stem}-from8.onnx').write_bytes(unpack(packed))


if __name__ == '__main__':
    main()
