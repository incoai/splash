"""Writers of safetensors checkpoints, GGUF files and weight files."""

import functools
import json
import struct

# model::kWeightFileAlignment: every section of a weight file starts at a multiple.
WEIGHT_FILE_ALIGNMENT = 16384
# The alignment of GGUF tensor data without a general.alignment key.
GGUF_ALIGNMENT = 32
# The GGUF value types (gguf_type) of the values write_gguf encodes.
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10


def weight_file(magic, layer, kind, sections):
    """A weight file: magic, layer and type, then each section at the next boundary."""
    data = bytearray(struct.pack("<8sII", magic.encode(), layer, kind))
    data.extend(bytes(WEIGHT_FILE_ALIGNMENT - len(data)))
    for section in sections:
        data.extend(section)
        data.extend(bytes(-len(data) % WEIGHT_FILE_ALIGNMENT))
    return bytes(data)


def safetensors_bytes(header, payload):
    encoded = json.dumps(header).encode()
    return struct.pack("<Q", len(encoded)) + encoded + payload


def write_safetensors(path, tensors):
    """Writes tensors, name: (shape, dtype, data), in order."""
    header, payload = {}, bytearray()
    for name, (shape, dtype, data) in tensors.items():
        header[name] = {
            "shape": shape,
            "dtype": dtype,
            "data_offsets": [len(payload), len(payload) + len(data)],
        }
        payload.extend(data)
    path.write_bytes(safetensors_bytes(header, payload))


# The bytes of a value of each safetensors dtype a checkpoint's header names.
SAFETENSORS_DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "BF16": 2,
    "F16": 2,
    "I16": 2,
    "U16": 2,
    "F32": 4,
    "I32": 4,
    "U32": 4,
    "F64": 8,
    "I64": 8,
    "U64": 8,
}


def write_safetensors_header(path, tensors):
    """A safetensors header of `tensors`, name: (dtype, shape), without their data."""
    header, offset = {}, 0
    for name, (dtype, shape) in tensors.items():
        size = SAFETENSORS_DTYPE_BYTES[dtype]
        for extent in shape:
            size *= extent
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + size],
        }
        offset += size
    path.write_bytes(safetensors_bytes(header, b""))
    return path


def _gguf_string(text):
    data = text.encode()
    return struct.pack("<Q", len(data)) + data


@functools.lru_cache(maxsize=8)
def _gguf_strings(texts):
    """The encoding of a whole vocabulary, which many fixtures share."""
    return b"".join(map(_gguf_string, texts))


def _gguf_value(value, wide=False):
    """The GGUF type and encoding of a string, bool, uint32 (uint64 where `wide`, or too
    large), float32 or list of one."""
    if isinstance(value, str):
        return GGUF_TYPE_STRING, _gguf_string(value)
    if isinstance(value, bool):
        return GGUF_TYPE_BOOL, struct.pack("<?", value)
    if isinstance(value, int):
        if wide or value > 0xFFFFFFFF:
            return GGUF_TYPE_UINT64, struct.pack("<Q", value)
        return GGUF_TYPE_UINT32, struct.pack("<I", value)
    if isinstance(value, float):
        return GGUF_TYPE_FLOAT32, struct.pack("<f", value)
    if isinstance(value, list):
        wide = any(type(x) is int and x > 0xFFFFFFFF for x in value)
        kind = _gguf_value(value[0], wide)[0] if value else GGUF_TYPE_UINT32
        head = struct.pack("<IQ", kind, len(value))
        if kind == GGUF_TYPE_STRING:
            return GGUF_TYPE_ARRAY, head + _gguf_strings(tuple(value))
        return GGUF_TYPE_ARRAY, head + b"".join(_gguf_value(x, wide)[1] for x in value)
    raise AssertionError(value)


def write_gguf(path, metadata, tensors=()):
    """A version 3 GGUF of `metadata` and `tensors` (name, shape, GGML type, data)."""
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(metadata)))
    for key, value in metadata.items():
        kind, encoded = _gguf_value(value)
        header.extend(_gguf_string(key) + struct.pack("<I", kind) + encoded)
    data = bytearray()
    for name, shape, kind, raw in tensors:
        header.extend(_gguf_string(name) + struct.pack("<I", len(shape)))
        header.extend(struct.pack("<" + "Q" * len(shape), *shape))
        header.extend(struct.pack("<IQ", kind, len(data)))
        data.extend(raw)
        data.extend(bytes(-len(data) % GGUF_ALIGNMENT))
    if data:
        header.extend(bytes(-len(header) % GGUF_ALIGNMENT))
    path.write_bytes(header + data)
    return path
