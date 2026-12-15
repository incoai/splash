"""Writers of the files the weight preparation and GGUF metadata tests read:
safetensors checkpoints, GGUF files and weight files."""

import json
import struct

# model::kWeightFileAlignment (runtime/model/WeightLayout.hpp): every section
# of a weight file starts at a multiple of it.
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
    """A weight file: its 16-byte header (the eight-byte magic, then
    layer and type), then each section at the next alignment boundary."""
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
    """Writes a safetensors header of tensors, name: (dtype, shape), in
    order, without their data, as the installer copies a shard's header
    before any download."""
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


def _gguf_value(value, wide=False):
    """The GGUF value type and encoding of a string, bool, int (uint32, or
    uint64 where it or, in a list, any of them is wide), float (float32) or
    list of one of them."""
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
        return GGUF_TYPE_ARRAY, struct.pack("<IQ", kind, len(value)) + b"".join(
            _gguf_value(x, wide)[1] for x in value
        )
    raise AssertionError(value)


def write_gguf(path, metadata, tensors=()):
    """Writes a version 3 GGUF of the metadata and the tensors, each (name,
    shape, GGML type, data), the data aligned after the tensor table. A file
    whose tensors have no data ends at the tensor table."""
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
