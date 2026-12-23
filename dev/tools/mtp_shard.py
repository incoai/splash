"""Read an ec_dump shard (runtime/model/MtpDump.hpp): its JSON header and its
records, one a prompt position. Standard library only; numpy where present
turns a field into an array (MtpShard.array).

    shard = MtpShard.open(path)
    shard.header["tokens"]          # the prompt's token ids
    shard.record(7)["top_ids"]      # position 7's fields, bf16 as floats

A hidden-only shard (version 2, ec_dump "positions") holds the listed
positions' hidden rows alone, record i of position header["at"][i]; record()
takes the position, array() gives the rows in list order.
"""

import json
import struct
import sys
from dataclasses import dataclass

MAGIC = b"ECMTPDMP"
VERSIONS = (1, 2)
PRELUDE = struct.Struct("<8sIIQQ")
CODES = {"bf16": ("H", 2), "u32": ("I", 4), "f32": ("f", 4)}


def widen_bfloat16(bits):
    return struct.unpack("<f", struct.pack("<I", bits << 16))[0]


@dataclass(frozen=True)
class MtpShard:
    header: dict
    data: bytes
    written: int

    @classmethod
    def open(cls, path):
        with open(path, "rb") as file:
            data = file.read()
        magic, version, header_bytes, data_offset, written = PRELUDE.unpack_from(data)
        if magic != MAGIC or version not in VERSIONS:
            raise ValueError(f"{path}: not an ec-mtp-dump shard of version {VERSIONS}")
        header = json.loads(data[PRELUDE.size : PRELUDE.size + header_bytes])
        if header["data_offset"] != data_offset:
            raise ValueError(
                f"{path}: the prelude and the header disagree on the data offset"
            )
        size = data_offset + header["positions"] * header["record_bytes"]
        if len(data) != size:
            raise ValueError(f"{path}: {len(data)} bytes where its header gives {size}")
        return cls(header, data, written)

    @property
    def complete(self):
        """Every position written and the shard finished."""
        return self.written == self.header["positions"]

    def field(self, position, name):
        """The field's values of a position, flat; bf16 widened to float."""
        spec = next(f for f in self.header["fields"] if f["name"] == name)
        code, size = CODES[spec["dtype"]]
        count = 1
        for dim in spec["shape"]:
            count *= dim
        start = (
            self.header["data_offset"]
            + position * self.header["record_bytes"]
            + spec["offset"]
        )
        if "at" in self.header:  # a hidden-only shard: its record of the position
            start += (self.header["at"].index(position) - position) * self.header["record_bytes"]
        values = struct.unpack_from(f"<{count}{code}", self.data, start)
        return (
            [widen_bfloat16(v) for v in values]
            if spec["dtype"] == "bf16"
            else list(values)
        )

    def record(self, position):
        return {
            f["name"]: self.field(position, f["name"]) for f in self.header["fields"]
        }

    def array(self, name):
        """A field of every position as a numpy array [positions, *shape]."""
        import numpy as np

        spec = next(f for f in self.header["fields"] if f["name"] == name)
        record = np.dtype([("", np.uint8, self.header["record_bytes"])])
        rows = np.frombuffer(
            self.data, record, self.header["positions"], self.header["data_offset"]
        )
        raw = rows.view(np.uint8).reshape(self.header["positions"], -1)
        code, size = CODES[spec["dtype"]]
        count = int(np.prod(spec["shape"]))
        part = np.ascontiguousarray(
            raw[:, spec["offset"] : spec["offset"] + count * size]
        )
        if spec["dtype"] == "bf16":
            values = (part.view("<u2").astype(np.uint32) << 16).view(np.float32)
        else:
            values = part.view("<u4" if spec["dtype"] == "u32" else "<f4")
        return values.reshape(self.header["positions"], *spec["shape"])


if __name__ == "__main__":
    shard = MtpShard.open(sys.argv[1])
    header = {k: v for k, v in shard.header.items() if k != "tokens"}
    print(
        json.dumps(
            {**header, "written": shard.written, "complete": shard.complete}, indent=1
        )
    )
