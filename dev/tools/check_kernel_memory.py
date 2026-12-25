#!/usr/bin/env python3
"""Check that no kernel reads, without device coherence, memory that another
threadgroup of its dispatch writes.

Metal shows a threadgroup what another one of the same dispatch wrote only
where both reach the memory through coherent(device) pointers; a fence orders
the two accesses and shows nothing. A GPU of one die shows it all the same,
and the two dies of an M3 Ultra do not: the split projections of 1.0.2 (#96)
and the chained experts of 1.8.1 (#1201) passed every test on Macs of one die
and answered nonsense on it. So this reads the compiled kernels, the .air files
it is given (make kernel-memory-check).

It names the device memory of each kernel, a buffer argument's or what an
address read out of one points to, and how the kernel uses it: plainly, with
device coherence, or by atomics. Memory that a kernel both reads and writes it
must reach through coherent(device) pointers or by atomics, with two fences for
the device, the writer's and the reader's, or OWN lists it with the reason why
no threadgroup reads there what another one of the dispatch wrote. A counter,
of which a kernel takes nothing but what its own updates return, needs no fence.
The compiled kernel tells what its source hides: a reinterpret_cast drops
coherent(device) without a word, and a tensor over device memory never has it.
It does not tell whether the fences stand where they have to.

A kernel fails too when the check cannot tell the memory of one of its accesses.
It does not see memory that two arguments of one dispatch share, or two entries
of its table of addresses. The compiler takes a kernel's arguments to lie apart,
whatever the GPU, so none that the kernel uses may be bound to memory that it
writes through another.
"""

from __future__ import annotations

import fnmatch
import os
import re
import subprocess
import sys
from collections import defaultdict
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from functools import reduce
from math import gcd
from pathlib import Path

# The memory that kernels read and write plainly, and why no threadgroup reads
# there what another one of the dispatch wrote: patterns of the kernels' names,
# the names that the check gives the memory, and the reason. Some kernel has to
# need each pattern with each name. Memory of a kernel that fences for the
# device, as a handoff does, is marked (handed over) where both sides reach it
# through coherent(device) pointers and (fenced) where not, so that a kernel
# which starts to hand over, or stops, leaves its entry.
OWN: tuple[tuple[str, str, str], ...] = (
    (
        "dense_linear_*_residual gguf_prefill_q80_dense_*residual* gguf_prefill_q41_dense_*residual* ane_ffn_join",
        "output",
        "each thread adds to its own elements",
    ),
    (
        "hyper_connection_combine loop_adapter_* ngram_embedding_conv",
        "streams",
        "each thread rewrites its own elements",
    ),
    ("hyper_connection_low", "low", "each thread rewrites its own element"),
    (
        "muse_glimmer_vision_rope",
        "qk",
        "each thread rewrites the two values of its own pair",
    ),
    (
        "norm_rms_residual_*",
        "stream",
        "a threadgroup rewrites its own row, each thread the columns it read; the fused norm's table reads the"
        " row back after a device barrier of that threadgroup",
    ),
    (
        "decode_sample_penalize logit_finish",
        "logits",
        "each thread rewrites its own token's",
    ),
    (
        "decode_accept_tree decode_sample_thinking_cutoff",
        "tokens",
        "a thread rewrites the rows of its own lane",
    ),
    (
        "attention_*_commit* relative_attention_*_commit",
        "**page_tables",
        "a thread moves its own column of the rows of a lane's path in a KV head",
    ),
    (
        "block_indexer_commit ngram_embedding_conv short_convolution"
        " short_convolution_pair short_convolution_sum",
        "*lanes",
        "a lane's state before the step and the one after it are two entries of its"
        " own, of as many as the dispatch says",
    ),
    (
        "prefill_gdn_solve*",
        "blocks, last_block",
        "a thread reads its own cells of its key head's block, or zeroes those past"
        " the run's last row",
    ),
    (
        "block_residual_mix_convolved block_residual_mix_norm_convolved",
        "current",
        "a threadgroup reads back the row it wrote",
    ),
    (
        "block_indexer_select block_indexer_select_tree",
        "mask",
        "a threadgroup has its row's bitmap to itself",
    ),
    (
        "block_indexer_select_thresh_tree block_indexer_select_gather_tree",
        "scratch",
        "a pass reads what the dispatch before it left of its row and writes beside"
        " it, the shards of a row at places that an atomic count gives them",
    ),
    (
        "draft_select_edges",
        "partial_values",
        "a row's edge table lies past the partials, which the dispatch before wrote",
    ),
    (
        "draft_attention_bf16_split* draft_attention_bf16_reduce*",
        "queries",
        "a split reads the queries and writes its own partials past them; the"
        " reduce, a dispatch later, reads the partials and writes over the queries",
    ),
    (
        "attention_q8q_split*",
        "partials",
        "a split's query codes lie in its own slot, which its partials then take",
    ),
    (
        "attention_*_chunk*",
        "partials, statistics",
        "a part reads the state that the pass before it, a dispatch of its own,"
        " left in its slot, which its query codes and its partials take too",
    ),
    (
        "relative_attention_*_lanes*",
        "**page_tables (fenced)",
        "a threadgroup stores the step's K/V on the pages that it alone reads",
    ),
    (
        "relative_attention_*",
        "hidden (fenced)",
        "a threadgroup reads back the rows it wrote",
    ),
    (
        "hyper_connection_combine_norm_loaded_*",
        "streams, weights",
        "a threadgroup has its row to itself",
    ),
    (
        "hyper_connection_combine_norm_streams*",
        "streams (fenced), weights (fenced)",
        "a threadgroup rewrites its own stream of its rows, and the last of a row's"
        " to arrive writes the weights that all read before they arrived",
    ),
    (
        "moe_expert_gguf_*_chained*",
        "tile_count (fenced)",
        "the count is an earlier dispatch's, and what follows it atomics",
    ),
    ("delta_carry", "history", "each thread rewrites its own column's taps"),
    (
        "delta_carry_qkv delta_conv_carry_qkv",
        "hist_q, hist_k, hist_v",
        "each thread rewrites its own column's taps",
    ),
    (
        "delta_conv_carry_qkv_batch",
        "*hist_addrs, *(hist_addrs + 1), *(hist_addrs + 2)",
        "each thread rewrites its own lane and column's taps",
    ),
    (
        "delta_product delta_product_gate",
        "state",
        "each thread rewrites its own rows and key columns of its head's state",
    ),
    (
        "delta_product_gate_batch",
        "*mem_addrs",
        "each thread rewrites its own rows and key columns of its lane and head's state",
    ),
    (
        "text_project_bf16_add_r* text_project_q8_add_r*",
        "y",
        "each thread adds to its own elements",
    ),
    ("clamped_squared_relu", "x", "each thread rewrites its own element"),
    ("shared_routed_sum", "shared", "each thread adds to its own element"),
    (
        "latent_quantize_hidden",
        "hidden",
        "one threadgroup owns a row and finishes reading it before compacting it in place",
    ),
    (
        "latent_correct_int8",
        "out",
        "one threadgroup per exceptional channel adds its blocks to distinct routed rows",
    ),
    (
        "wide_write wide_write_read_norm wide_write_read_norm_pair",
        "streams",
        "each thread rewrites its own quads of its row's streams",
    ),
    (
        "text_logits_row_filter",
        "summaries",
        "reads the row max that the dispatch before wrote and atomically counts candidates",
    ),
    (
        "pixtral_rope",
        "q, k",
        "each thread rewrites the two values of its own pair",
    ),
    ("pixtral_swiglu", "gate", "each thread rewrites its own element"),
    (
        "sparse_select_thresh* sparse_select_refine_* sparse_select_gather*",
        "scratch",
        "a pass reads what the dispatch before it left of its row and writes its"
        " own header, shard histogram, or atomically claimed candidate slots",
    ),
    (
        "sparse_select_finalize*",
        "positions",
        "a threadgroup owns its row's positions, reading what the gather dispatch"
        " before it wrote and sorting in place",
    ),
)

NAME = re.compile(r'[%@](?:[\w.$-]+|"[^"]*")')
DEFINITION = re.compile(r'define .*?@"?([\w.$-]+)"?\((.*)$')
CALL = re.compile(r'call (.*?)@"?([\w.$-]+)"?\((.*)$')
# A pointer to device memory, or to a buffer read as constant.
BUFFER_POINTER = re.compile(r"addrspace\([12]\)\*(?!\*)")
BUFFER_POINTERS = ("addrspace(1)*", "addrspace(2)*")
NO_POINTER = re.compile(r"\b(?:null|undef|poison|zeroinitializer)\b")
# The instructions whose result may be an address that an operand is, or may be
# computed from one, and those that pass none on.
MOVES = frozenset(
    "add addrspacecast and bitcast extractelement extractvalue freeze insertelement"
    " insertvalue inttoptr lshr mul or phi ptrtoint select sext shl shufflevector"
    " sub trunc zext".split()
)
COMPUTES = frozenset(
    "ashr br fadd fcmp fdiv fmul fneg fpext fptosi fptoui fptrunc frem fsub icmp"
    " sdiv sitofp srem switch udiv uitofp unreachable urem xor".split()
)
# Metal's and LLVM's functions that use no memory of a kernel's.
NO_USE = ("air.is_function_constant", "llvm.assume", "llvm.exper", "llvm.lifetime")
SCALARS = {"i1": 1, "i8": 1, "i16": 2, "half": 2, "bfloat": 2}
SCALARS |= {"i32": 4, "float": 4, "i64": 8, "double": 8}

# An integer is followed as (stride, rest): rest plus any multiple of the stride.
# So (0, 3) is 3 and (1, 0) anything, and where lane l's buffers are entries
# 2 l and 2 l + 1 of a table (kernels/common/lane_table.h), those are (2, 0) and
# (2, 1), which are never the same.
Number = tuple[int, int]
ANY: Number = (1, 0)
# The memory that a function names (a place) is an argument's, by its index, a
# variable's, by its name, or what the pointer stored at an address points to.
# An address is a place and the bytes into it, which are ANY in device memory,
# of which only the place counts. A value that the check does not follow is an
# address in UNKNOWN; most are numbers, and one that is used as the address of
# device memory fails the kernel.
Place = int | str | tuple
Address = tuple[Place, Number]
UNKNOWN: Address = ("?", ANY)


def number(stride: int, rest: int) -> Number:
    return (stride, rest % stride if stride else rest)


def plus(a: Number, b: Number) -> Number:
    return number(gcd(a[0], b[0]), a[1] + b[1])


def times(a: Number, b: Number) -> Number:
    return number(gcd(a[0] * b[0], a[0] * b[1], b[0] * a[1]), a[1] * b[1])


def either(a: Number, b: Number) -> Number:
    """A number that is a or b."""
    return number(gcd(a[0], b[0], a[1] - b[1]), a[1])


def may_equal(a: Number, b: Number) -> bool:
    return number(gcd(a[0], b[0]), a[1] - b[1])[1] == 0


def operands(text: str) -> list[str]:
    """The operands of a list, up to the bracket that closes it."""
    found, depth, start, quoted = [], 0, 0, False
    for at, c in enumerate(text):
        if c == '"':
            quoted = not quoted
        elif quoted:
            continue
        elif c in "(<{[":
            depth += 1
        elif c in ")>}]":
            depth -= 1
            if depth < 0:
                text = text[:at]
                break
        elif c == "," and not depth:
            found.append(text[start:at].strip())
            start = at + 1
    return [*found, text[start:].strip()] if text.strip() else []


def constant(operand: str) -> int | None:
    value = operand.rsplit(" ", 1)[-1]
    return int(value) if value.lstrip("-").isdigit() else None


def values_of(text: str) -> list[str]:
    """The values that an instruction or an operand names, @null for none."""
    return NAME.findall(text) + ["@null"] * bool(NO_POINTER.search(text))


class Types:
    """The layout of a module's types."""

    def __init__(self) -> None:
        self.named: dict[str, str] = {}

    def spelled(self, kind: str) -> str:
        while kind in self.named:
            kind = self.named[kind]
        return kind

    def size(self, kind: str) -> tuple[int, int]:
        """A type's size and alignment."""
        kind = self.spelled(kind)
        if kind.endswith("*"):
            return 8, 8
        if kind in SCALARS:
            return SCALARS[kind], SCALARS[kind]
        if array := re.fullmatch(r"\[(\d+) x (.*)\]", kind):
            size, alignment = self.size(array[2])
            return size * int(array[1]), alignment
        if vector := re.fullmatch(r"<(\d+) x (.*)>", kind):
            size = self.size(vector[2])[0] * (int(vector[1]) + (vector[1] == "3"))
            return size, size
        return self.struct(kind)[1:]

    def struct(self, kind: str) -> tuple[list[int], int, int]:
        """A struct's offsets, size and alignment."""
        if not kind.startswith(("{", "<{")):
            raise ValueError(f"no layout of the type {kind}")
        offsets, end, most = [], 0, 1
        for part in self.parts(kind):
            size, alignment = self.size(part)
            alignment = 1 if kind.startswith("<") else alignment
            offsets.append(-(-end // alignment) * alignment)
            end = offsets[-1] + size
            most = max(most, alignment)
        return offsets, -(-end // most) * most, most

    def parts(self, struct: str) -> list[str]:
        return operands(struct.strip("<>")[1:])

    def offset(self, kind: str, indexes: list[Number]) -> Number:
        """The bytes from a pointer to `kind` to what the indexes of a
        getelementptr name."""
        at = times(indexes[0], (0, self.size(kind)[0]))
        for index in indexes[1:]:
            kind = self.spelled(kind)
            if kind.startswith(("{", "<{")):
                at = plus(at, (0, self.struct(kind)[0][index[1]]))
                kind = self.parts(kind)[index[1]]
            else:
                kind = re.fullmatch(r".\d+ x (.*).", kind)[1]
                at = plus(at, times(index, (0, self.size(kind)[0])))
        return at


class Function:
    """A function of a module: what its instructions do with addresses, and,
    once Module.follow has run, what it does with its callers' memory."""

    def __init__(self, name: str, parameters: list[str]):
        self.name = name
        self.parameters = parameters
        self.code: list[tuple] = []
        # The integers so far of which more is known than ANY.
        self.numbers: dict[str, Number] = {}
        # Its uses of memory, each with the function that makes it, and the
        # functions with a pointer to a buffer whose memory is not known; how
        # often it fences for the device; the addresses it returns, and those
        # it leaves where its arguments point.
        self.uses: dict[tuple[str, Place], str] = {}
        self.lost: set[str] = set()
        self.fences = 0
        self.returns: set[Address] = set()
        self.leaves: dict[Place, dict[Number, set[Address]]] = {}

    def known(self, operand: str) -> Number:
        """What is known of an integer: ANY also of one that comes later in the
        code, which a loop brings back."""
        value = constant(operand)
        if value is not None:
            return (0, value)
        return self.numbers.get(operand.rpartition(" ")[2], ANY)

    def compute(self, op: str, text: str) -> Number:
        """What is known of the integer that an instruction computes."""
        if op in ("sext", "trunc", "zext"):
            return self.known(text.partition(" to ")[0])
        if op == "phi":
            return reduce(either, map(self.known, re.findall(r"\[ ([^,]+),", text)))
        if op == "select":
            return either(*map(self.known, operands(text)[1:3]))
        if op not in ("add", "mul", "or", "shl", "sub"):
            return ANY
        a, b = map(self.known, operands(text)[:2])
        if op == "add":
            return plus(a, b)
        if op == "sub":
            return plus(a, times(b, (0, -1)))
        if op == "mul":
            return times(a, b)
        if b[0]:
            return ANY
        if op == "shl":
            return times(a, (0, 1 << b[1]))
        # An or with a constant adds it where the other integer lacks its bits.
        lacks = a[0] % (1 << b[1].bit_length()) == 0 and not a[1] & b[1]
        return plus(a, b) if lacks else ANY

    def decode(self, line: str, types: Types) -> None:
        """Adds an instruction to the code: what it does, its result, whether
        that is a pointer to a buffer, and its operands."""
        result, _, text = line.partition(" = ") if line[0] == "%" else ("", "", line)
        op = text.split(" ", 1)[0]
        points = bool(BUFFER_POINTER.search(text))
        if op in ("call", "tail", "musttail", "notail"):
            called = CALL.search(text)
            if not called:
                raise ValueError(f"unknown call in {self.name}: {text}")
            returned, callee, given = called.groups()
            points = bool(BUFFER_POINTER.search(returned))
            if not callee.startswith(NO_USE):
                self.code.append(("call", result, points, callee, operands(given)))
        elif op in ("load", "store"):
            kind, _, pointer = text.split(", align")[0].rpartition(" ")
            # A pointer that is neither a value nor a variable is a constant one.
            pointer = pointer if pointer[0] in "%@" else "@"
            value = re.sub(r"( addrspace\(\d\))?\*$", "", kind.rpartition(", ")[2])
            # An address lies at the pointer, those of a value of several parts
            # anywhere from there on.
            parts = value.endswith(("}", "]", "}>")) or (
                value[0] == "%" and value[-1] != "*"
            )
            buffer = kind.endswith(BUFFER_POINTERS)
            holds = parts or value == "i64" or value.endswith("*")
            if buffer or holds:
                points = op == "load" and value.endswith(BUFFER_POINTERS)
                stored = values_of(kind) if op == "store" else []
                access = (pointer, stored, buffer, holds, parts)
                self.code.append((op, result, points, *access))
        elif op == "getelementptr":
            text = text.removeprefix("getelementptr ").removeprefix("inbounds ")
            kind, base, *indexes = operands(text)
            pointer, _, base = base.rpartition(" ")
            points = pointer.endswith(BUFFER_POINTERS)
            offset = ANY
            if not pointer.endswith("addrspace(1)*"):
                offset = types.offset(kind, [self.known(index) for index in indexes])
            self.code.append(("offset", result, points, base, offset))
        elif op == "alloca":
            self.code.append(("variable", result, False))
        elif op == "ret":
            self.code.append(("return", result, False, values_of(text)))
        elif op in MOVES:
            self.numbers[result] = self.compute(op, text)
            if op.startswith(("extract", "insert", "ptrtoint")):
                points = False
            elif op in ("addrspacecast", "bitcast", "inttoptr"):
                points = text.endswith(BUFFER_POINTERS)
            if "*" in text or "i64" in text or op.startswith(("extract", "insert")):
                self.code.append(("move", result, points, values_of(text)))
        elif op not in COMPUTES:
            raise ValueError(f"unknown instruction {op} in {self.name}")


def root(place: Place) -> int | str:
    """The argument or variable whose memory a place is, or is reached from."""
    while isinstance(place, tuple):
        place = place[0]
    return place


def use_of(callee: str) -> str:
    """What one of Metal's own functions does with the device memory it is
    given, by a pointer or as a tensor."""
    coherence = "coherently" if "coherent" in callee else "plainly"
    if "atomic" in callee:
        coherence = "atomically"
    if "store" in callee or callee.startswith("llvm.memset"):
        return f"writes {coherence}"
    if "load" in callee or "_run_" in callee:
        return f"reads {coherence}"
    if coherence == "atomically":
        return "updates atomically"
    raise ValueError(f"unknown function {callee}")


class Module:
    """An .air file: its functions, and the names of its kernels' buffers."""

    def __init__(self, text: str):
        self.functions: dict[str, Function] = {}
        self.followed: set[str] = set()
        metadata: dict[str, str] = {}
        types = Types()
        function = None
        for line in text.splitlines():
            if function is None:
                name, _, value = line.partition(" = ")
                if line.startswith("define "):
                    name, rest = DEFINITION.match(line).groups()
                    parameters = []
                    for at, parameter in enumerate(operands(rest)):
                        value = parameter.rpartition(" ")[2]
                        named = value.startswith("%")
                        parameters.append(value if named else f"%{at}")
                    function = Function(name, parameters)
                elif line.startswith("!"):
                    metadata[name] = value
                elif line.startswith("%"):
                    types.named[name] = value.removeprefix("type ")
            elif line == "}":
                self.functions[function.name] = function
                function = None
            elif line.startswith("  ") and line[2] not in " ]":
                function.decode(line[2:], types)
        self.kernels: dict[str, dict[int, str]] = {}
        for node in re.findall(r"!\d+", metadata.get("!air.kernel", "")):
            kernel, _, arguments = operands(metadata[node][2:])[:3]
            names = self.kernels[NAME.findall(kernel)[-1][1:]] = {}
            for argument in re.findall(r"!\d+", metadata[arguments]):
                parts = operands(metadata[argument][2:])
                if parts[1] in ('!"air.buffer"', '!"air.indirect_buffer"'):
                    argument_name = parts[parts.index('!"air.arg_name"') + 1]
                    names[constant(parts[0])] = argument_name[2:-1]

    def follow(self, name: str) -> Function:
        """The function, its uses of memory known: addresses are followed from
        its arguments through its instructions, variables and calls until
        nothing is new."""
        function = self.functions[name]
        if name in self.followed:
            return function
        values: dict[str, set[Address]] = defaultdict(set)
        memory: dict[Place, dict[Number, set[Address]]] = defaultdict(dict)
        for index, parameter in enumerate(function.parameters):
            values[parameter].add((index, (0, 0)))
        changed = True

        def gather(names: Iterable[str]) -> set[Address]:
            found = set()
            for value in names:
                variable = {(value, ANY)} if value[0] == "@" else set()
                found |= values.get(value, variable)
            return found

        def load(address: Address) -> set[Address]:
            place, offset = address
            found = set()
            for at, held in memory.get(place, {}).items():
                if may_equal(at, offset):
                    found |= held
            outside = isinstance(root(place), int)
            return found | {(address, (0, 0))} if outside else found

        def store(address: Address, held: set[Address]) -> None:
            nonlocal changed
            stored = memory[address[0]].setdefault(address[1], set())
            changed |= not held <= stored
            stored |= held

        def use(how: str, addresses: Iterable[Address], where: str = name) -> None:
            nonlocal changed
            if not addresses or UNKNOWN in addresses:
                lost.add(where)
            for place, _ in addresses:
                if isinstance(root(place), int) and (how, place) not in function.uses:
                    function.uses[how, place] = where
                    changed = True

        def call(callee: str, given: list[str]) -> set[Address]:
            nonlocal fences
            actual = [gather(values_of(operand)) for operand in given]
            buffer = [bool(BUFFER_POINTER.search(operand)) for operand in given]
            if callee in self.functions:
                return enter(self.follow(callee), actual)
            if callee == "air.atomic.fence":
                # mem_device, memory_order_seq_cst, thread_scope_device
                fences += [constant(operand) for operand in given] == [1, 5, 2]
            elif callee.startswith(("llvm.memcpy", "llvm.memmove")):
                to, source = actual[:2]
                if buffer[0]:
                    use("writes plainly", to)
                if buffer[1]:
                    use("reads plainly", source)
                for part in range(0, 0 if any(buffer) else constant(given[2]), 4):
                    for place, at in source:
                        held = load((place, plus(at, (0, part))))
                        for target, start in to:
                            store((target, plus(start, (0, part))), held)
            elif callee.startswith("air.init_strided_private_tensor"):
                for tensor in actual[0]:
                    store(tensor, actual[2])
            elif callee.startswith("air.slice_private_tensor"):
                for tensor in actual[0]:
                    store(tensor, set().union(*map(load, actual[1])))
            elif callee.startswith("__tensorops_impl_"):
                # Its tensors, over device (dv) or threadgroup (tg) memory, are the
                # pointers that the constant 2 follows; one that names none asks
                # about a cooperative tensor alone.
                tensors = [
                    pointers
                    for pointers, operand, kind in zip(actual, given, given[1:])
                    if "*" in operand and kind.startswith("i32 ") and constant(kind) == 2
                ]
                if len(tensors) != len(re.findall(r"_(?:dv|tg)(?=_)", callee)):
                    raise ValueError(f"unknown operands of {callee} in {name}")
                for tensor in set().union(*tensors):
                    use(use_of(callee), load(tensor))
                # A product into memory, not into a cooperative tensor, writes
                # its last one, to which it may add.
                if "_run_" in callee and "_run_cooperative_" not in callee:
                    for tensor in tensors[-1]:
                        use("writes plainly", load(tensor))
            elif any(buffer):
                for addresses, is_buffer in zip(actual, buffer):
                    if is_buffer:
                        use(use_of(callee), addresses)
            elif not callee.startswith(("air.", "llvm.")):
                raise ValueError(f"unknown function {callee} in {name}")
            return {UNKNOWN}

        def enter(callee: Function, actual: list[set[Address]]) -> set[Address]:
            """The callee's uses of memory as this function's, and what it leaves
            there; returns the addresses that the call does."""
            nonlocal fences

            def here(place: Place) -> set[Address]:
                if isinstance(place, int):
                    return actual[place]
                if isinstance(place, str):
                    return {(place, ANY)} if place[0] == "@" else set()
                return set().union(*map(load, moved([place])))

            def moved(addresses: Iterable[Address]) -> set[Address]:
                return {
                    (place, plus(at, offset))
                    for inner, offset in addresses
                    for place, at in here(inner)
                }

            fences += callee.fences
            lost.update(callee.lost)
            for (how, place), where in callee.uses.items():
                use(how, here(place), where)
            for place, stored in callee.leaves.items():
                for at, held in stored.items():
                    for address in moved([(place, at)]):
                        store(address, moved(held))
            return moved(callee.returns)

        while changed:
            changed, lost, fences = False, set(), 0
            for op, result, points, *rest in function.code:
                new: set[Address] = set()
                if op == "move":
                    new = gather(*rest)
                elif op == "offset":
                    base, by = rest
                    new = {(place, plus(at, by)) for place, at in gather([base])}
                elif op == "variable":
                    new = {(result, (0, 0))}
                elif op == "call":
                    new = call(*rest)
                elif op == "return":
                    function.returns |= gather(*rest)
                else:
                    pointer, stored, buffer, holds, parts = rest
                    addresses = gather([pointer])
                    if buffer:
                        plainly = "reads plainly" if op == "load" else "writes plainly"
                        use(plainly, addresses)
                    for place, at in addresses if holds else ():
                        if op == "load":
                            new |= load((place, ANY if parts else at))
                        else:
                            store((place, at), gather(stored))
                known = values[result]
                new = {a for a in new if a not in known and (a[0], ANY) not in known}
                if result and new:
                    known |= new
                    changed = True
                    if len(known) > 64:
                        # A pointer that a loop moves on, to any offset.
                        known = values[result] = {(place, ANY) for place, _ in known}
                        if len(known) > 64:
                            raise ValueError(f"too many places at {result} in {name}")
                if points and not values[result]:
                    lost.add(name)
        function.lost, function.fences = lost, fences
        function.leaves = {p: h for p, h in memory.items() if isinstance(root(p), int)}
        self.followed.add(name)
        return function


def overlap(a: Place, b: Place) -> bool:
    """Whether two names of memory may name the same."""
    if not isinstance(a, tuple) or not isinstance(b, tuple):
        return a == b
    return overlap(a[0], b[0]) and may_equal(a[1], b[1])


def label(place: Place, names: dict[int, str]) -> str:
    """A kernel's memory by the name of its argument, and what the pointer at
    an offset of a table points to as *(table + entry)."""
    if isinstance(place, int):
        return names[place]
    table, entry = label(place[0], names), place[1][1] // 8
    return f"*({table} + {entry})" if entry else f"*{table}"


def source_name(function: str) -> str:
    """A function's name in the source, without its template's values."""
    mangled = re.match(r"_Z[ZNKL]*(\d+)", function)
    return function[mangled.end() :][: int(mangled[1])] if mangled else function


def shared(module: Module) -> Iterator[tuple[str, str, str]]:
    """The memory that a kernel reads and writes plainly, or otherwise without
    two fences: the kernel, the memory and its uses."""
    for kernel, names in module.kernels.items():
        function = module.follow(kernel)
        uses: dict[Place, dict[str, str]] = defaultdict(dict)
        for (how, place), where in function.uses.items():
            if root(place) in names:
                where = "" if where == kernel else f" in {source_name(where)}"
                uses[place][how] = where
        for where in sorted(function.lost):
            yield kernel, "unknown", f"a device pointer in {source_name(where)}"
        # An atomic update reads and writes.
        written = [p for p in uses if any(not h.startswith("reads") for h in uses[p])]
        if not written:
            yield kernel, "nothing", "no write that this check sees"
        shares: dict[str, dict[str, str]] = defaultdict(dict)
        for place in written:
            for other in uses:
                if overlap(other, place):
                    shares[label(place, names)] |= uses[other]
        for memory, how in shares.items():
            if all(h.startswith("writes") for h in how):
                continue
            coherent = {"reads coherently", "writes coherently"} & how.keys()
            unfenced = function.fences < 2 and (coherent or "reads atomically" in how)
            if unfenced:
                memory += " (unfenced)"
            elif len(coherent) == 2:
                memory += " (handed over)"
            elif function.fences:
                memory += " (fenced)"
            if unfenced or {"reads plainly", "writes plainly"} & how.keys():
                yield kernel, memory, ", ".join(h + how[h] for h in sorted(how))


def check(air: Path) -> tuple[int, list[tuple[str, str, str]]]:
    """How many kernels an .air file holds, and what `shared` finds in them."""
    command = ["xcrun", "-sdk", "macosx", "metal-opt", "-S", str(air), "-o", "-"]
    read = subprocess.run(command, capture_output=True, text=True)
    if read.returncode:
        raise ValueError(f"metal-opt does not read {air}: {read.stderr.strip()}")
    try:
        module = Module(read.stdout)
        return len(module.kernels), list(shared(module))
    except ValueError as error:
        raise ValueError(f"{air}: {error}") from error


def listed() -> set[tuple[str, str]]:
    """The patterns of kernels' names in OWN, each with each name of memory."""
    return {
        (pattern, memory)
        for kernels, memories, _ in OWN
        for pattern in kernels.split()
        for memory in memories.split(", ")
    }


def main(paths: list[str]) -> int:
    airs = sorted(map(Path, paths), key=lambda air: -air.stat().st_size)
    own, needed, faults, kernels = listed(), set(), defaultdict(list), 0
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        try:
            results = list(pool.map(check, airs))
        except ValueError as error:
            print(f"kernel memory: {error}")
            return 1
    for air, (count, found) in zip(airs, results):
        kernels += count
        for kernel, memory, uses in found:
            entries = {e for e in own if fnmatch.fnmatchcase(kernel, e[0])}
            entries &= {(pattern, memory) for pattern, _ in entries}
            needed |= entries
            if not entries:
                faults[air.stem, memory, uses].append(kernel)
    for (air, memory, uses), names in sorted(faults.items()):
        more = f" and {len(names) - 1} more" if len(names) > 1 else ""
        print(f"{air}.metal: {names[0]}{more}: {memory}: {uses}")
    if faults:
        print(
            "Memory that one threadgroup of a dispatch writes and another reads takes"
            " coherent(device) pointers on both sides and the fences of"
            " kernels/common/split_reduce.h, or a dispatch of its own for the reads."
            " Where no threadgroup reads what another one wrote, OWN in"
            " dev/tools/check_kernel_memory.py says why."
        )
    for pattern, memory in sorted(own - needed):
        print(f"OWN: no kernel needs the entry for {memory} of {pattern}")
    print(f"kernel memory: {kernels} kernels of {len(airs)} files")
    return 1 if faults or not kernels or needed < own else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
