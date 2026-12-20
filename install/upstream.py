"""Install supported upstream models: a target repository and the draft
trained for its architecture, as an assembly (assembly.py).

The Hub owns downloads and snapshots; this module inspects the target,
selects its components and decides when to follow the Hub. The engine owns
the model rules, which it applies to the configurations and a GGUF's headers
before any weight download (check_model), and its source adapters own tensor
validation and preparation. A target's family is the one the
engine finds its configuration to describe (families.py), never its
repository name. Every start follows the target's revision, then its
draft's, with one Hub request each, and publishes a new commit's assembly
atomically; the installed assembly starts when the Hub cannot answer or the
new commit cannot be installed. local.py does the same from local files.
"""

from __future__ import annotations

import contextlib
import copy
import functools
import io
import json
import os
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path

from . import assembly, families, gguf, hub, models

# The tokenizer files an MLX target may supply, linked when present, from
# its root or, where only it holds a tokenizer.json, from TOKENIZER_COMPAT.
TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "special_tokens_map.json",
)
# Where Qwen4's release, and the checkpoints made of it, keep a transformers
# tokenizer whole beside the tiktoken one at their root (tiktoken.model and
# its remote code, which Splash does not run).
TOKENIZER_COMPAT = "tokenizer-compat/"
# The tiktoken tokenizer of Qwen4's release, which a checkpoint made of it
# may keep alone, without TOKENIZER_COMPAT: its family's release then serves
# the transformers tokenizer (ModelFamily.tokenizer_release,
# borrowed_tokenizer).
TIKTOKEN_MODEL = "tiktoken.model"
# The chat template among TOKENIZER_FILES, which a target that keeps only a
# tiktoken tokenizer may hold beside it (borrowed_tokenizer).
CHAT_TEMPLATE = "chat_template.jinja"
# Where an MLX repository keeps its image processor's configuration: a file of
# its own, or the image_processor object of processor_config.json, where newer
# Transformers releases save it.
PROCESSOR_FILES = ("preprocessor_config.json", "processor_config.json")
# A DFlash2 release's BF16 embedding of its mask token, beside its weights,
# which its draft reads in place of the target's token table row
# (DraftCheckpoint.hpp kDraftMaskEmbedding; docs/models.md, Drafts).
DRAFT_MASK_EMBEDDING = "mask_embedding.safetensors"
# What a prepare did with the model, which `prepare --json-progress` reports
# last for the app to word (models.main): published a new installation of it;
# found the Hub to have nothing newer; could not check, the Hub not answering
# for the target or its draft, or not asked (HF_HUB_OFFLINE, or a commit
# revision, whose draft is not asked either); or could not install what moved
# on and kept the installed one.
UPDATED, UP_TO_DATE, UNREACHABLE, KEPT = "updated", "up_to_date", "unreachable", "kept"


@dataclass(frozen=True)
class Target:
    """What the target repository supplies, known before any weight download."""

    # The record's target_format: "mlx-affine" or "gguf".
    format: str
    # The record's vision_format: "none", "safetensors" or "gguf".
    vision_format: str
    # The configuration the engine reads, the assembly's config.json: the MLX
    # repository's, or the one derived from the GGUF's metadata.
    config: Path
    # The directory of the target's headers, a GGUF's or a safetensors
    # checkpoint's shards', which the engine plans the target from as every
    # start plans it (check_model).
    headers: Path
    # The family the engine finds the configuration to describe.
    family: families.ModelFamily
    # Assembly path -> repository file, for every path a repository file
    # serves (the layout in assembly.py). A GGUF's configuration and tokenizer
    # are derived from it at installation instead.
    files: dict[str, str]
    # Why a text target serves no images: the refusal of its tower, for a
    # family that serves text instead (ModelFamily.text_fallback).
    vision_note: str | None = None
    # The release whose tokenizer an MLX target that keeps only its tiktoken
    # tokenizer is served with (ModelFamily.tokenizer_release), whose files
    # an installation links once it checks them (borrowed_tokenizer); None
    # where the target's own tokenizer files are among files.
    tokenizer: families.TokenizerRelease | None = None


def root_ggufs(files):
    """The GGUF files at a repository's root, named *.gguf as the native
    loader finds a target. Files in a subfolder count only as the target of
    their VARIANT/ folder (folder_targets)."""
    return sorted(n for n in files if "/" not in n and n.endswith(".gguf"))


def projector_named(name):
    """Whether a root GGUF is named as a vision projector: mmproj-*.gguf, or
    MODEL-mmproj-*.gguf as Prism ML names theirs."""
    return "mmproj" in Path(name).stem.lower()


def companion_named(name):
    """Whether a GGUF is named as a file published beside a model rather
    than a model: an MTP head (mtp-*.gguf, as ggml-org publishes one for each
    quant), a DFlash draft (dflash-*.gguf, as
    meta-models/Muse-Glimmer-1.5-30B-GGUF holds one beside its target), which
    Splash does not load from a GGUF, or an importance matrix (imatrix*.gguf,
    *-imatrix.gguf, or *.imatrix.gguf as mradermacher names theirs). None is
    a target."""
    stem = Path(name).stem.lower()
    return stem.startswith(("mtp-", "dflash-", "imatrix")) or stem.endswith(
        (".imatrix", "-imatrix")
    )


SPLIT_NAME = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")

# The folder of the n-gram table a repository stores once for all of its root
# split GGUFs, each root GGUF's last part, as ISTA-DASLab publishes Qwen4-35B-A3B
# (MODEL-VARIANT-00001-of-00002.gguf at the root, the table at BF16 and Q8_0
# in ngram/). llama.cpp's users link the table under the part's name.
SHARED_TABLES = "ngram/"
# The types of shared table a split GGUF takes where the folder holds several,
# in order: BF16, which ISTA-DASLab quantized their builds against and
# recommend (their Qwen4-35B-A3B-GSQ-RCO-GGUF discussion 14), then Q8_0.
# :VARIANT-ngram-TYPE takes another (table_choice), such as Q8_0 in half the
# disk.
TABLE_TYPES = ("BF16", "Q8_0")


def shared_tables(files):
    """The GGUFs of a repository's SHARED_TABLES folder, in name order."""
    return sorted(
        name
        for name in files
        if name.startswith(SHARED_TABLES)
        and name.endswith(".gguf")
        and "/" not in name[len(SHARED_TABLES) :]
    )


def table_type(table):
    """A shared table's type, the last word of its name: Q8_0 of
    ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf."""
    return Path(table).stem.rsplit("-", 1)[-1]


def table_ending(table):
    """The ending of a :VARIANT that takes the shared table table instead of
    the one shared_table chooses: -ngram-TYPE (table_type)."""
    return f"-{SHARED_TABLES[:-1]}-{table_type(table)}"


def shared_table(files):
    """The shared table (shared_tables) that a root split GGUF without its
    last part takes as that part: its only one, or else its only BF16 one,
    else its only Q8_0 one (TABLE_TYPES); None without the folder or with
    none of these."""
    tables = shared_tables(files)
    if len(tables) == 1:
        return tables[0]
    for kind in TABLE_TYPES:
        typed = [table for table in tables if table_type(table).upper() == kind]
        if len(typed) == 1:
            return typed[0]
    return None


def table_choice(files, variant):
    """The files :VARIANT selects among, and the variant it names among them:
    where it ends in a shared table's ending (table_ending) after a variant
    of its own, files without the other shared tables, so that a split GGUF
    takes that one (shared_table), and the variant without the ending; else
    files and variant as they are."""
    for table in shared_tables(files):
        ending = table_ending(table).lower()
        if variant and len(variant) > len(ending) and variant.lower().endswith(ending):
            return with_table(files, table), variant[: -len(ending)]
    return files, variant


def with_table(files, table):
    """files without the shared tables but table."""
    return files - (set(shared_tables(files)) - {table})


def lacks_last_part(names):
    """Whether names, the parts of one split GGUF, are its parts 1 to N - 1
    of N, each once: all but the last."""
    parts = [SPLIT_NAME.search(name) for name in names]
    if not all(parts) or len({part.group(2) for part in parts}) != 1:
        return False
    count = int(parts[0].group(2))
    return sorted(int(part.group(1)) for part in parts) == list(range(1, count))


def model_of(name):
    """The model a GGUF file holds, by which :VARIANT names a target: its
    name without .gguf and, for a split GGUF's part, without
    -0000K-of-0000N."""
    match = SPLIT_NAME.search(name)
    return name[: match.start()] if match else name.removesuffix(".gguf")


def target_of(name):
    """The target a GGUF file is one of, by which a repository root's files
    group into targets, remote and local alike: its model (model_of), and
    whether it is a split GGUF's part. A whole file is a target of its own,
    apart from any split parts of its model, such as the file they merge
    into."""
    return model_of(name), SPLIT_NAME.search(name) is not None


@dataclass(frozen=True)
class GgufTarget:
    """A GGUF target among a repository's files, which :VARIANT selects by
    its name: one file or a split GGUF's parts at the root (root_targets), or
    in a folder of its own (folder_targets)."""

    # Its model's name (model_of) at the root; its folder's name in a folder.
    name: str
    # Whether its files are a split GGUF's parts: a root target's named
    # NAME-0000K-of-0000N (target_of), and a folder's unless it holds one
    # whole file.
    split: bool
    # Its files, in name order, which is a whole split GGUF's split order.
    files: tuple[str, ...]
    # The shared table (shared_table) among files that is a root split GGUF's
    # last part; None for any other target.
    table: str | None = None

    def described(self, sizes=None):
        """How a list of targets names it: X, or X (split, N parts), with the
        bytes of its files where sizes, file name -> bytes, has them all: X
        (S GB), or X (split, N parts, S GB)."""
        notes = []
        if self.split:
            count = len(self.files)
            notes.append(f"split, {count} part{'' if count == 1 else 's'}")
        if sizes and all(name in sizes for name in self.files):
            notes.append(gigabytes(sum(sizes[name] for name in self.files)))
        return f"{self.name} ({', '.join(notes)})" if notes else self.name

    __str__ = described


def gigabytes(size):
    """size, in bytes, as the installer reports a download's: 21.76 GB."""
    return f"{size / 1e9:.2f} GB"


def root_targets(files):
    """The GGUF targets at a repository's root (target_of), in name order, a
    whole file before the split GGUF of its name. Vision projectors, MTP
    heads, drafts and importance matrices are never targets (companion_named).
    A split GGUF that lacks only its last part takes the repository's shared
    table as that part (shared_table)."""
    targets = {}
    for name in root_ggufs(files):
        if not projector_named(name) and not companion_named(name):
            targets.setdefault(target_of(name), []).append(name)
    table = shared_table(files)
    found = []
    for (model, split), names in sorted(targets.items()):
        if split and table and lacks_last_part(names):
            found.append(
                GgufTarget(model, split, tuple(sorted([*names, table])), table)
            )
        else:
            found.append(GgufTarget(model, split, tuple(names)))
    return found


def folder_targets(files):
    """The GGUFs a repository keeps in folders named after their variants:
    a split GGUF's parts, as repositories publish the files too large for
    one (VARIANT/MODEL-VARIANT-00001-of-0000N.gguf ...), or one whole file
    (VARIANT/MODEL.VARIANT.gguf, as DevQuasar publishes theirs). A folder's
    target is its GGUF files but vision projectors, MTP heads, drafts and
    importance matrices (companion_named), in name order: one whole file, or
    else a split GGUF's parts, which folder_gguf holds to split_order. The
    shared tables' folder (SHARED_TABLES) holds no target. :VARIANT names a
    folder whatever its case, so folders whose names differ in case alone are
    one target, named as the first is."""
    targets = {}
    for name in sorted(files):
        folder, _, file = name.partition("/")
        if (
            file
            and "/" not in file
            and file.endswith(".gguf")
            and not projector_named(file)
            and not companion_named(file)
            and not name.startswith(SHARED_TABLES)
        ):
            targets.setdefault(folder.lower(), (folder, []))[1].append(name)
    return [
        GgufTarget(folder, len(names) > 1 or target_of(names[0])[1], tuple(names))
        for folder, names in sorted(targets.values())
    ]


def target_files(target):
    """The files of a root target (root_targets) as the native loader reads
    them: its one file, or its split GGUF's parts, all present, in split
    order, a shared table last (shared_table)."""
    if not target.split:
        return list(target.files)
    if target.table:
        parts = [name for name in target.files if name != target.table]
        return [*parts_but_last(parts, f"the split GGUF {target.name}"), target.table]
    return split_order(target.files, f"the split GGUF {target.name}")


def select_gguf(files, variant, sizes=None):
    """The target GGUF among a repository's targets, as the list of its files
    in split order (target_files; folder_gguf), and whether it was taken by
    its -VARIANT or .VARIANT ending from several targets, which the caller
    reports. :VARIANT names, in this order: the root target (root_targets)
    whose name is the model name all of them share, then -VARIANT (X-Q4_K_M
    for Q4_K_M, not X-UD-Q4_K_M); the folder named VARIANT (folder_gguf);
    the only root target ending in -VARIANT (X-UD-Q4_K_M) or, if none does,
    .VARIANT (X.Q4_K_M, as mradermacher names theirs). A repository of
    one root name and no folder names no variant apart from its model, so
    its one match needs no report. Without :VARIANT, the root targets' only
    name. A name selects its target by named_target, and VARIANT-ngram-TYPE
    takes VARIANT's with the shared table of TYPE (table_choice). Anything
    else is an error listing every target :VARIANT can select, root targets
    then folders, and the shared tables of several, with the sizes the
    repository lists, file name -> bytes."""
    asked = variant
    files, variant = table_choice(files, variant)
    targets = root_targets(files)
    names = sorted({target.name for target in targets})
    if variant is None:
        if target := named_target(targets, names):
            return target_files(target), False
        choice = "select a GGUF with OWNER/REPO:VARIANT"
    else:
        words = [name.split("-") for name in names]
        shared = len(os.path.commonprefix(words))
        exact = [
            name
            for name, own in zip(names, words, strict=True)
            if "-".join(own[shared:]).lower() == variant.lower()
        ]
        if target := named_target(targets, exact):
            return target_files(target), False
        if folder := folder_gguf(files, variant):
            return folder, False
        ending = [
            name for name in names if name.lower().endswith("-" + variant.lower())
        ]
        if not ending:
            ending = [
                name for name in names if name.lower().endswith("." + variant.lower())
            ]
        if target := named_target(targets, ending):
            several = len(names) + len(selectable_folders(files)) > 1
            return target_files(target), several
        choice = "no single GGUF matches :" + asked
    listed = [t.described(sizes) for t in targets + selectable_folders(files)]
    raise models.ModelError(
        f"{choice} (GGUF targets: {', '.join(listed) or 'none'}"
        f"{tables_listed(files, sizes)})"
    )


def tables_listed(files, sizes):
    """How a list of targets names a repository's shared tables where it
    holds several: the one a split GGUF takes (shared_table), and the
    :VARIANT ending of each other (table_ending), each with its size where
    sizes, file name -> bytes, has it; nothing for fewer."""
    tables = shared_tables(files)
    if len(tables) < 2:
        return ""
    default = shared_table(files)
    named = [f"{sized(default, sizes)} by default"] if default else []
    named += [
        f"{sized(table, sizes)} by :VARIANT{table_ending(table)}"
        for table in tables
        if table != default
    ]
    return "; a split GGUF's last part: " + ", ".join(named)


def sized(name, sizes):
    """name, with its size where sizes, file name -> bytes, has it: X (S GB)."""
    return f"{name} ({gigabytes(sizes[name])})" if name in (sizes or {}) else name


def named_target(targets, names):
    """The root target (root_targets) that names, distinct names of root
    targets, select when they are one name: the name's whole file before the
    split GGUF of that name, as both hold one model, a merge and its parts;
    None for no name or several. :VARIANT selects by the names it matches,
    and a repository or a local directory without one by all of its root
    targets' names."""
    if len(names) != 1:
        return None
    [name] = names
    return min((t for t in targets if t.name == name), key=lambda t: t.split)


def selectable_folders(files):
    """The folder targets (folder_targets) :VARIANT selects (folder_gguf):
    those whose files are one whole file or one whole split GGUF, not an
    incomplete one, nor other GGUF files."""
    selectable = []
    for target in folder_targets(files):
        try:
            folder_gguf(files, target.name)
        except models.ModelError:
            continue
        selectable.append(target)
    return selectable


def folder_gguf(files, variant):
    """The files of the GGUF a repository keeps in the folder :VARIANT names
    (folder_targets): its one whole file, or its split GGUF's parts in split
    order, every part from 1 to N present; None when there is no such
    folder."""
    for target in folder_targets(files):
        if target.name.lower() == variant.lower():
            if not target.split:
                return list(target.files)
            return split_order(target.files, f"the split GGUF in {variant}/")
    return None


def parts_but_last(names, split):
    """names, a split GGUF's parts but its last (lacks_last_part), in split
    order. split names the split GGUF in a refusal."""
    if not lacks_last_part(names):
        raise models.ModelError(f"{split} is incomplete: " + ", ".join(sorted(names)))
    return sorted(names, key=lambda name: int(SPLIT_NAME.search(name).group(1)))


def part_names(names):
    """The names under which the native loader finds the files names, one GGUF
    or a split GGUF's parts in split order, side by side: each file's own
    name, but a shared table's (shared_table), which takes the name of its
    split GGUF's last part, NAME-0000N-of-0000N.gguf, as llama.cpp's users
    link it."""
    own = [Path(name).name for name in names]
    if len(own) > 1 and not SPLIT_NAME.search(own[-1]):
        count = len(own)
        own[-1] = f"{model_of(own[0])}-{count:05d}-of-{count:05d}.gguf"
    return own


def split_order(names, split):
    """names, the files of one split GGUF, in split order: the parts of one
    name, each NAME-0000K-of-0000N.gguf, every part from 1 to N present once.
    The engine holds a target's files to the same rule (findTargetGgufs).
    split names the split GGUF in a refusal."""
    matches = {name: SPLIT_NAME.search(name) for name in names}
    for name, match in matches.items():
        if not match:
            raise models.ModelError(
                f"{name} is not one part of {split} (NAME-0000K-of-0000N.gguf)"
            )
    if len(own := {model_of(Path(name).name) for name in names}) > 1:
        raise models.ModelError(
            f"{split} mixes the parts of several split GGUFs "
            f"({', '.join(sorted(own))}); a split GGUF is the parts of one name, "
            "NAME-0000K-of-0000N.gguf"
        )
    parts = {}
    for name, match in matches.items():
        number = int(match.group(1))
        if number in parts:
            raise models.ModelError(
                f"{parts[number][1]} and {name} are both part {number} of {split}"
            )
        parts[number] = (int(match.group(2)), name)
    counts = {count for count, _ in parts.values()}
    if len(counts) != 1 or any(not 1 <= n <= count for n, (count, _) in parts.items()):
        raise models.ModelError(f"{split} is incomplete: " + ", ".join(sorted(names)))
    count = counts.pop()
    if missing := [str(n) for n in range(1, count + 1) if n not in parts]:
        raise models.ModelError(
            f"{split} is incomplete: of its {count} parts it lacks "
            f"{', '.join(missing)}; found " + ", ".join(sorted(names))
        )
    return [parts[n][1] for n in range(1, count + 1)]


# The weight types of the vision projectors Splash loads. A projector's
# precision is the first of them its tensors hold (read_projector): the type
# of its quantized matrices where it has any, the least precise first, else
# F16 where it holds F16 weights, else BF16, else F32.
PROJECTOR_TYPES = ("Q4_1", "Q8_0", "F16", "BF16", "F32")


def split_parts(target):
    """The files of the local GGUF target, in split order: every part of the
    split GGUF it is one part of, the root target of the files beside it that
    holds it (root_targets), as its directory names them; else target alone.
    target is its directory entry (_entry), whatever spelling of the entry's
    name it is given in. A whole file of the same model beside split parts,
    such as their merge, is a target of its own; a vision projector's part
    (named mmproj) is no target's and passes on alone."""
    beside = [path.name for path in target.parent.iterdir() if path.is_file()]
    entry = _entry(target, beside)
    for found in root_targets(beside):
        if found.split and entry in found.files:
            return split_order(
                found.files, f"the split GGUF {found.name} in {target.parent}"
            )
    return [target.name]


def _entry(target, names):
    """The name of target among names, its directory's files: its own, or,
    as a case- or normalization-insensitive file system (APFS) finds a file
    by another spelling of its name, the name of the same file."""
    if target.name in names:
        return target.name
    return next(
        (name for name in names if (target.parent / name).samefile(target)),
        target.name,
    )


def select_vision(repo, family):
    """The name and header of the GGUF repository's vision projector for
    family's tower, chosen by content among its root GGUF files named
    mmproj, whatever the publisher calls them: a projector Splash loads
    (read_projector) of the family's projector type (another type's, such
    as a muse-glimmer one beside a muse-glimmer-1.5 one, is passed over) and
    of a weight type the family's tower takes, preferred in its order
    (ModelFamily.projectors: BF16, F32, then F16 for Qwen's; Q8_0 last for
    Inkling's; Q8_0, then Q4_1, last for Muse Glimmer's). Each header costs
    a few range requests."""
    usable, found = {precision: [] for precision in family.projectors}, []
    for name in filter(projector_named, root_ggufs(repo.files)):
        try:
            header, precision, kind = read_projector(repo, name)
        except models.ModelError as error:
            # A header Splash cannot read is no projector it loads.
            found.append(f"{name} ({error})")
            continue
        loads, description = projector_fit(header, precision, kind, family)
        found.append(f"{name} ({description})")
        if loads:
            usable[precision].append((name, header))
    for precision, projectors in usable.items():
        if len(projectors) == 1:
            return projectors[0]
        if projectors:
            raise models.VisionError(
                f"several {precision} vision projectors, "
                + ", ".join(name for name, _ in projectors)
                + ", describe no single tower"
            )
    raise models.VisionError(
        f"the GGUF repository has no {wanted_projector(family)} ("
        + ("; ".join(found) or "no GGUF named mmproj")
        + ")"
    )


def projector_fit(header, precision, kind, family):
    """Whether family's tower loads a projector as read_projector read it
    (its header, precision and kind): a clip projector of the family's type
    (ModelFamily.projector_type) of a weight type it takes
    (ModelFamily.projectors); and how a refusal describes it, its kind and,
    where it is of another type, its type."""
    if precision is not None:
        if (other := gguf.projector_type(header)) != family.projector_type:
            return False, f"{kind}, projector type {other}"
    return precision in family.projectors, kind


def wanted_projector(family):
    """The projectors family's tower loads, as a refusal names them."""
    return (
        f"{family.projector_type} vision projector of "
        f"{either(family.projectors)} weights"
    )


def either(names):
    """names as a choice of them: A, B or C."""
    *others, last = names
    return f"{', '.join(others)} or {last}" if others else last


def read_projector(repo, name):
    """The header of the GGUF name in repo; the precision of a vision
    projector Splash loads (a clip model of BF16, F32 or F16 weights, or of
    Q8_0 or Q4_1 matrices beside them), named by its weight types
    (PROJECTOR_TYPES), else None; and how a refusal describes it,
    ARCHITECTURE: TYPES. The tower runs in BF16 and preparation rounds no
    float weight: it converts F32 and F16 only where every value is exact,
    as in an F16 projector made from a BF16 tower, where F16 rounds the
    smallest BF16 weights onto its subnormal grid and what that keeps is
    still a BF16. Q8_0 and Q4_1 projections it keeps as they are, for the
    towers whose family takes such projectors (ModelFamily.projectors)."""
    with repo.open(name) as stream:
        header = gguf.Metadata(stream, tensors=True)
    architecture = header.values.get("general.architecture")
    types = {
        gguf.TENSOR_TYPES.get(kind, f"type {kind}") for kind in header.tensors.values()
    }
    precision = None
    if architecture == "clip" and types and types <= set(PROJECTOR_TYPES):
        precision = next(p for p in PROJECTOR_TYPES if p in types)
    return header, precision, f"{architecture}: {', '.join(sorted(types))}"


def _model_check(target_format, vision_format, config, headers, draft):
    """The engine's answer of check_model's check, of a known family."""
    arguments = ["model-check", target_format, vision_format, str(config)]
    if headers is not None:
        arguments.append(str(headers))
    if draft is not None:
        arguments.append(str(draft))
    checked = json.loads(models.run_engine(arguments, "model check"))
    if families.named(name := checked["family"]) is None:
        raise models.ModelError(f"no DFlash2 draft is known for the {name} family")
    return checked


def check_model(target_format, vision_format, config, *, headers=None, draft=None):
    """The family the engine finds a model's configuration to describe, by
    the rules it holds the model's assembly to at every start (its
    model-check command): config, the target's configuration, with the
    source formats the record names; headers, the directory of the target's
    headers (a GGUF's, gguf_target, or its shards', safetensors_headers),
    each tensor of which it plans as it loads it; and draft, its draft's
    config.json once chosen. A ModelError gives the engine's reason when it
    refuses them."""
    checked = _model_check(target_format, vision_format, config, headers, draft)
    return families.named(checked["family"])


def check_headers(target_format, config, headers):
    """check_model of a target and the directory of its headers, before any
    download, having said what its weights take where --weights changes how
    they load (weights_note)."""
    checked = _model_check(target_format, "none", config, headers, None)
    if note := weights_note(checked):
        print(note, flush=True)
    return families.named(checked["family"])


def weights_note(checked):
    """What a target's weights take under each --weights, as the engine's
    model check of its headers planned them (checked: its weight_bytes),
    said where they take more as stored than this Mac's GPU holds of a start
    (its memory_budget_bytes, the engine's automatic budget) and less under
    --weights auto, which loads its BF16 and F16 projections, experts and
    head as Q8_0 (quantizable_weights): where auto's fit that budget, the
    option that loads them; where they take more than it either way, that a
    MoE model's routed experts stream from the SSD and a dense model does not
    load; else None, as for every target that fits as stored."""
    sizes, budget = checked.get("weight_bytes"), checked.get("memory_budget_bytes")
    if not checked.get("quantizable_weights") or not sizes or not budget:
        return None
    stored, quantized = sizes["original"], sizes["auto"]
    if stored <= budget:
        return None
    # In GiB, as a Mac's memory is sold.
    taken = (
        f"Its weights take {stored / 2**30:.1f} GiB as stored (--weights "
        f"original, the default) and {quantized / 2**30:.1f} GiB under --weights "
        "auto, which loads its BF16 and F16 projections, experts and head as "
        f"Q8_0; this Mac's GPU holds at most {budget / 2**30:.1f} GiB of a start"
    )
    if quantized <= budget:
        return (
            f"{taken}: start it with --weights auto (Weights: Auto in the app), "
            "or as stored a MoE model's routed experts stream from the SSD and a "
            "dense model does not load."
        )
    return (
        f"{taken}, less than its weights take either way: a MoE model's routed "
        "experts stream from the SSD under either, and a dense model does not "
        "load."
    )


def inspect_target(repo, variant, language_only, scratch):
    """What the target repository supplies, from metadata alone: a GGUF
    header read by range requests, or an MLX config and shard index, and the
    family the engine finds its configuration to describe. A :VARIANT names a
    GGUF, and so does a repository without a safetensors checkpoint; a GGUF's
    configuration and headers are written into scratch. The target's text
    configuration is checked first, then its vision tower and the tower's
    configuration, so a model Splash cannot serve is refused for that,
    whatever its tower; a refusal of the tower alone names --language-only,
    but for a family that serves text instead (with_text_fallback)."""

    def inspect(text_only):
        # Each inspection writes into a scratch directory of its own.
        into = Path(tempfile.mkdtemp(dir=scratch))
        if variant is not None or not any(
            n.endswith(".safetensors") for n in repo.files
        ):
            return _gguf_target(repo, variant, text_only, into)
        return mlx_target(repo, text_only, into)

    try:
        return with_text_fallback(inspect, language_only)
    except models.VisionError as error:
        raise models.VisionError(
            f"{error}; use --language-only to serve text only"
        ) from None


def with_text_fallback(inspect, language_only):
    """inspect(language_only)'s target, but where its tower is refused, for a
    family that serves text instead (ModelFamily.text_fallback), its text
    target, the refusal its vision_note; another family's refusal stands."""
    try:
        return inspect(language_only)
    except models.VisionError as error:
        if language_only:
            raise
        refusal = error
    # Its text configuration passed before its tower was refused, and the
    # first inspection named any GGUF it chose (_gguf_target): the second
    # says nothing.
    with contextlib.redirect_stdout(io.StringIO()):
        text = inspect(True)
    if not text.family.text_fallback:
        raise refusal
    return replace(text, vision_note=str(refusal))


def check_vision(target, paths, scratch, *, headers=False):
    """Refuse target's tower, as a VisionError, where the engine cannot
    prepare it from its files as every start does (the engine's
    vision-check): of a configuration or quantization it does not take, of names
    it does not bind, of types or shapes it does not read, or of a weight not
    exactly a BF16. With headers, of the tower's files' headers alone, before
    any download: all but the last, which headers do not show. An engine
    that cannot run the check gives a ModelError instead. paths maps the
    target's file names to their local files, or headers, linked into
    scratch as an installation links them."""
    root = Path(tempfile.mkdtemp(dir=scratch))
    for path, name in target.files.items():
        if path.startswith("vision/"):
            (root / path).parent.mkdir(exist_ok=True)
            (root / path).symlink_to(paths[name])
    arguments = [target.format, target.vision_format, str(target.config), str(root)]
    if headers:
        arguments.append("headers")
    try:
        models.run_engine(["vision-check", *arguments], "vision check")
    except models.EngineRefusal as error:
        # The engine names the link it read: the refusal, which a record
        # keeps (vision_unavailable), names the target's file.
        refusal = str(error)
        for path, name in target.files.items():
            refusal = refusal.replace(str(root / path), name)
        raise models.VisionError(f"its vision tower: {refusal}") from None


def prepared_tower(target, paths, scratch, text):
    """target once the engine prepared its tower from paths (check_vision);
    where it refuses, for a family that serves text instead
    (ModelFamily.text_fallback), text(), its text target, the refusal its
    vision_note; another family's refusal stands."""
    if target.vision_format == "none":
        return target
    try:
        check_vision(target, paths, scratch)
    except models.VisionError as refusal:
        if not target.family.text_fallback:
            raise
        with contextlib.redirect_stdout(io.StringIO()):
            return replace(text(), vision_note=str(refusal))
    return target


def _gguf_target(repo, variant, language_only, scratch):
    sizes = {name: size for name, (size, _) in repo.sizes.items()}
    names, by_ending = select_gguf(repo.files, variant, sizes)
    name = names[0] if len(names) == 1 else f"{len(names)} split files {names[0]} ..."
    if by_ending:
        # -VARIANT or .VARIANT, by the character before it in the name, past
        # a shared table's ending (table_choice).
        variant = table_choice(repo.files, variant)[1]
        ending = model_of(names[0])[-len(variant) - 1] + variant
        print(
            f"No GGUF is named for :{variant} alone; using {name}, the only one "
            f"whose name ends in {ending}.",
            flush=True,
        )
    last = ""
    if names[-1].startswith(SHARED_TABLES):
        # And how :VARIANT takes each other table, which a small disk may want
        # (table_choice); an installation keeping its table has no other
        # (_keeping_table).
        base = table_choice(repo.files, variant)[1]
        last = f", its last part {sized(names[-1], sizes)}" + "".join(
            f"; :{base}{table_ending(other)} takes {sized(other, sizes)}"
            for other in shared_tables(repo.files)
            if base and other != names[-1]
        )
    print(f"Selected {name} from {repo.name}{last}.", flush=True)
    return gguf_target(
        repo, names, scratch, projector=None if language_only else select_vision
    )


def gguf_target(repo, names, scratch, *, projector=None):
    """The GGUF target whose files in repo are names, one or a split GGUF's
    parts in split order, its configuration and headers written into
    scratch. projector, for a model that serves images, gives the name and
    header of its vision projector in repo for the family's tower
    (select_vision): called once the text configuration passed, for a family
    whose models have a vision tower; the others serve text only."""
    # A split GGUF's parts lie side by side in target/, where the native
    # loader finds them by their -0000K-of-0000N names (part_names), and their
    # headers in scratch's target/, where the engine's model check finds them.
    linked = part_names(names)
    files = {"target/" + link: part for link, part in zip(linked, names, strict=True)}
    target = scratch / "target"
    target.mkdir()
    # The first part's metadata describes the model. Of a later part's
    # metadata the engine decodes split.no alone, which its model check
    # finds in the header written here, and the inspection decodes none:
    # nothing of a later part is kept once its header is written.
    first = None
    for link, part in zip(linked, names, strict=True):
        with repo.open(part) as stream:
            header = gguf.Metadata(stream, tensors=True, values=first is None)
        (target / link).write_bytes(header.raw)
        first = first or header
    config = scratch / "config.json"
    config.write_bytes(models.json_bytes(gguf.model_config(first)))
    family = check_headers("gguf", config, target)
    vision_format = "none"
    if projector is not None and family.vision:
        name, vision_header = projector(repo, family)
        try:
            _validate_processor(gguf.processor_config(vision_header), family)
            vision_config = gguf.model_config(first, vision_header)
        except models.ModelError as error:
            raise models.VisionError(f"vision projector {name}: {error}") from None
        config.write_bytes(models.json_bytes(vision_config))
        # The engine's refusal refuses the projector; an engine that cannot
        # run the check fails the inspection, as check_vision's does.
        try:
            check_model("gguf", "gguf", config, headers=target)
        except models.EngineRefusal as error:
            raise models.VisionError(f"vision projector {name}: {error}") from None
        files[assembly.GGUF_VISION] = name
        vision_format = "gguf"
    return Target("gguf", vision_format, config, target, family, files)


def mlx_target(repo, language_only, scratch):
    """The MLX target in repo, which serves images unless language_only or
    its family has no vision tower (family.vision), as _gguf_target's. Its
    tokenizer files are all its root's or, where only TOKENIZER_COMPAT holds
    a tokenizer.json, all that directory's: one tokenizer's files. One that
    holds neither but a tiktoken tokenizer (TIKTOKEN_MODEL) is served its
    family's release's (Target.tokenizer), but for a chat template of its
    own, and refused for a family without one. Once its configuration
    passed, its shards' headers are written into a directory of scratch, and
    the engine plans the target from them as every start plans its
    checkpoint, and binds its tower from its shards' headers as every start
    binds it, before any download (check_vision)."""
    compat = TOKENIZER_COMPAT + "tokenizer.json" in repo.files
    tokenizer = (
        TOKENIZER_COMPAT if compat and "tokenizer.json" not in repo.files else ""
    )
    tiktoken = (
        not compat
        and "tokenizer.json" not in repo.files
        and TIKTOKEN_MODEL in repo.files
    )
    required = {"config.json", tokenizer + "tokenizer_config.json"}
    if not tiktoken:
        required.add(tokenizer + "tokenizer.json")
    missing = sorted(required - repo.files)
    processor = any(n in repo.files for n in PROCESSOR_FILES)

    def refuse(refusal, missing):
        raise refusal(
            f"target repository {repo.name} is missing: {', '.join(missing)}. "
            "Configuration, tokenizer and processor must come from the target "
            "repository"
        )

    if missing:
        # Before the family is known, a processor is asked for unless text only.
        if not (language_only or processor):
            missing.append(" or ".join(PROCESSOR_FILES))
        refuse(models.ModelError, missing)
    config = repo.file("config.json")
    checked = _model_check("mlx-affine", "none", config, None, None)
    family = families.named(checked["family"])
    if tiktoken and family.tokenizer_release is None:
        raise models.ModelError(
            f"target repository {repo.name} holds only a tiktoken tokenizer "
            f"({TIKTOKEN_MODEL}), which Splash does not load, and no tokenizer.json "
            f"at its root or in {TOKENIZER_COMPAT}"
        )
    # The target's shards: those holding a tensor other than a tower's, as
    # the engine names a tower's (vision_prefixes). A tower in a shard of its
    # own is not the target's (an OptiQ checkpoint keeps it in a
    # subdirectory).
    tower = tuple(checked["vision_prefixes"])
    shards = _weight_files(repo, exclude=tower)
    headers = safetensors_headers(repo, shards, scratch)
    check_headers("mlx-affine", config, headers)
    # Serving text only drops the processor requirement and no other; so does
    # a family without a vision tower, which serves text only.
    vision = not language_only and family.vision
    if vision and not processor and not family.image_format.defaulted:
        # A checkpoint that lacks only the processor can serve text.
        refuse(models.VisionError, [" or ".join(PROCESSOR_FILES)])
    files = {path: "config.json" for path in ("config.json", "tokenizer/config.json")}
    # A tiktoken tokenizer's chat template, where it keeps one beside it,
    # renders its chats over its release's (borrowed_tokenizer).
    names = (CHAT_TEMPLATE,) if tiktoken else TOKENIZER_FILES
    files |= {
        "tokenizer/" + n: tokenizer + n for n in names if tokenizer + n in repo.files
    }
    files |= {"target/" + n: n for n in shards}
    vision_format = "none"
    if vision:
        # The text passed, so a refusal of the tower's processor, shards,
        # configuration or tensors refuses the vision alone.
        try:
            _validate_processor(_image_processor(repo, family), family)
            shards = _weight_files(repo, tower)
            tower_headers = shards and safetensors_headers(repo, shards, scratch)
        except models.ModelError as error:
            raise models.VisionError(str(error)) from None
        if not shards:
            raise models.VisionError(f"{repo.name} has no vision tower")
        vision_format = "safetensors"
        try:
            check_model("mlx-affine", vision_format, config)
        except models.EngineRefusal as error:
            raise models.VisionError(str(error)) from None
        files |= {"vision/" + n: n for n in shards}
    target = Target(
        "mlx-affine",
        vision_format,
        config,
        headers,
        family,
        files,
        tokenizer=family.tokenizer_release if tiktoken else None,
    )
    if vision:
        check_vision(
            target, {n: tower_headers / n for n in shards}, scratch, headers=True
        )
    return target


def borrowed_tokenizer(repo, release, resolve):
    """(release's repository, its tokenizer files by assembly path) for the
    MLX target in repo that holds only a tiktoken tokenizer
    (Target.tokenizer): each file of release's tiktoken tokenizer
    (TokenizerRelease.files) must be repo's too, byte for byte, before
    release's repository is resolved, resolve(), and its tokenizer files
    downloaded (release_tokenizer). A ModelError refuses any other. A chat
    template repo keeps of its own renders its chats instead (mlx_target),
    which is said where it is not release's."""
    pinned = dict(release.files)
    unserved = (
        f"; Splash does not load a tiktoken tokenizer, and {repo.name} holds no "
        f"tokenizer.json at its root or in {TOKENIZER_COMPAT}"
    )
    if missing := sorted(set(pinned) - repo.files):
        raise models.ModelError(
            f"{repo.name} holds no {', '.join(missing)} of {release.repo}'s "
            "tiktoken tokenizer" + unserved
        )
    # File by file, as the draft's configuration is read (_draft): a check of
    # a few small files is no download of the commit's, which would record
    # it as the default branch's (hub._record_default_branch) before its
    # weights, or a refused tokenizer's commit that has none.
    own = {n: repo.file(n) for n in set(pinned) | ({CHAT_TEMPLATE} & repo.files)}
    if changed := sorted(n for n in pinned if models.sha256(own[n]) != pinned[n]):
        raise models.ModelError(
            f"{repo.name}'s {', '.join(changed)} "
            f"{'is' if len(changed) == 1 else 'are'} not {release.repo}'s, whose "
            f"{TOKENIZER_COMPAT} tokenizer serves only its own" + unserved
        )
    source = resolve()
    files = release_tokenizer(source)
    released = files.get("tokenizer/" + CHAT_TEMPLATE)
    if CHAT_TEMPLATE in own and (
        released is None or own[CHAT_TEMPLATE].read_bytes() != released.read_bytes()
    ):
        print(
            f"{repo.name} renders chats with its own {CHAT_TEMPLATE}, not "
            f"{release.repo}'s.",
            flush=True,
        )
    return source, files


def release_tokenizer(source):
    """The tokenizer files of a TokenizerRelease's repository, source, at its
    commit, downloaded, by assembly path: each of TOKENIZER_FILES its
    TOKENIZER_COMPAT holds, which must hold a tokenizer.json and its
    tokenizer_config.json."""
    names = {
        TOKENIZER_COMPAT + n
        for n in TOKENIZER_FILES
        if TOKENIZER_COMPAT + n in source.files
    }
    needed = {
        TOKENIZER_COMPAT + "tokenizer.json",
        TOKENIZER_COMPAT + "tokenizer_config.json",
    }
    if missing := sorted(needed - names):
        raise models.ModelError(f"{_at(source)} is missing: {', '.join(missing)}")
    return {
        "tokenizer/" + name.removeprefix(TOKENIZER_COMPAT): path
        for name, path in source.download(names).items()
    }


def _image_processor(repo, family):
    """An MLX target's image processor configuration, from the first of
    PROCESSOR_FILES the repository has, or its processor class's defaults
    where the family's has no other (ImageFormat.defaulted)."""
    if not any(name in repo.files for name in PROCESSOR_FILES):
        return {}
    if "preprocessor_config.json" in repo.files:
        return models.read_json(repo.file("preprocessor_config.json"))
    config = models.read_json(repo.file("processor_config.json")).get("image_processor")
    if config is None and family.image_format.defaulted:
        return {}
    if not isinstance(config, dict):
        raise models.VisionError(
            f"{repo.name}'s processor_config.json has no image_processor"
        )
    return config


def _weight_files(repo, prefix="", exclude=None):
    """The checkpoint's shards holding a tensor whose name starts with prefix,
    and not with exclude (each a string or a tuple of them). exclude filters
    an index's shards; a single model.safetensors is always the checkpoint's."""
    if "model.safetensors.index.json" in repo.files:
        index = models.read_json(repo.file("model.safetensors.index.json"))
        weights = index.get("weight_map")
        if not isinstance(weights, dict) or not weights:
            raise models.ModelError("invalid safetensors shard index")
        if not all(isinstance(name, str) for name in weights.values()):
            raise models.ModelError("invalid safetensors shard filename")
        names = {
            file
            for tensor, file in weights.items()
            if tensor.startswith(prefix)
            and not (exclude and tensor.startswith(exclude))
        }
    elif "model.safetensors" in repo.files:
        # One file: its header is read only to look for prefix.
        holds = not prefix or any(
            tensor.startswith(prefix)
            for tensor in _safetensors_tensors(repo, "model.safetensors")
        )
        names = {"model.safetensors"} if holds else set()
    else:
        raise models.ModelError("model has no safetensors checkpoint")
    if unusable := sorted(
        name
        for name in names
        if name not in repo.files or "/" in name or not name.endswith(".safetensors")
    ):
        raise models.ModelError(
            "checkpoint has missing or unsupported shards: " + ", ".join(unusable)
        )
    return names


def _safetensors_header(repo, name):
    """A safetensors file's header, read on demand, without a download: its
    bytes, its length (8 bytes, little-endian) and the JSON object after it,
    and that object. A header is tens of kilobytes, which one range request
    of its length and 64 KiB more reads, and a second the rest of a longer
    one."""
    with repo.open(name, block_size=1 << 16) as stream:
        prefix = stream.read(8)
        size = int.from_bytes(prefix, "little")
        # The native checkpoint reader's bound on one header, the safetensors
        # format's own.
        if len(prefix) != 8 or not 2 <= size <= 100_000_000:
            raise models.ModelError(f"invalid safetensors header in {name}")
        text = stream.read(size)
        try:
            header = json.loads(text)
        except (ValueError, RecursionError) as error:
            # Not UTF-8 or not JSON, or past the reader's bounds (read_json).
            raise models.ModelError(f"invalid safetensors header in {name}") from error
    if len(text) != size or not isinstance(header, dict):
        raise models.ModelError(f"invalid safetensors header in {name}")
    return prefix + text, header


def _safetensors_tensors(repo, name):
    """The tensor names in a safetensors file's header (_safetensors_header)."""
    return set(_safetensors_header(repo, name)[1]) - {"__metadata__"}


# The shards' headers safetensors_headers reads at once.
HEADER_READERS = 8


def safetensors_headers(repo, shards, scratch):
    """A new directory of scratch holding each of the shards of repo's
    checkpoint as its header alone (_safetensors_header), under its name:
    what the engine's model check plans the target from before any download,
    as it plans a GGUF from its headers (check_model)."""
    directory = Path(tempfile.mkdtemp(prefix="headers-", dir=scratch))
    names = sorted(shards)

    def read():
        # Validate each header but keep only its bytes, so the checkpoint's
        # parsed tensor dictionaries do not all stay in memory.
        with ThreadPoolExecutor(HEADER_READERS) as pool:
            return list(pool.map(lambda n: _safetensors_header(repo, n)[0], names))

    # On a thread of its own, so that Ctrl+C stops the wait for the reads in
    # flight at once, as a download's (hub._interruptible): a read stalled
    # where the network is gone takes its timeout and retries, a minute.
    for name, header in zip(names, hub._interruptible(read)):
        (directory / name).write_bytes(header)
    return directory


def _validate_processor(config, family):
    """Splash prepares images one way for each family's tower
    (server/images.py, ModelFamily.image_format): patches of its side and
    temporal slots (ImageFormat.temporal_patch: Qwen's 16 pixels in two,
    Inkling's 20 in one, Hy4-flash's 16 in one, of at least 4,096 and at most
    4,194,304 pixels), merged 2x2 and normalized to [-1, 1]. A processor
    configuration asking for another is
    rejected before any download; it is not installed, since nothing reads
    it. Inkling's processor (transformers' Inkling2ImageProcessor) states a
    token's side instead, its patches' merged 2x2, and a value it leaves out
    is its class's default, which a checkpoint without one keeps throughout
    (ImageFormat.defaulted)."""
    if family.image_format.name == "inkling":
        # Its class's values, and a GGUF projector's patch and merge (as
        # gguf.processor_config states them); a value left out is the
        # default, and temporal_patch_size, which the class ignores, any.
        token = 2 * family.image_format.patch
        expected = {
            "size": {"height": token, "width": token},
            "patch_size": family.image_format.patch,
            "merge_size": 2,
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
            "rescale_factor": 1 / 255,
            "do_rescale": True,
            "do_normalize": True,
            "do_convert_rgb": True,
        }
        if any(config.get(key, value) != value for key, value in expected.items()):
            raise models.ModelError("unsupported vision preprocessing configuration")
        return
    expected = {
        "patch_size": family.image_format.patch,
        "merge_size": 2,
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5],
        **family.image_format.processor,
    }
    if family.image_format.temporal_patch > 1:
        expected["temporal_patch_size"] = family.image_format.temporal_patch
    elif "temporal_patch_size" in config and "temporal_patch_size" not in expected:
        raise models.ModelError("unsupported vision preprocessing configuration")
    if any(config.get(key) != value for key, value in expected.items()):
        raise models.ModelError("unsupported vision preprocessing configuration")


def prepare(selection):
    """Start selection's model, installing what it needs: the installed
    assembly of the resolved commits, or a new commit installed and published
    atomically, or the verified installation when the Hub cannot answer or the
    new commit cannot be installed; and return what it did (UPDATED and the
    other outcomes). A Splash package is refused (models.refuse_package)."""
    kind = models.installation_kind(selection.link)
    if kind == models.PACKAGE:
        models.refuse_package(
            selection.model,
            models.read_json(selection.link / "manifest.json"),
            selection.link,
        )
    installed = None
    if kind == models.ASSEMBLY:
        try:
            installed = assembly.verify(selection.link)
        except (models.ModelError, OSError) as error:
            print(f"Reinstalling {selection.model}: {error}", flush=True)
    installed_commit = installed and installed["sources"]["target"]["revision"]
    target = hub.Repository.resolve(
        selection.repo_id,
        selection.revision,
        installation=selection.link,
        installed=installed_commit,
    )
    if installed_commit is None:
        target = _cached_holding(selection, target)
    if installed is None and "manifest.json" in target.files:
        with hub.as_model_errors(f"cannot install {selection.model}"):
            manifest = models.read_json(target.file("manifest.json"))
        models.refuse_package(selection.model, manifest)
    if installed is not None and target.revision == installed_commit:
        return _start_installed(selection, target, installed)
    return _install_commit(selection, target, installed)


def _cached_holding(selection, target):
    """target, or, where it stands in from the Hub cache for the default
    branch and lacks the GGUF selection's :VARIANT names, the newest cached
    snapshot that holds that model whole, named in the log. The cache's
    record of the branch can name a snapshot that holds only what an
    interrupted download of the branch's new commit fetched (a projector of
    1 GB of 17), while an older snapshot holds every file; offline, that one
    installs. A snapshot holds the model when the target inspects from it,
    its tower too unless the selection is text only, and it has each of the
    target's files. A selection that names no variant never stands in on
    another snapshot: whatever single GGUF that one holds is not what the
    Hub would select. None holding the model: target stands where a
    snapshot held its text, for the install to word what it lacks, and
    otherwise the selection is refused, naming the commits looked at."""
    if (
        not target.unreachable_reason
        or target.paths is None
        or selection.revision is not None
        or selection.variant is None
    ):
        return target
    commits = list(dict.fromkeys([target.revision, *hub.cached_snapshots(target.name)]))
    text_held = False
    for commit in commits:
        cached = (
            target
            if commit == target.revision
            else hub.Repository.cached(
                target.name,
                commit,
                unreachable_reason=target.unreachable_reason,
                unreachable_kind=target.unreachable_kind,
            )
        )
        with (
            tempfile.TemporaryDirectory(prefix="splash-target-") as scratch,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            try:
                inspected = inspect_target(
                    cached, selection.variant, selection.language_only, Path(scratch)
                )
            except models.VisionError:
                text_held = True
                continue
            except models.ModelError:
                continue
        if not set(inspected.files.values()) <= cached.files:
            continue
        if inspected.vision_note is not None and not selection.language_only:
            # Its text, without the tower another snapshot may hold.
            text_held = True
            continue
        if cached is not target:
            print(
                f"The Hub cache's {target.name}@{target.revision[:12]}, its "
                f"record of the default branch, lacks {selection.model}; "
                f"taking {commit}, the newest cached snapshot that holds it.",
                flush=True,
            )
        return cached
    if text_held:
        return target
    raise models.ModelError(
        f"cannot install {selection.model}: could not reach the Hub "
        f"({target.unreachable_reason}), and no cached commit of {target.name} "
        f"holds :{selection.variant} whole (looked at "
        f"{', '.join(commit[:12] for commit in commits)})",
        kind=target.unreachable_kind,
    )


def component_link(root, base):
    """One replaceable component selection per installation, hidden from
    model listings. Its serving process receives the immutable assembly
    path, never this mutable link."""
    return root / ".selections" / ("components-" + hub.pin_owner(base))


def _unlink(link):
    """Drop a selection and its pins, keeping any held assembly pinned."""
    record = assembly.recorded(link)
    pins = assembly.pins(record) if record else ()
    refs = [ref for path, _ in pins for ref in hub.pins_of(path, link)]
    if pins and assembly.is_held(link.resolve()):
        for path, repo in pins:
            hub.pin(path, repo, link.resolve())
    link.unlink()
    for ref in refs:
        with models.freeing():
            hub.unpin(ref)


def remove(selection):
    """Remove selection's installation, and what of its sources nothing else
    uses, and return the bytes freed in the Hub cache: its selection link,
    then its pins, and its assembly, which nothing links or holds any more,
    with the files of its Hub snapshots no remaining installation links
    (assembly.collect_garbage). The model alone takes every selection of it
    (_selections_of). An installation a server holds is refused: it is
    stopped first. Once a link is gone the model is removed, and what follows
    only frees space: a failure is a warning, and the rest goes on."""
    root = selection.models_root
    with models.installation_lock(root):
        if models.installation_kind(selection.link) != models.ASSEMBLY:
            raise models.ModelError(f"{selection.model} is not installed in {root}")
        links = _selections_of(selection)
        # The assemblies they name, which go as a deletion asks.
        removed = {link.resolve() for link in links}
        if any(assembly.is_held(path) for path in removed):
            raise models.ModelError(
                f"{selection.model} is being served: stop it, then remove it"
            )
        for link in links:
            # A record that cannot be read names no pins: its snapshots then
            # keep their files, as another models root's do. Its pins are
            # named while the link is there: its name on disk names their
            # owner (hub.pin_owner).
            _unlink(link)
        return assembly.collect_garbage(root, removed=removed)


def _selections_of(selection):
    """The selection links removing selection takes: its own, and for the
    model alone, named without source options, every selection of that model.
    A start with Text only or a draft of its own has a link no list shows,
    whose files nothing could delete once the model's row is gone. Its own
    comes last, so that a removal cut short can be asked for again."""
    links = []
    if not (
        selection.revision
        or selection.language_only
        or selection.draft_model
        or selection.draft_revision
    ):
        # A case-insensitive volume can list this very link under a different
        # spelling. Compare links themselves, not the assemblies they point to.
        own = selection.link.lstat()
        for link in models.selection_links(selection.models_root):
            if os.path.samestat(own, link.lstat()):
                continue
            record = assembly.recorded(link)
            if not record or not assembly.matches_hub_model(record, selection.model):
                continue
            # On a case-sensitive volume two spellings can have separate
            # installations. Only remove selections of this one.
            base = selection.models_root / record["model"]
            if base.is_symlink() and os.path.samestat(own, base.lstat()):
                links.append(link)
    # Removing a particular selection (including a text-only install)
    # also takes the local overrides derived from just that selection.
    component = component_link(selection.models_root, selection.link)
    if component.is_symlink() and component not in links:
        links.append(component)
    return [*links, selection.link]


def _start_installed(selection, target, installed):
    """Start the verified installation of the target's commit, assembled again
    first when its draft moved or this release changes it (_changes). The
    draft's repository is asked only when the Hub answered for the target, so
    a commit revision holds its draft too. Assembling it again reads the Hub
    cache alone: the snapshots the installation links (assembly.source). One
    that lacks its family's tower asks the Hub for its commit's listing, and
    downloads the tower it names (_lacks_tower)."""
    if target.unreachable_reason:
        print(
            f"Could not reach the Hub ({target.unreachable_reason}); "
            f"using the installed {selection.repo_id}@{target.revision[:12]}.",
            flush=True,
        )
    family = families.named(installed["family"])
    if family:
        refuse_context(family, selection.max_context)
    draft = family and _resolve_draft(family, selection, installed, target)
    if family and uses_hy4_mtp(
        family, selection.link / "config.json", selection.draft_model
    ):
        draft = HY4_MTP
    if draft and draft.unreachable_reason:
        print(
            f"Could not reach the Hub ({draft.unreachable_reason}); "
            f"using the installed draft {_at(draft)}.",
            flush=True,
        )
    answered = target.listed and not (draft and draft.unreachable_reason)
    changes = _changes(installed, family, draft)
    # An installation that lacks the tower its family serves (_lacks_tower)
    # takes it in once the Hub answers for its commit: the Hub's listing names
    # a GGUF's projector, which downloads, where the snapshots the
    # installation links hold none. Until then, and for a repository whose
    # tower Splash cannot serve, it serves text only.
    tower = _lacks_tower(selection, installed)
    if tower:
        # The Hub's listing of the commit, which a commit revision resolves
        # without: one request, which a listing without a tower Splash serves
        # is not asked again for (vision_unavailable).
        listing = target
        if not listing.listed and not target.unreachable_reason:
            with suppress(models.ModelError, OSError):
                listing = hub.Repository.resolve(selection.repo_id, target.revision)
        if listing.listed:
            print(
                f"Updating {selection.model}: its family serves images now.",
                flush=True,
            )
            try:
                _install(selection, listing, installed, draft)
                return UPDATED if answered else UNREACHABLE
            except (models.ModelError, OSError) as error:
                # A projector that cannot download, say: it serves text, and
                # what else changed is assembled from the snapshots it links.
                # The update it was started for did not happen: kept.
                models.warn(
                    f"{selection.model} serves text only for now; cannot take in "
                    f"its vision tower: {error}"
                )
                _start_as_installed(selection, installed, draft, changes, answered)
                return KEPT
    return _start_as_installed(selection, installed, draft, changes, answered)


def _start_as_installed(selection, installed, draft, changes, answered):
    """Start installed serving what it serves, assembled again first for
    changes (_changes) or where it no longer verifies, and return what that
    did. A moved draft that cannot be fetched leaves the installed one in the
    assembly (_draft): the update the start was made for did not happen, and
    it kept the installation (KEPT), whatever else it assembled again."""
    if changes:
        print(f"Updating {selection.model}: {'; '.join(changes)}.", flush=True)
        assembled = _keeping_installation(
            selection,
            installed,
            f"update it ({'; '.join(changes)})",
            lambda: _reassemble(selection, installed, draft),
        )
        if not assembled or (draft and assembled.identity() != draft.identity()):
            return KEPT
        return UPDATED if answered else UNREACHABLE
    if (replaced := _retain_installed(selection)) is None:
        print(
            f"Splash model {selection.model} is already installed in {selection.link}",
            flush=True,
        )
        return UP_TO_DATE if answered else UNREACHABLE
    # A concurrent installation replaced or damaged the assembly after it was
    # verified: no verified installation is left to keep.
    print(f"Reinstalling {selection.model}: {replaced}", flush=True)
    _reassemble(selection, installed, draft)
    return UPDATED if answered else UNREACHABLE


def _reassemble(selection, installed, draft):
    """Assemble installed again from the snapshots it links (assembly.source),
    to serve what it serves: one that serves text only stays so, whatever its
    snapshots hold, its record keeping what the Hub's listing said of its
    tower (assembly_record), and it replaces no assembly of its commit that
    another start gave its tower since (publish); return the draft it
    assembled (_install)."""
    text_only = installed["vision_format"] == "none"
    return _install(
        selection,
        assembly.source(installed, "target"),
        installed,
        draft,
        language_only=text_only,
        keep_tower=text_only,
    )


def _lacks_tower(selection, installed):
    """Whether installed, a verified assembly of selection, serves text only
    though its family serves images and the selection asks for them, and the
    Hub's listing of its commit was not found without a tower Splash serves
    (vision_unavailable): one assembled while its family served text only
    (Inkling-2-Mini's before 1.7.3), or from the Hub cache."""
    family = families.named(installed["family"])
    # Older engines cached this refusal for every Muse checkpoint. Recheck
    # it once, preserving all other refusals and explicit text-only choices.
    legacy = (
        installed["family"] == "Muse-Glimmer-1.5-30B"
        and installed["target_format"] == "mlx-affine"
        and installed.get("vision_unavailable")
        == "its vision tower: this vision tower is read from its GGUF mmproj only"
    )
    return bool(
        family
        and family.vision
        and not selection.language_only
        and installed["vision_format"] == "none"
        and ("vision_unavailable" not in installed or legacy)
    )


def _install_commit(selection, target, installed):
    """Install a commit of the target this selection has not installed; a
    verified installation of another commit is kept if that fails."""
    if target.unreachable_reason:
        print(
            f"Could not reach the Hub ({target.unreachable_reason}); installing "
            f"{selection.repo_id}@{target.revision[:12]} from the Hub cache.",
            flush=True,
        )
    elif installed is not None:
        print(
            f"{selection.repo_id} moved from "
            f"{installed['sources']['target']['revision'][:12]} "
            f"to {target.revision[:12]}.",
            flush=True,
        )
    if installed is None:
        _install(selection, target, None)
    elif not _keeping_installation(
        selection,
        installed,
        f"install {selection.repo_id}@{target.revision}",
        lambda: _install(selection, target, installed),
    ):
        return KEPT
    return UPDATED if target.listed else UNREACHABLE


def _keeping_installation(selection, installed, attempt, install):
    """Run install(), and return what it returns; if it fails, start the
    verified installation instead, with a warning naming the attempt that
    failed, and return None."""
    try:
        return install()
    except (models.ModelError, OSError) as error:
        commit = installed["sources"]["target"]["revision"]
        models.warn(
            f"keeping the installed {selection.repo_id}@{commit[:12]}; "
            f"cannot {attempt}: {error}"
        )
        if _retain_installed(selection) is not None:
            raise
        return None


def _retain_installed(selection):
    """Verify the installation again under the installation lock, where a
    concurrent installation may have replaced it since it was read, and
    repair its pins. None when it verifies, else why it does not."""
    with models.installation_lock(selection.models_root):
        try:
            installed = assembly.verify(selection.link)
        except (models.ModelError, OSError) as error:
            return error
        hub.repair_pins(selection.link, assembly.pins(installed))
    return None


def _install(
    selection, repo, installed, draft=None, *, language_only=None, keep_tower=False
):
    """Assemble repo's target and its draft, publish the assembly at the
    selection link, and return the draft's repository it assembled: draft,
    or the installed one where draft cannot be fetched (_draft). draft is the
    draft's repository as this start resolved it, or None to resolve it
    here, asking the Hub only when it answered for repo. language_only, when
    given, takes the selection's place, and keep_tower publishes nothing
    over an assembly another start gave its tower since (_reassemble,
    publish)."""
    # One that no longer verifies keeps its table too: its record names it.
    repo = _keeping_table(repo, installed or assembly.recorded(selection.link))
    # Every Hub request (header reads, downloads) happens here.
    with (
        hub.as_model_errors(f"cannot install {selection.model}"),
        tempfile.TemporaryDirectory(prefix="splash-target-") as scratch,
    ):
        if language_only is None:
            language_only = selection.language_only
        target = inspect_target(repo, selection.variant, language_only, Path(scratch))
        refuse_context(target.family, selection.max_context)
        # A tokenizer its release serves is checked before the draft is.
        tokenizer, borrowed = None, {}
        if target.tokenizer is not None:
            tokenizer, borrowed = _tokenizer(
                target.tokenizer, repo, installed, selection
            )
        if draft is None:
            draft = _resolve_draft(target.family, selection, installed, repo)
        if uses_hy4_mtp(target.family, target.config, selection.draft_model):
            draft = HY4_MTP
        elif draft is HY4_MTP:
            draft = NO_DRAFT
        # Local files, refused before any download.
        mtp = mtp_files(target, selection.draft_model, Path(scratch))
        # The target's files download after the draft's, which makes room for
        # both first. A file the assembly links at two paths, such as a shard
        # holding the tower and text tensors, downloads once.
        names = set(target.files.values())
        following = sum(size for size, _ in repo.missing(names))
        draft, files = _draft(target, installed, draft, following)
        files |= mtp | borrowed
        vision = "disabled" if target.vision_format == "none" else "enabled"
        if target.vision_note:
            vision += f" ({target.vision_note})"
        print(
            f"Installing {selection.model} as {target.family.name} ({target.format}); "
            f"draft {draft.name}; vision {vision}.",
            flush=True,
        )
        if mtp:
            # Its first file, or a split's first part.
            print(f"Borrowing the MTP block of {min(mtp.values())}.", flush=True)
        downloaded = repo.download(names)
        try:
            checked = prepared_tower(
                target,
                downloaded,
                Path(scratch),
                lambda: inspect_target(repo, selection.variant, True, Path(scratch)),
            )
        except models.VisionError as error:
            raise models.VisionError(
                f"{error}; use --language-only to serve text only"
            ) from None
        if checked is not target:
            print(
                f"{selection.model} serves text only: {checked.vision_note}.",
                flush=True,
            )
            target = checked
    files |= {path: downloaded[name] for path, name in target.files.items()}
    publish(
        selection.models_root,
        selection.link,
        assembly_record(selection.model, target, repo, draft, installed, tokenizer),
        files,
        keep_tower=keep_tower,
    )
    return draft


def _tokenizer(release, repo, installed, selection):
    """(release's repository, its tokenizer files by assembly path) for the
    target in repo, which holds only release's tiktoken tokenizer
    (borrowed_tokenizer): those installed, the assembly of repo's commit,
    links, read from their snapshot without the Hub, as the commit was checked
    when installed; or else release's commit, resolved (one Hub request, or
    its cached snapshot where the Hub did not answer for repo), once repo's
    tokenizer is checked against it."""
    if (
        installed
        and installed["sources"].get("tokenizer") == release.identity()
        and installed["sources"]["target"] == repo.identity()
    ):
        source = assembly.source(installed, "tokenizer")
        return source, release_tokenizer(source)
    with hub.as_model_errors(f"cannot fetch {release.repo}'s tokenizer"):
        return borrowed_tokenizer(
            repo,
            release,
            lambda: hub.Repository.resolve(
                release.repo,
                release.revision,
                installation=selection.link,
                unreachable=repo.unreachable_reason,
                unreachable_kind=repo.unreachable_kind,
            ),
        )


def _keeping_table(repo, installed):
    """repo, but without its other shared tables where installed, the record
    of the assembly an installation replaces, verified or not, links one of
    them as its target's last part: a new commit or an assembly made again
    takes the table it has, whatever shared_table chooses now (1.7.8 chose
    Q8_0), and downloads no other."""
    for path, entry in (installed["files"] if installed else {}).items():
        snapshot = path.startswith("target/") and hub.snapshot_of(entry["path"])
        table = snapshot and Path(entry["path"]).relative_to(snapshot).as_posix()
        if table and table in shared_tables(repo.files):
            kept = copy.copy(repo)
            kept.files = with_table(repo.files, table)
            return kept
    return repo


def assembly_record(model, target, repo, draft, installed=None, tokenizer=None):
    """The record of model's assembly of target, inspected in repo, the
    draft repository draft and the repository tokenizer, which serves its
    tokenizer where repo holds only a tiktoken one (borrowed_tokenizer), but
    for the files it links (publish). A text
    target records why it serves no images where the Hub's listing of its
    commit said so: now (listed: not the Hub cache's), or as installed, the
    assembly of the same commit it replaces, records it."""
    record = {
        "version": 1,
        "model": model,
        "family": target.family.name,
        "target_format": target.format,
        "vision_format": target.vision_format,
        "sources": {"target": repo.identity(), "draft": draft.identity()},
    }
    if tokenizer is not None:
        record["sources"]["tokenizer"] = tokenizer.identity()
    if target.vision_note and repo.listed:
        record["vision_unavailable"] = target.vision_note
    elif (
        installed
        and "vision_unavailable" in installed
        and target.vision_format == "none"
        and installed["sources"]["target"] == record["sources"]["target"]
    ):
        record["vision_unavailable"] = installed["vision_unavailable"]
    return record


def _weights_auto_changes(target_format, files):
    """Whether --weights auto loads any weight of an assembly's target in
    another format than the default does, as the engine plans the target's
    files under each (its model check, given them): what the app offers the
    option by. files maps each assembly path to its file. None where the
    engine does not say, of a target it refuses when it loads it."""
    with tempfile.TemporaryDirectory(prefix="splash-weights-") as scratch:
        try:
            for name, path in files.items():
                if name.startswith("target/"):
                    link = Path(scratch) / name
                    link.parent.mkdir(parents=True, exist_ok=True)
                    link.symlink_to(Path(path).absolute())
            arguments = ["model-check", target_format, "none"]
            arguments += [str(Path(files["config.json"]).absolute())]
            arguments += [str(Path(scratch) / "target")]
            checked = json.loads(models.run_engine(arguments, "model check"))
        except (models.ModelError, OSError, KeyError):
            return None
    return checked.get("quantizable_weights")


def _reasoning(family, files):
    """What the model's own chat template makes of the reasoning efforts, as
    its server reports it at /v1/models before any option changes it
    (chat_templates.tokenizer_reasoning): whether it thinks unasked, the
    efforts it renders differently, and the one it renders unasked. The app
    offers Thinking's choices by it. files maps each assembly path to its
    file; family names the model's. None where its tokenizer does not load
    or its template does not render, which a start refuses."""
    # Imported here: it takes Jinja, and transformers once it is asked, whose
    # warnings a start silences too (launcher.py).
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    from server import chat_templates

    with tempfile.TemporaryDirectory(prefix="splash-tokenizer-") as scratch:
        try:
            for name, path in files.items():
                if name.startswith("tokenizer/"):
                    link = Path(scratch) / name
                    link.parent.mkdir(parents=True, exist_ok=True)
                    link.symlink_to(Path(path).absolute())
            return chat_templates.tokenizer_reasoning(
                Path(scratch) / "tokenizer", families.named(family).chat_format
            )
        except Exception:  # a tokenizer's parsers raise what they like
            return None


# What the app offers a model's options by, which publish records.
OPTION_KEYS = {"quantizable_weights", "reasoning"}


def bring_records_current(models_root, first=None):
    """Give each installation under models_root whose record lacks what the
    app offers its options by (OPTION_KEYS: one made before 1.7.4) that
    record, without the Hub or a start: its assembly published again as it
    is, its record saying besides what the engine and the tokenizer say
    (_weights_auto_changes, _reasoning). The installations of the model
    first, if any, come first; each answer is asked for outside the
    installation lock, and its record is written under it. One whose
    record has them, or whose files are gone or changed, is left as it is,
    and so is one another installation replaced meanwhile. The desktop app
    runs it as it launches (cached.py); a start does as much for the model
    it starts (_changes)."""
    models_root = Path(models_root).resolve()
    stale = []
    for link in models.selection_links(models_root):
        with suppress(models.ModelError, OSError):
            installed = assembly.verify(link)
            if not OPTION_KEYS <= installed.keys():
                stale.append((link, installed))
    stale.sort(key=lambda found: found[1]["model"] != first)

    def options(installed):
        files = {name: Path(e["path"]) for name, e in installed["files"].items()}
        return {
            "quantizable_weights": _weights_auto_changes(
                installed["target_format"], files
            ),
            "reasoning": _reasoning(installed["family"], files),
        }

    for link, installed in stale:
        with suppress(models.ModelError, OSError):
            said = options(installed)
            with models.installation_lock(models_root):
                # Read again under the lock: another installation may have
                # replaced it, and its files are checked as it is built.
                if assembly.verify(link) != installed:
                    continue
                files = {n: Path(e["path"]) for n, e in installed["files"].items()}
                published = assembly.build(models_root, installed | said, files)
                models.link_selection(link, published)
                assembly.collect_garbage(models_root)


def publish(
    models_root, link, record, files, *, keep_tower=False, base=None, handoff=None
):
    """Publish the assembly of record and files (assembly path -> source
    file) at link, a selection link under models_root, and return it, or
    with keep_tower the assembly link names where that has the commit's
    tower. A file the assembly it replaces records, unchanged since, is not
    read again for its digest (assembly.file_record); any other is read
    before the installation lock is taken, which other installations and
    starting servers wait for, and its record is taken again under the lock."""
    models_root.mkdir(parents=True, exist_ok=True)
    # One record per linked file, however many assembly paths link it.
    records = _file_records(assembly.recorded(link), set(files.values()))
    # Everything written under the models root is written under the lock.
    with models.installation_lock(models_root):
        # The record of the assembly the link names, which this one replaces.
        previous = assembly.recorded(link)
        # A text-only assembly of the commit another start gave its tower
        # since this one read it replaces nothing (keep_tower).
        if (
            keep_tower
            and previous
            and previous["vision_format"] != "none"
            and previous["sources"]["target"] == record["sources"]["target"]
        ):
            return link.resolve()
        # A file changed since its record was taken is read again.
        records = {
            path: assembly.file_record(path, entry) for path, entry in records.items()
        }
        if base is not None:
            source, resolved, checked = base
            if source.resolve() != resolved or any(
                records[files[name]] != entry for name, entry in checked.items()
            ):
                raise models.ModelError(
                    "the installed model changed during preparation; retry"
                )
        if record["target_format"] == "gguf":
            record["metadata"], derived = assembly.derived_metadata(
                models_root, files, records
            )
            files = files | derived
            records |= _file_records(previous, derived.values())
        record["quantizable_weights"] = _weights_auto_changes(
            record["target_format"], files
        )
        record["reasoning"] = _reasoning(record["family"], files)
        record["files"] = {name: records[path] for name, path in sorted(files.items())}
        # A new installation requires its pins before it is published; once
        # it is, whose they are is recorded (hub.record_owner), and its older
        # pins are retired, in the repositories the assembly it replaces
        # linked too. Until then the record is the link's as it stands: none
        # for a link not there yet, not one a link removed earlier left. A
        # server that holds the assembly replaced keeps it
        # (assembly.collect_garbage) and opens its files again to relaunch
        # its engine: its snapshots are pinned in its own name until it goes.
        snapshots = assembly.pins(record)
        if snapshots:
            hub.record_owner(link)
        pins = [hub.pin(snapshot, repo_id, link) for snapshot, repo_id in snapshots]
        replaced = assembly.pins(previous) if previous else []
        if replaced and assembly.is_held(link.resolve()):
            for snapshot, repo_id in replaced:
                hub.pin(snapshot, repo_id, link.resolve())
        published = assembly.build(models_root, record, files, current=link)
        if base is None and previous and link.resolve() != published:
            # An update must not leave a component selection pinning the old
            # weights forever. Running servers retain their own assemblies.
            component = component_link(models_root, link)
            if component.is_symlink():
                _unlink(component)
        models.link_selection(link, published)
        if pins:
            hub.record_owner(link)
        # Published: what follows only frees space; its failures are
        # warnings. The assembly replaced goes once no server holds it, with
        # the files of its snapshots the new one does not link, where nothing
        # says another tool shares them.
        hub.retire_other_pins(
            pins,
            [ref for snapshot, _ in replaced for ref in hub.pins_of(snapshot, link)],
        )
        assembly.collect_garbage(models_root)
        # The next start can replace this link as soon as we unlock. Pass
        # the launcher a hold on its own assembly before that can happen.
        if handoff is not None:
            with assembly.hold_locked(published) as held:
                handoff(held)
    return published


def _file_records(previous, paths):
    """The record of each of paths (assembly.file_record), keeping the
    digest previous, an assembly's record or None, holds of one unchanged
    since."""
    recorded = {}
    for entry in previous["files"].values() if previous else ():
        recorded[entry["path"]] = entry
    return {
        path: assembly.file_record(path, recorded.get(str(path.absolute())))
        for path in paths
    }


def _changes(installed, family, draft):
    """What a start changes in a verified assembly of the target's installed
    commit: the draft, when draft, as this start resolved it, is another
    repository or commit, or the GGUF metadata, when this release derives it
    otherwise, or what the app offers its options by (quantizable_weights,
    reasoning), when its record lacks either."""
    if family is None:
        return [f"no supported family is named {installed['family']}"]
    changes = []
    recorded = installed["sources"]["draft"]
    if draft.identity() != recorded:
        changes.append(
            f"{draft.name} moved from {recorded['revision'][:12]} to {draft.revision[:12]}"
            if draft.name == recorded["repo"]
            else f"its draft is now {_at(draft)}"
        )
    borrowed = installed["sources"].get("tokenizer")
    release = family.tokenizer_release
    if borrowed and release and borrowed != release.identity():
        changes.append(f"its tokenizer is now {release.repo}@{release.revision[:12]}'s")
    if installed["target_format"] == "gguf" and installed[
        "metadata"
    ] != assembly.metadata_key(installed["files"]):
        changes.append("the GGUF metadata adapter changed")
    if not OPTION_KEYS <= installed.keys():
        # An assembly made before 1.7.4: assembled again from its snapshots,
        # its record says what the app offers of --weights and of Thinking.
        changes.append("its record gains what the app offers its options by")
    return changes


class NoDraft:
    """The draft source of an installation that downloads no draft, recorded
    as the draft repository `name`: NO_DRAFT, without a draft (--draft-model
    none, or a family no draft is released for), whose cycles verify the
    host's chains alone; and HY4_MTP, the next-token prediction block a Hy4
    target drafts with alone, the one embedded in its file or another
    Hy4-flash GGUF's, whose files its assembly links in mtp/
    (hy4_mtp_files)."""

    revision = None
    unreachable_reason = None
    files = frozenset()

    def __init__(self, name):
        self.name = name

    def identity(self):
        return {"repo": self.name, "revision": None}


NO_DRAFT = NoDraft(models.NO_DRAFT)
HY4_MTP = NoDraft("hy4-mtp")
# Where an assembly links the files of the Hy4-flash GGUF its target borrows
# an MTP block from, which the engine finds by the record's paths there
# (runtime/model/Hy4.hpp Hy4MtpSource, ModelDescriptor.mm inspectModelRoot).
HY4_MTP_DIRECTORY = "mtp/"


def holds_hy4_mtp(config):
    """Whether the Hy4-flash target config describes holds one embedded MTP
    (nextn) block."""
    config = models.read_json(config)
    return config.get("text_config", config).get("nextn_predict_layers") == 1


def uses_hy4_mtp(family, config, requested_draft):
    """Whether a Hy4-flash model of these --draft-model values (a
    selection's, models.draft_selection) drafts with an MTP block alone,
    which its record names as its draft (HY4_MTP): without a draft of its
    own, the block its target holds (config), or the one it borrows from
    another GGUF."""
    if not family.gguf_drafts:
        return False
    draft, donor = split_draft_models(family, requested_draft)
    return draft is None and (donor is not None or holds_hy4_mtp(config))


def split_draft_models(family, requested):
    """A selection's --draft-model values (models.draft_selection) for a
    model of family: the draft named, a repository, a local path or
    models.NO_DRAFT, as given, or None; and the Hy4-flash GGUF whose MTP
    block the model borrows, a path, or None. A value is the block's when
    family is Hy4-flash and it names a GGUF target's file (is_gguf_target),
    which hy4_mtp_files holds to the target; any other is the draft, which
    the draft's rules take (draft_files). A ModelError refuses two values
    that are not one of each, and models.NO_DRAFT or a GGUF file for a family
    that cannot use one (refuse_draft_selection)."""
    values = models.draft_models(requested)
    refuse_draft_selection(family, values)
    blocks = [v for v in values if family.gguf_drafts and is_gguf_target(v)]
    drafts = [v for v in values if v not in blocks]
    if len(blocks) > 1:
        raise models.ModelError(
            f"{blocks[0]} and {blocks[1]} are both Hy4-flash GGUFs to borrow an "
            "MTP block from: a model borrows one, beside its DFly2 draft"
        )
    if len(drafts) > 1:
        raise models.ModelError(
            f"neither {drafts[0]} nor {drafts[1]} is a Hy4-flash GGUF to borrow "
            "an MTP block from: a model takes one DFly2 draft, and a second "
            "file only for that block"
        )
    return (drafts[0] if drafts else None), (Path(blocks[0]) if blocks else None)


@functools.cache
def _family_facts():
    """Each family's facts, by name, as the engine's families command gives
    them, asked once a process."""
    return json.loads(models.run_engine(["families"], "family report"))


def refuse_context(family, max_context):
    """A ModelError, raised before any download, for a --max-context
    (max_context, None for auto) past the most a model of family serves (its
    max_context_tokens): --max-context takes the most of any family's
    (serve_options.MAX_CONTEXT_TOKENS), and the engine refuses more than its
    model's own only once it is installed. An engine whose report lacks the
    family or its most refuses every --max-context of it."""
    if max_context is None:
        return
    most = _family_facts().get(family.name, {}).get("max_context_tokens")
    if most is None:
        raise models.ModelError(
            f"--max-context {max_context}: the engine reports no most context "
            f"for {family.name}"
        )
    if max_context > most:
        raise models.ModelError(
            f"--max-context {max_context}: a {family.name} model serves at most "
            f"{most} tokens"
        )


def refuse_draft_selection(family, values):
    """A ModelError, raised before any download, for --draft-model values
    (models.draft_models) that a model of family cannot start with:
    models.NO_DRAFT, and a family no draft is released for without a draft
    named; a second value or a GGUF file. A family that drafts from GGUFs
    (gguf_drafts, Hy4-flash) is refused none of them."""
    if family.gguf_drafts:
        return
    if len(values) > 1:
        raise models.ModelError(
            f"a {family.name} model takes one draft: --draft-model is repeatable "
            "for Hy4-flash alone"
        )
    if models.NO_DRAFT in values or (not values and family.draft_repo is None):
        raise models.ModelError(
            f"a {family.name} model starts only with a DFlash2 draft: --draft-model "
            f"{models.NO_DRAFT} is for Hy4-flash, which drafts with its own MTP block"
        )
    for value in values:
        if value != models.NO_DRAFT and models.is_gguf_file(value):
            raise models.ModelError(
                f"draft {value} is not a directory: a {family.name} model's "
                "DFlash2 draft is the directory of its config.json and "
                "safetensors weights (a GGUF draft is Hy4-flash's DFly2)"
            )


def is_gguf_target(value):
    """Whether a --draft-model value names a local GGUF target's file: one
    whose header, or as a split GGUF's part its first part's (split_parts),
    which describes the model, names a text architecture Splash serves
    (gguf.ARCHITECTURES). A DFly2 draft's GGUF names its own (hy4-dfly), and
    a file that is no GGUF none."""
    path = Path(value)
    if value == models.NO_DRAFT or not models.is_gguf_file(path):
        return False
    try:
        first = path.with_name(split_parts(path)[0])
    except models.ModelError:
        # A part of an incomplete split GGUF, which hy4_mtp_files refuses.
        first = path
    try:
        architecture = gguf.Metadata(str(first)).values.get("general.architecture")
    except (models.ModelError, OSError):
        return False
    return architecture in gguf.ARCHITECTURES


def mtp_files(target, requested, scratch):
    """The files of the MTP block that a selection's --draft-model values
    borrow for target, by assembly path (hy4_mtp_files); none where they
    name no GGUF to borrow one from (split_draft_models)."""
    _, donor = split_draft_models(target.family, requested)
    return hy4_mtp_files(donor, target, scratch) if donor else {}


def hy4_mtp_files(donor, target, scratch):
    """The files of the local Hy4-flash GGUF donor, by assembly path in mtp/,
    whose MTP block target, a Hy4-flash GGUF without one, drafts with: its
    one file, or every part of the split GGUF it is one part of, which lie
    beside it (split_parts), named as they are, as the engine finds a split
    GGUF's parts (findTargetGgufs). The engine reads the block's tensors
    alone, in donor's quantization (runtime/model/Hy4.hpp Hy4MtpSource), and
    checks them against the target when the model loads
    (runtime/model/GgufImage.cpp planHy4MtpImages). The block is a layer of
    the trunk, so donor is held here to the rules of a target of the family,
    which fix the trunk's sizes (gguf_target, its headers written into
    scratch's mtp/), and to holding the block. A ModelError refuses a target
    that holds a block of its own, which it drafts with."""
    if holds_hy4_mtp(target.config):
        raise models.ModelError(
            f"the target holds an MTP block of its own, which it drafts with: "
            f"{donor} lends its block only to a Hy4-flash GGUF without one"
        )
    try:
        names = split_parts(donor)
        repo = hub.Repository.local_files(
            str(donor), {name: donor.parent / name for name in names}
        )
        scratch = scratch / HY4_MTP_DIRECTORY
        scratch.mkdir()
        held = gguf_target(repo, names, scratch)
    except models.ModelError as error:
        raise models.ModelError(
            f"cannot borrow an MTP block from {donor}: {error}"
        ) from None
    if held.family is not target.family:
        raise models.ModelError(
            f"{donor} is a {held.family.name} model: a {target.family.name} "
            "target borrows the MTP block of another GGUF of its own model"
        )
    if not holds_hy4_mtp(held.config):
        raise models.ModelError(
            f"{donor} holds no MTP block (nextn) to borrow: name a Hy4-flash "
            "GGUF that holds one"
        )
    return {HY4_MTP_DIRECTORY + name: repo.paths[name] for name in names}


def _resolve_draft(family, selection, installed, target):
    """The draft's repository, --draft-model (but a value naming the GGUF a
    Hy4-flash target borrows its MTP block from, split_draft_models) or else
    the family's DFlash2 release, at the commit of --draft-revision or else
    of its default branch: one Hub request, made only when the Hub answered
    for the target, and none for a commit an installation of it records
    (Repository.resolve). Otherwise, or when it cannot be resolved, the
    installed draft stands in; without one, a commit the Hub cache holds,
    else it fails with the target's reason and class. A new installation of
    the family's own takes a draft the family named before where the cache
    lacks its own (family_draft), and a --draft-revision commit may be one
    of such a draft's (_draft_names). --draft-model none, and a family no
    draft is released for without --draft-model, install none (NO_DRAFT),
    for a family that starts without one; any other refuses them
    (refuse_draft_selection)."""
    draft_model, _ = split_draft_models(family, selection.draft_model)
    if draft_model == models.NO_DRAFT or (
        draft_model is None and family.draft_repo is None
    ):
        return NO_DRAFT
    recorded = installed and installed["sources"]["draft"]
    asked = target.listed
    if recorded and not asked:
        return hub.Repository(recorded["repo"], recorded["revision"], frozenset())

    def resolve(name):
        return hub.Repository.resolve(
            name,
            selection.draft_revision,
            installation=selection.link,
            installed=recorded["revision"]
            if recorded and recorded["repo"] == name
            else None,
            unreachable=None
            if asked
            else target.unreachable_reason or "the Hub did not list the target",
            unreachable_kind=target.unreachable_kind,
        )

    if not (recorded or draft_model or selection.draft_revision):
        # A start at a target commit (--revision) never asks for its draft
        # again, so no later start installs the family's own.
        pinned = models.is_hex_digest(selection.revision, 40)
        return family_draft(
            family,
            resolve,
            None if pinned else "a later start that reaches the Hub installs it",
            selection.link,
        )
    names = (
        [draft_model]
        if draft_model
        else _draft_names(family, selection.draft_revision, recorded)
    )
    refusal = None
    for name in names:
        try:
            return resolve(name)
        except models.ModelError as error:
            refusal = refusal or error
    if not recorded:
        raise refusal
    return hub.Repository(
        recorded["repo"],
        recorded["revision"],
        frozenset(),
        unreachable_reason=str(refusal),
    )


def _draft_names(family, revision, recorded):
    """The repositories the family's draft at revision is looked for in, in
    turn: its own, and at a commit (40 hex digits) the drafts it named
    before, whose commits 1.7.8's --draft-revision of Qwen4-35B-A3B named
    (RadixArk's); the one an installation records first, for its commit
    needs no request."""
    if not models.is_hex_digest(revision, 40):
        return [family.draft_repo]
    return sorted(
        [family.draft_repo, *family.former_drafts],
        key=lambda name: not (recorded and recorded["repo"] == name),
    )


def family_draft(family, resolve, remedy=None, installation=None):
    """family's own draft, resolve(family.draft_repo), or in its place, where
    it comes from the Hub cache alone and the cache lacks it or holds it in
    part (_whole: a download stopped before its weights), the first of the
    drafts the family named before it (ModelFamily.former_drafts) that the
    cache holds whole: at the commit installation recorded or pinned, or
    else at the one the cache records for its default branch
    (hub.Repository.resolve), read without the Hub. A printed line names it
    and remedy, how the family's own is had, where one is. Where the cache
    holds none, resolve's refusal, or the part of the family's own, which
    draft_files refuses."""
    try:
        own = resolve(family.draft_repo)
    except models.ModelError:
        if former := _former_draft(family, remedy, installation):
            return former
        raise
    if own.paths is None or _whole(own):
        return own
    return _former_draft(family, remedy, installation) or own


def _former_draft(family, remedy, installation):
    """family_draft's stand-in: the first former draft the Hub cache holds
    whole, with its line; None where it holds none."""
    for name in family.former_drafts:
        try:
            draft = hub.Repository.resolve(
                name,
                installation=installation,
                unreachable="a former draft is read from the Hub cache alone",
            )
        except models.ModelError:
            continue
        if not _whole(draft):
            continue
        print(
            f"Drafting with {_at(draft)}, {family.name}'s former draft: the Hub "
            f"cache lacks its draft, {family.draft_repo}"
            + (f"; {remedy}." if remedy else "."),
            flush=True,
        )
        return draft
    return None


def _whole(draft):
    """Whether draft, read from the Hub cache, holds its checkpoint: its
    config.json and every weight file, which a download stopped part way
    lacks (snapshot_download names the commit first, then links each file
    as it ends)."""
    try:
        return "config.json" in draft.files and bool(_weight_files(draft))
    except models.ModelError:
        return False


def _draft(target, installed, draft, following=0):
    """The draft repository and its downloaded files, by assembly path: draft,
    as this start resolved it, when it is not the installed draft, or else
    the installed one, which is kept too when draft cannot be fetched
    (downloaded and checked for the target). following is the bytes of the
    downloads after it (Repository.download's reserve). An installation
    without a draft, or whose draft is the target's own MTP block, has no
    files of one."""
    if isinstance(draft, NoDraft):
        return draft, {}
    family = target.family
    recorded = installed and installed["sources"]["draft"]
    if draft.identity() != recorded:
        try:
            with hub.as_model_errors(f"cannot fetch the {family.name} draft"):
                return draft, draft_files(draft, target, following)
        except models.ModelError as error:
            if not recorded:
                raise
            models.warn(
                f"cannot use the {family.name} draft {_at(draft)}; "
                f"keeping the installed one: {error}"
            )
    repo = assembly.source(installed, "draft")
    return repo, draft_files(repo, target, following)


def _at(repo):
    """repo@commit, or a local directory's path."""
    return f"{repo.name}@{repo.revision[:12]}" if repo.revision else repo.name


# The general.architecture of a DFly2 draft's GGUF (dev/tools/hy4_dfly_gguf.py,
# runtime/model/Hy4.hpp Hy4DflyLayout::ggufArchitecture).
HY4_DFLY_ARCHITECTURE = "hy4-dfly"


def hy4_dfly_files(repo, target, following=0):
    """Hy4-flash's DFly2 draft in repo, downloaded, by assembly path: the one
    GGUF at the root of the repository, or the --draft-model GGUF itself,
    whose header names the DFly2 architecture (HY4_DFLY_ARCHITECTURE),
    whatever the file is called, as select_vision chooses a projector; each
    header costs a few range requests. dev/tools/hy4_dfly_gguf.py writes one
    from the last shard of tencent/Hy4-flash. It drafts beside the target's
    embedded MTP block, or alone on a GGUF without one. The engine checks it
    against the target when the model loads (runtime/model/GgufImage.cpp
    planHy4DflyImages). following is the bytes of the downloads after it
    (Repository.download's reserve)."""
    held = {name: _header_architecture(repo, name) for name in root_ggufs(repo.files)}
    found = [name for name, kind in held.items() if kind == HY4_DFLY_ARCHITECTURE]
    if len(found) != 1:
        listed = ", ".join(
            f"{name} ({kind or 'no GGUF header'})" for name, kind in held.items()
        )
        raise models.ModelError(
            f"{repo.name} does not hold one DFly2 GGUF for {target.family.name}"
            f" (general.architecture {HY4_DFLY_ARCHITECTURE} at its root"
            f"{': ' + listed if listed else ''}); a Hy4-flash GGUF to borrow an "
            "MTP block from is named by its file on this Mac"
        )
    downloaded = repo.download(set(found), reserve=following)
    return {"draft/hy4-dfly.gguf": downloaded[found[0]]}


def _header_architecture(repo, name):
    """The general.architecture the header of the GGUF name in repo names,
    or None for a file whose header cannot be read or names none."""
    try:
        with repo.open(name) as stream:
            return gguf.Metadata(stream).values.get("general.architecture")
    except (models.ModelError, OSError):
        return None


def draft_files(repo, target, following=0):
    """The DFlash2 draft in repo for target's family, downloaded, by assembly
    path: config.json, the safetensors weights and the mask embedding when
    shipped (DRAFT_MASK_EMBEDDING), at the repository's root. The weights
    download only once the engine accepts its configuration with the
    target's (check_model); following is the bytes of the downloads after
    them (Repository.download's reserve). A family whose drafts are DFly2
    GGUFs takes its one GGUF (hy4_dfly_files)."""
    family = target.family
    if family.gguf_drafts:
        return hy4_dfly_files(repo, target, following)
    try:
        if "config.json" not in repo.files:
            raise models.ModelError("no config.json")
        weights = _weight_files(repo)
    except models.ModelError as error:
        raise models.ModelError(
            f"{repo.name} does not contain a DFlash2 checkpoint for {family.name}"
            f" ({error})"
        ) from error
    config = repo.file("config.json")
    try:
        check_model(
            target.format,
            target.vision_format,
            target.config,
            headers=target.headers,
            draft=config,
        )
    except models.ModelError as error:
        raise models.ModelError(
            f"{repo.name}'s draft configuration is incompatible with {family.name}: "
            f"{error}"
        ) from error
    mask = {DRAFT_MASK_EMBEDDING} & set(repo.files)
    downloaded = repo.download({"config.json", *weights, *mask}, reserve=following)
    return {"draft/" + name: path for name, path in downloaded.items()}
