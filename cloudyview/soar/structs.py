"""The layout of a uniform struct, read from the shader that declares it.

    LM = struct_layout(source, "LmParams")
    block = LM.pack(seed=7, step=12.5, cell_dims=(160, 160, 35))

A parameter is then named once, in the WGSL, and a host gives it a value by
that name: nothing counts words by hand. web/soar/structs.js is the twin,
and tests/app/test_structs.py holds the two to each other over every struct
the hosts fill.

What it reads is what the parameter blocks use: members that are f32, u32,
i32, or a vec2, vec3 or vec4 of one of them, placed by WGSL's rules for a
struct (a vec3 or vec4 begins on 16 bytes, a vec2 on 8, a scalar on 4, and
the struct's size is a multiple of 16, a uniform buffer's need). Anything
else in a struct stops it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType

import numpy as np

_SCALARS = {"f32": np.float32, "u32": np.uint32, "i32": np.int32}
_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
_MEMBER = re.compile(r"(\w+)\s*:\s*(\w+)\s*(?:<\s*(\w+)\s*>)?")


@dataclass(frozen=True)
class Member:
    """Where a member sits: its first word, how many it has, and their kind
    ("f32", "u32" or "i32")."""
    word: int
    count: int
    kind: str


@dataclass(frozen=True)
class Layout:
    """A struct's members by name, and its size in bytes."""
    name: str
    members: MappingProxyType
    nbytes: int

    def pack(self, **values) -> np.ndarray:
        """The block, a float32 array, with `values` in their members and
        zero in the rest. An unknown name, a wrong number of values, or a
        value its member cannot hold stops it."""
        block = np.zeros(self.nbytes // 4, np.float32)
        self.write(block, **values)
        return block

    def write(self, block: np.ndarray, **values) -> None:
        """Write `values` into the members of a block already packed."""
        for name, value in values.items():
            m = self.members.get(name)
            if m is None:
                raise KeyError(f"{self.name} has no member {name!r}; it has "
                               f"{', '.join(self.members)}")
            given = np.atleast_1d(np.asarray(value))
            if given.shape != (m.count,):
                raise ValueError(f"{self.name}.{name} holds {m.count} "
                                 f"value(s); got {value!r}")
            if m.kind != "f32":
                whole = given.astype(np.int64)
                info = np.iinfo(_SCALARS[m.kind])
                if np.any(whole != given) or np.any(whole < info.min) \
                        or np.any(whole > info.max):
                    raise ValueError(f"{self.name}.{name} is {m.kind}; "
                                     f"got {value!r}")
                given = whole
            block.view(_SCALARS[m.kind])[m.word:m.word + m.count] = given

    def read(self, block: np.ndarray, name: str):
        """A member of a packed block: a number, or an array of them."""
        m = self.members[name]
        at = block.view(_SCALARS[m.kind])[m.word:m.word + m.count]
        return at[0].item() if m.count == 1 else at.copy()


@lru_cache(maxsize=None)
def struct_layout(source: str, name: str) -> Layout:
    """The layout of struct `name` as `source` declares it."""
    text = _COMMENT.sub(" ", source)
    found = re.findall(r"\bstruct\s+%s\s*\{([^}]*)\}" % re.escape(name), text)
    if len(found) != 1:
        raise ValueError(f"struct {name} is declared {len(found)} times")
    members, at = {}, 0
    for piece in filter(None, (p.strip() for p in found[0].split(","))):
        m = _MEMBER.fullmatch(piece)
        kind, inner = (m.group(2), m.group(3)) if m else (None, None)
        if kind in _SCALARS and inner is None:
            count, kind = 1, kind
        elif kind in ("vec2", "vec3", "vec4") and inner in _SCALARS:
            count, kind = int(kind[3]), inner
        else:
            raise ValueError(f"struct {name}: cannot place {piece!r}")
        align = {1: 1, 2: 2, 3: 4, 4: 4}[count]
        at = -(-at // align) * align
        members[m.group(1)] = Member(at, count, kind)
        at += count
    return Layout(name, MappingProxyType(members), -(-at // 4) * 16)
