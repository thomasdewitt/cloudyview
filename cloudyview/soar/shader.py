"""The shader's source: WGSL files under shader/, joined per program.

manifest.json lists the files every module shares (`core`) and, for each
program (the march, the lights it reads, the path tracer, the city), the files
of its own that follow them. web/soar/shader.js is the browser's twin, and tests
pin the two to the same text.
"""

import json
from functools import lru_cache
from pathlib import Path

from .structs import Layout, struct_layout

SHADER_DIR = Path(__file__).resolve().parent / "shader"


@lru_cache(maxsize=None)
def manifest() -> dict:
    return json.loads((SHADER_DIR / "manifest.json").read_text())


def program_files(program: str) -> list:
    """The files of a program's module, in the order they are joined."""
    m = manifest()
    if program not in m["programs"]:
        raise ValueError(f"unknown program {program!r}; the shader has "
                         f"{sorted(m['programs'])}.")
    return list(m["core"]) + list(m["programs"][program])


@lru_cache(maxsize=None)
def assemble(program: str) -> str:
    """A program's module, without the switch header (see specialize)."""
    return "\n".join((SHADER_DIR / f).read_text()
                     for f in program_files(program))


@lru_cache(maxsize=None)
def lens_source() -> str:
    """The module of the water on the lens, which shares no file with the
    programs and takes no switches."""
    return "\n".join((SHADER_DIR / f).read_text() for f in manifest()["lens"])


@lru_cache(maxsize=None)
def program_struct(program: str, name: str) -> Layout:
    """The layout of struct `name` as `program` declares it: what a host
    packs its parameters with (structs.py)."""
    return struct_layout(assemble(program), name)


def switches(*, periodic: bool, field_bricks: bool, nested: bool = False,
             city: bool = False, tone_map: bool = True,
             motion_guide: bool = False, uneven_levels: bool = False,
             direct_tau: bool = False) -> str:
    """The compile-time switch header uniforms.wgsl describes.

    `field_bricks` has no default: it says what binding 1 holds, so it comes
    from the field's store (fieldbricks.FieldStore.bricks)."""
    values = {"PERIODIC_DOMAIN": periodic, "NESTED": nested, "CITY": city,
              "TONE_MAP": tone_map, "MOTION_GUIDE": motion_guide,
              "UNEVEN_LEVELS": uneven_levels,
              "FIELD_BRICKS": field_bricks, "DIRECT_TAU": direct_tau}
    return "".join(f"const {name}: bool = {'true' if on else 'false'};\n"
                   for name, on in values.items())


def specialize(source: str, **switch_values) -> str:
    """A compilable module: the switch header, then `source`."""
    return switches(**switch_values) + source
