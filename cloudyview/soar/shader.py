"""The soar shader's source: WGSL files under shader/, joined per surface.

manifest.json lists the files every module shares and, for each surface the
world can stand on, the files that draw it and the `absent` stand-ins that
take their place in a module compiled for another surface. A module therefore
holds the code of exactly one surface. It lists too the files of each Monte
Carlo program (the light bake, witness's march, the path tracer, the
majorant grid), which follow the ocean's module. web/soar/shader.js is the
browser's twin, and tests pin the two to the same text.
"""

import json
from functools import lru_cache
from pathlib import Path

from .structs import Layout, struct_layout

SHADER_DIR = Path(__file__).resolve().parent / "shader"


@lru_cache(maxsize=None)
def manifest() -> dict:
    return json.loads((SHADER_DIR / "manifest.json").read_text())


def surfaces() -> tuple:
    """The surfaces a module can be compiled for, in manifest order."""
    return tuple(manifest()["surfaces"])


def shader_files(surface: str) -> list:
    """The files of `surface`'s module, in the order they are joined."""
    m = manifest()
    if surface not in m["surfaces"]:
        raise ValueError(f"unknown surface {surface!r}; the shader has "
                         f"{sorted(m['surfaces'])}.")
    files = list(m["core"]) + list(m["surfaces"][surface]["files"])
    for other, entry in m["surfaces"].items():
        if other != surface:
            files += entry["absent"]
    return files


@lru_cache(maxsize=None)
def assemble(surface: str) -> str:
    """`surface`'s module, without the switch header (see specialize)."""
    return "\n".join((SHADER_DIR / f).read_text()
                     for f in shader_files(surface))


def program_files(program: str) -> list:
    """The files of a Monte Carlo program (manifest.json's `programs`), in the
    order they are joined, after the ocean's module."""
    programs = manifest()["programs"]
    if program not in programs:
        raise ValueError(f"unknown program {program!r}; the shader has "
                         f"{sorted(programs)}.")
    return list(programs[program])


@lru_cache(maxsize=None)
def assemble_program(program: str) -> str:
    """A Monte Carlo program's module, without the switch header: the
    ocean's module (whose uniform block, field reads and box test it uses),
    then the program's own files."""
    return "\n".join([assemble("ocean")]
                     + [(SHADER_DIR / f).read_text()
                        for f in program_files(program)])


@lru_cache(maxsize=None)
def program_struct(program: str, name: str) -> Layout:
    """The layout of struct `name` as `program` declares it: what a host
    packs its parameters with (structs.py)."""
    return struct_layout(assemble_program(program), name)


def switches(*, periodic: bool, nested: bool, field_bricks: bool,
             tone_map: bool = True,
             light_cache: bool = False, motion_guide: bool = False,
             ahead_march: bool = True, fine_gradient: bool = True,
             uneven_levels: bool = False, direct_tau: bool = False) -> str:
    """The compile-time switch header uniforms.wgsl describes.

    `field_bricks` has no default: it says what binding 1 holds, so it comes
    from the field's store (fieldbricks.FieldStore.bricks)."""
    values = {"PERIODIC_DOMAIN": periodic, "NESTED": nested,
              "TONE_MAP": tone_map, "LIGHT_CACHE": light_cache,
              "MOTION_GUIDE": motion_guide, "AHEAD_MARCH": ahead_march,
              "FINE_GRADIENT": fine_gradient,
              "UNEVEN_LEVELS": uneven_levels,
              "FIELD_BRICKS": field_bricks,
              "DIRECT_TAU": direct_tau}
    return "".join(f"const {name}: bool = {'true' if on else 'false'};\n"
                   for name, on in values.items())


def specialize(source: str, **switch_values) -> str:
    """A compilable module: the switch header, then `source`."""
    return switches(**switch_values) + source
