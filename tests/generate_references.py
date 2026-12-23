#!/usr/bin/env python
"""
Generate the golden images of the glimpse/soar renderer, its eight frozen
judge views (tests/reference_images/soar_witness/). They need a real GPU and
are baked on one: a software rasterizer is refused rather than silently used.

behold has none. It is held to exact solutions instead
(tests/renderer/test_slab.py and the tests beside it).

Usage:
    python tests/generate_references.py                     # What is missing
    python tests/generate_references.py --view v7_low_sun   # Single view
    python tests/generate_references.py --overwrite         # Overwrite existing
"""

import argparse
import sys
from pathlib import Path

# Add parent directory to path for cloudyview imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from conftest import (
    SOAR_DATA_FILE,
    SOAR_REFERENCE_DIR,
    SOAR_RENDER_SETTINGS,
    SOAR_VIEWS,
    render_soar_view,
    soar_gpu_adapter,
)


def generate_soar_references(only_view: str = None, overwrite: bool = False):
    """Bake the glimpse/soar golden images.

    Refuses to run without real GPU hardware rather than falling back to a
    software rasterizer: a reference baked on llvmpipe would be a different
    image, and every later run would be measured against it.

    Returns
    -------
    tuple[int, int]
        (generated, skipped)
    """
    import cloudyview as cv

    adapter = soar_gpu_adapter()
    if adapter is None:
        raise RuntimeError(
            "No GPU adapter available. The glimpse/soar references must be "
            "baked on real hardware -- a software rasterizer (llvmpipe, "
            "SwiftShader) is refused, not used as a fallback."
        )
    info = adapter.info
    print(f"\nAdapter: {info.get('device')} "
          f"({info.get('adapter_type')}, {info.get('backend_type')}, "
          f"driver {info.get('description')})")
    print(f"Render settings: {SOAR_RENDER_SETTINGS['size'][0]}x"
          f"{SOAR_RENDER_SETTINGS['size'][1]}, "
          f"{SOAR_RENDER_SETTINGS['accumulate']} accumulated passes, "
          f"periodic={SOAR_RENDER_SETTINGS['periodic']}")

    names = [only_view] if only_view else list(SOAR_VIEWS)
    pending = [
        n for n in names
        if overwrite or not (SOAR_REFERENCE_DIR / f"{n}.png").exists()
    ]
    generated = 0
    skipped = len(names) - len(pending)
    for name in names:
        if name not in pending:
            print(f"  SKIP: {name} already exists (use --overwrite to replace)")

    if pending:
        SOAR_REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
        field = cv.load(str(SOAR_DATA_FILE))
        for name in pending:
            print(f"  Rendering soar/{name}...")
            image = render_soar_view(field, SOAR_VIEWS[name])
            output_path = SOAR_REFERENCE_DIR / f"{name}.png"
            cv.save_image(image, str(output_path))
            print(f"  SAVED: {output_path}")
            generated += 1

    return generated, skipped


def main():
    """Generate reference images."""
    parser = argparse.ArgumentParser(
        description="Generate reference images for the render regression tests"
    )
    parser.add_argument(
        "--view",
        choices=list(SOAR_VIEWS),
        help="Generate only for this view",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing reference images",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("CloudyView Reference Image Generator")
    print("=" * 60)

    generated, skipped = generate_soar_references(args.view, args.overwrite)

    print("\n" + "=" * 60)
    print(f"Complete: {generated} generated, {skipped} skipped")
    print("=" * 60)


if __name__ == "__main__":
    main()
