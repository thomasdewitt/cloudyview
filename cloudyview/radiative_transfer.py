"""3D Radiative transfer using Mitsuba 3 for CloudyView.

Professional Monte Carlo path tracing for realistic cloud visualization.
Features:
- Physically-based sky models (Preetham sunsky)
- Optional ocean surface with waves
- Proper atmospheric perspective
- Tabulated phase functions for liquid and ice (cloudyview.phase)
"""

import os

import numpy as np
import matplotlib
# Every figure here goes straight to a file — nothing in this module ever
# wants a window. A GUI backend is not merely unused: the checkpoint writer
# builds its figure from the render's progress thread, and Qt answers that
# with "QSocketNotifier: Can only be used with threads started with QThread"
# on every run of behold. Set before pyplot is imported, which is when the
# backend is resolved, and skipped when MPLBACKEND names a choice of yours.
if not os.environ.get("MPLBACKEND"):
    matplotlib.use("Agg", force=False)
import matplotlib.pyplot as plt
from pathlib import Path
import time
from typing import Any, Callable, Dict, Optional, Literal
from .camera import direction_from_azimuth_elevation

try:
    import mitsuba as mi
    import drjit as dr
    MITSUBA_AVAILABLE = True
except ImportError:
    MITSUBA_AVAILABLE = False
    raise RuntimeError("Mitsuba 3 is required for radiative transfer rendering but was not found")


def phase_values(kind: Literal['liquid', 'ice'],
                 channel: Literal['R', 'G', 'B', 'gray'] = 'gray') -> str:
    """A cloud phase function as Mitsuba's `tabphase` takes it: values
    evenly spaced in the scattering cosine, backward first, comma-separated.

    The functions are cloudyview.phase's, which are tabulated by angle (the
    liquid one at 0.1 degree steps, the ice one at its database's uneven
    498, both forward first); phase.cosine_table puts one on tabphase's
    grid. Handing tabphase the angle tables as they are stored is what
    behold did until 2026-11-28: it widened the liquid forward peak
    (a true 1 degree was rendered at 8.5) and turned the ice function back
    to front.
    """
    from . import phase
    tables = {'liquid': phase.liquid_phase, 'ice': phase.ice_phase}
    if kind not in tables:
        raise ValueError(f"kind must be 'liquid' or 'ice'; got {kind!r}")
    angles, values = tables[kind](channel)
    return ','.join(repr(float(v)) for v in phase.cosine_table(angles, values))


def look_at_world_up(origin, target, fallback_up=(0, 1, 0), world_up=(0, 0, 1)):
    """Return a Mitsuba look_at transform that keeps image-up aligned with world-up."""

    origin = np.array(origin, dtype=float)
    target = np.array(target, dtype=float)
    forward = target - origin
    forward_norm = np.linalg.norm(forward)
    if forward_norm == 0:
        raise ValueError("look_at_world_up requires origin != target")
    forward /= forward_norm

    world_up_vec = np.array(world_up, dtype=float)
    world_up_vec /= np.linalg.norm(world_up_vec)

    # If forward is almost parallel to world-up (e.g., top-down view), fall back
    if abs(np.dot(forward, world_up_vec)) > 0.999:
        up = np.array(fallback_up, dtype=float)
    else:
        up = world_up_vec

    return mi.ScalarTransform4f.look_at(
        origin=origin.tolist(),
        target=target.tolist(),
        up=up.tolist()
    )


def _fmt_eta(seconds):
    """Format seconds to HH:MM:SS string."""
    if not seconds or seconds != seconds or seconds == float("inf"):
        return "--:--"
    seconds = int(max(0, round(seconds)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def render_with_progress(scene, spp_total, step_spp=8, seed=0, checkpoint_config=None,
                         verbose=True,
                         progress_callback: Optional[
                             Callable[[Dict[str, Any]], None]
                         ] = None):
    """
    Minimal progressive render with single-line print and ETA.
    Prints 0% first, then updates AFTER each chunk finishes.

    Parameters
    ----------
    scene : mi.Scene
        Mitsuba scene to render
    spp_total : int
        Total samples per pixel
    step_spp : int
        Samples per rendering step (also controls progress print frequency)
    seed : int
        Random seed
    checkpoint_config : dict, optional
        Configuration for saving checkpoint images:
        - 'checkpoints': list of SPP values at which to save images
        - 'output_pattern': str with {spp} placeholder for filename
        - 'tone_map_func': function to apply tone mapping
        - 'save_func': function to save image (receives img_np, filepath)
    verbose : bool
        Print the progress/ETA line (default True; the library render
        functions pass False).
    progress_callback : callable, optional
        Called at 0% and after each completed chunk with a dict containing
        ``taken_spp``, ``spp_total``, ``percent``, ``elapsed``, and ``eta``.
    """
    acc = None
    taken = 0
    start = time.perf_counter()
    warmup_time = None

    def notify(elapsed: float, eta: Optional[float]) -> None:
        if progress_callback is None:
            return
        progress_callback({
            "taken_spp": taken,
            "spp_total": spp_total,
            "step_spp": step_spp,
            "percent": 100.0 * taken / spp_total if spp_total else 100.0,
            "elapsed": elapsed,
            "eta": eta,
        })

    # Track which checkpoints we've already saved
    checkpoints = []
    if checkpoint_config is not None:
        checkpoints = sorted(checkpoint_config.get('checkpoints', []))
        checkpoints_saved = set()
    else:
        checkpoints_saved = set()

    # initial line (0%)
    if verbose:
        print(f"  0% | 0/{spp_total} spp | Elapsed: --:-- | ETA: --:--", end="", flush=True)
    notify(0.0, None)

    # iterate in chunks without off-by-one
    for k, _ in enumerate(range(0, spp_total, step_spp)):
        spp_k = min(step_spp, spp_total - taken)

        chunk_start = time.perf_counter()
        # do one chunk
        img_k = mi.render(scene, spp=spp_k, seed=seed + k)

        # ensure the chunk actually finished before we report progress
        dr.eval(img_k)

        # accumulate (weighted by spp)
        acc = img_k * spp_k if acc is None else acc + img_k * spp_k
        dr.eval(acc)

        taken += spp_k
        chunk_elapsed = time.perf_counter() - chunk_start
        if warmup_time is None:
            warmup_time = chunk_elapsed

        # Check if we've reached any checkpoint
        if checkpoint_config is not None and checkpoints:
            crossed = [c for c in checkpoints
                       if c <= taken and c not in checkpoints_saved]
            if crossed:
                # Chunks don't stop at checkpoint boundaries, so every
                # checkpoint crossed within this chunk would be the same
                # accumulated image: save it once, and name it by the spp
                # actually taken rather than the nominal checkpoint value.
                current_img = acc / taken
                img_np = np.array(current_img)

                # Apply tone mapping if provided
                if 'tone_map_func' in checkpoint_config:
                    img_np = checkpoint_config['tone_map_func'](img_np)

                # Generate output filepath
                output_pattern = checkpoint_config.get('output_pattern', 'checkpoint_spp={spp}.png')
                filepath = output_pattern.format(spp=taken)

                # Save using provided save function
                if 'save_func' in checkpoint_config:
                    checkpoint_config['save_func'](img_np, filepath)

                checkpoints_saved.update(crossed)

        # update ETA based on samples completed
        elapsed = time.perf_counter() - start
        eta = None
        if taken > step_spp:
            effective_elapsed = elapsed - warmup_time
            samples_after_warmup = taken - step_spp
            if effective_elapsed > 0 and samples_after_warmup > 0:
                eta = effective_elapsed * (spp_total - taken) / samples_after_warmup
        elif taken > 0 and elapsed > 0:
            eta = elapsed * (spp_total - taken) / taken
        notify(elapsed, eta)

        if verbose:
            pct = 100.0 * taken / spp_total
            elapsed_str = _fmt_eta(elapsed)
            eta_str = _fmt_eta(eta)
            try:
                print(f"\r  {pct:3.0f}% | {taken}/{spp_total} spp | Elapsed: {elapsed_str} | ETA: {eta_str}",
                      end="", flush=True)
            except OSError:
                pass  # Ignore NFS stale file handle errors

    if verbose:
        try:
            print()  # newline after finishing
        except OSError:
            pass
    return acc / taken


def sun_direction_to_scene(azimuth_deg=0.0, elevation_deg=90.0):
    """
    Return unit vector pointing FROM the sun TOWARD the scene.

    Azimuth uses meteorological convention: 0°=North, 90°=East, clockwise.
    """
    dir_to_sun = direction_from_azimuth_elevation(azimuth_deg, elevation_deg)
    direction = np.array([dir_to_sun[0], dir_to_sun[1], -dir_to_sun[2]])
    direction /= np.linalg.norm(direction)
    return direction.tolist()


def sun_direction_to_sun(azimuth_deg=0.0, elevation_deg=90.0):
    """
    Return unit vector pointing FROM scene TO the sun.

    Azimuth uses meteorological convention: 0°=North, 90°=East, clockwise.
    """
    return direction_from_azimuth_elevation(azimuth_deg, elevation_deg).tolist()


def create_mitsuba_scene(sigma_ext, dx, dy, dz, camera_config, spp=256,
                        use_mie_phase=True, mie_channel='gray',
                        wavelength_nm=None, ice_fraction=None,
                        ar_x=None, ar_y=None, height_z=None, verbose=True):
    """
    Create Mitsuba scene with volumetric cloud, sky, and optional ocean.

    Parameters
    -----------
    sigma_ext : ndarray (nx, ny, nz)
        Extinction coefficient field
    dx, dy, dz : float
        Grid spacings
    camera_config : dict
        Camera configuration with keys:
        - 'transform': camera transform
        - 'width', 'height': image dimensions
        - 'fov': field of view
        - 'extinction_multiplier': extinction scaling factor
        - 'sky_type': 'sunsky' (physically-based) or 'constant' or None
        - 'turbidity': sky turbidity (2-6, for sunsky)
        - 'add_ocean': bool, whether to add ocean surface
        - 'sun_azimuth': azimuth angle in degrees (0=N, 90=E, 180=S, 270=W)
        - 'sun_elevation': elevation angle in degrees
    spp : int
        Samples per pixel
    use_mie_phase : bool
        Must be True. Henyey-Greenstein fallback has been removed.
    mie_channel : {'R', 'G', 'B', 'gray'}
        Wavelength channel for Mie phase function (only used if use_mie_phase=True)
    wavelength_nm : float, optional
        Wavelength in nanometers for spectral rendering. If specified, sets sensor to
        render at this specific wavelength. Used for RGB channel rendering.
    ice_fraction : ndarray (nx, ny, nz), optional
        Ice mass fraction field (0 = liquid, 1 = ice). If provided, creates spatially-varying
        phase function blending between liquid and ice phase functions.
    ar_x : float, optional
        Aspect ratio width_x / height_z. If None, computed from nx*dx / (nz*dz).
    ar_y : float, optional
        Aspect ratio width_y / height_z. If None, computed from ny*dy / (nz*dz).
    height_z : float, optional
        Total vertical extent in metres. If None, computed as nz*dz.

    Returns
    --------
    scene : mi.Scene
        Mitsuba scene ready to render
    """
    nx, ny, nz = sigma_ext.shape
    if not use_mie_phase:
        raise ValueError("Henyey-Greenstein fallback is disabled; Mie phase tables are required.")

    # Domain geometry — use caller-provided values or fall back to uniform-dz estimate
    if height_z is None:
        height_z = nz * dz
    if ar_x is None:
        ar_x = (nx * dx) / height_z
    if ar_y is None:
        ar_y = (ny * dy) / height_z

    # Prepare extinction data for Mitsuba. sigma_ext is per metre and
    # Mitsuba's sigma_t is per scene unit; the cube's local z runs [-1, 1],
    # so height_z metres span 2 scene units and one scene unit is
    # height_z / 2 metres (uniformly — the x/y aspect scaling keeps the
    # metre-per-unit ratio the same on every axis).
    extinction_data = (sigma_ext * camera_config['extinction_multiplier']
                       * (0.5 * height_z))[
        ..., np.newaxis
    ].astype(np.float32)
    extinction_data = np.ascontiguousarray(
        np.transpose(extinction_data, (2, 1, 0, 3))
    )

    # Create volume grid
    volume_grid = mi.VolumeGrid(extinction_data)

    # Cube: scale for aspect ratio, centered at origin
    # World space: [-ar_x, ar_x] x [-ar_y, ar_y] x [-1, 1]
    cube_transform = mi.ScalarTransform4f.scale([ar_x, ar_y, 1.0])

    # Grid: map grid [0,1]^3 -> cube local [-1,1]^3 (and apply aspect ratio)
    # Mitsuba expects sigma_t.to_world to place the unit grid into world space, so
    # we first remap [0,1] to [-1,1] and then reuse the cube transform to stretch
    # the medium volume exactly like the enclosing shape.
    grid_to_cube = mi.ScalarTransform4f.translate([-1.0, -1.0, -1.0]) @ mi.ScalarTransform4f.scale([2.0, 2.0, 2.0])
    grid_transform = cube_transform @ grid_to_cube

    # Sun direction (for directional light: from sun to scene)
    sun_az = camera_config.get('sun_azimuth', 0.0)
    sun_el = camera_config.get('sun_elevation', 90.0)
    sun_dir_to_scene = sun_direction_to_scene(sun_az, sun_el)
    sun_dir_to_sun = sun_direction_to_sun(sun_az, sun_el)

    # Create scene dictionary
    camera_origin = camera_config.get('camera_origin')
    camera_inside = False
    if camera_origin is not None:
        cam_x, cam_y, cam_z = map(float, camera_origin)
        eps = 1e-4
        if (-ar_x - eps <= cam_x <= ar_x + eps and
                -ar_y - eps <= cam_y <= ar_y + eps and
                -1.0 - eps <= cam_z <= 1.0 + eps):
            camera_inside = True

    integrator_type = camera_config.get('integrator', 'volpath')
    max_depth = camera_config.get('max_depth', 32)
    rr_depth = camera_config.get('rr_depth', 5)
    sampler_cfg = camera_config.get('sampler', {
        'type': 'independent',
        'sample_count': spp,
    })
    if not isinstance(sampler_cfg, dict):
        raise ValueError(f"camera_config['sampler'] must be a dict, got {type(sampler_cfg).__name__}")
    sampler_type = str(sampler_cfg.get('type', 'independent')).lower()
    if sampler_type == 'sobol':
        raise NotImplementedError(
            "Sobol sampler is not supported yet. "
            "Use sampler type 'independent' for now."
        )
    if 'sample_count' not in sampler_cfg:
        sampler_cfg = dict(sampler_cfg)
        sampler_cfg['sample_count'] = spp

    integrator = {
        'type': integrator_type,
        'max_depth': max_depth,
        'rr_depth': rr_depth,
    }

    if integrator_type == 'volpathmis':
        # same params but rr_depth is named differently
        integrator['max_depth'] = max_depth
    elif integrator_type == 'volpath':
        integrator['max_depth'] = max_depth
    elif integrator_type == 'volpath_simple':
        integrator.pop('rr_depth', None)

    scene_dict = {
        'type': 'scene',
        'integrator': integrator,

        # Camera/sensor
        'sensor': {
            'type': 'perspective',
            'fov': camera_config.get('fov', 45),
            # Stated, not inherited: this IS Mitsuba's default, and it is the
            # axis witness and soar march along too (see camera.py). Left
            # implicit it reads like an oversight, which is how the two sides
            # drifted apart in the first place.
            'fov_axis': 'x',
            'to_world': camera_config['transform'],
            'sampler': sampler_cfg,
            'film': {
                'type': 'hdrfilm',
                'width': camera_config['width'],
                'height': camera_config['height'],
                'rfilter': {'type': 'gaussian'},
            }
        },

        # Cloud volume with proper aspect ratio
        'cloud': {
            'type': 'cube',
            'to_world': cube_transform,
            'bsdf': {'type': 'null'},  # Invisible boundary
            'interior': {
                'type': 'heterogeneous',
                'id': 'cloud_medium',
                'sigma_t': {
                    'type': 'gridvolume',
                    'grid': volume_grid,
                    'to_world': grid_transform,  # Map grid [0,1]^3 to cube local [-1,1]^3
                    'wrap_mode': 'mirror',  # Mirror at boundaries
                },
                'albedo': {'type': 'rgb', 'value': [0.9999, 0.9999, 0.9999]},
                'phase': None,  # Will be set below
            }
        },
    }

    # Configure phase function (Mie tables only)
    # If ice_fraction is provided, create spatially-varying blend between liquid and ice phases
    if ice_fraction is not None:
        if verbose:
            print("  Setting up mixed-phase (liquid/ice) rendering...")

        # Prepare ice fraction grid for Mitsuba (same transform as extinction)
        ice_fraction_data = ice_fraction[..., np.newaxis].astype(np.float32)
        ice_fraction_data = np.ascontiguousarray(
            np.transpose(ice_fraction_data, (2, 1, 0, 3))
        )
        ice_fraction_grid = mi.VolumeGrid(ice_fraction_data)

        liquid_phase = {'type': 'tabphase',
                        'values': phase_values('liquid', mie_channel)}
        ice_phase = {'type': 'tabphase',
                     'values': phase_values('ice', mie_channel)}

        if verbose:
            print(f"  Liquid and ice phase tables (channel={mie_channel}), "
                  "mixed by the ice fraction grid")

        # Spatially-varying blend between liquid and ice
        scene_dict['cloud']['interior']['phase'] = {
            'type': 'blendphase',
            'phase_0': liquid_phase,  # phase_0 when weight=0 (liquid)
            'phase_1': ice_phase,      # phase_1 when weight=1 (ice)
            'weight': {
                'type': 'gridvolume',
                'grid': ice_fraction_grid,
                'to_world': grid_transform,
                'wrap_mode': 'mirror'
            }
        }

    else:
        # Liquid only: Bouthors' (2008) Mie function.
        if verbose:
            print(f"  Liquid phase table (channel={mie_channel})")
        scene_dict['cloud']['interior']['phase'] = {
            'type': 'tabphase',
            'values': phase_values('liquid', mie_channel),
        }

    if camera_inside:
        scene_dict['sensor']['medium'] = {'type': 'ref', 'id': 'cloud_medium'}

    # Add sky/sun based on configuration
    sky_type = camera_config.get('sky_type', 'constant')

    if sky_type == 'sunsky':
        # Physically-based Hosek-Wilkie sun+sky model (works in RGB/spectral)
        scene_dict['sunsky'] = {
            'type': 'sunsky',
            'sun_direction': sun_dir_to_sun,  # Direction TO the sun (upward)
            'turbidity': camera_config.get('turbidity', 3.0),  # 2=clear, 6=hazy
            'albedo': camera_config.get('ground_albedo', 0.3),  # Default ground albedo
            'sun_scale': camera_config.get('sun_scale', 1.0),
            'sky_scale': camera_config.get('sky_scale', 1.0),
        }
    elif sky_type == 'constant':
        # Simple constant sky + directional sun
        if verbose:
            print(f"  Using constant sky + directional sun")
        scene_dict['sun'] = {
            'type': 'directional',
            'direction': sun_dir_to_scene,
            'irradiance': {'type': 'rgb', 'value': [1000.0, 1000.0, 1000.0]}
        }
        # Default: #334A6C = RGB(51, 74, 108) = (0.2, 0.2902, 0.4235)
        sky_color = camera_config.get('sky_color', [0.2, 0.2902, 0.4235])
        scene_dict['sky'] = {
            'type': 'constant',
            'radiance': {'type': 'rgb', 'value': sky_color}
        }
    elif sky_type is None:
        # No sky, just sun
        if verbose:
            print(f"  Using directional sun only (no sky)")
        scene_dict['sun'] = {
            'type': 'directional',
            'direction': sun_dir_to_scene,
            'irradiance': {'type': 'rgb', 'value': [1000.0, 1000.0, 1000.0]}
        }

    # Add ocean surface if requested
    if camera_config.get('add_ocean', False):
        ocean_size_multiplier = camera_config.get('ocean_size_multiplier', 100.0)
        ocean_height = camera_config.get('ocean_height', -0.99)
        # Capped at the cube's ceiling only. The floor is deliberately open:
        # for data that starts aloft, the physical sea surface lies BELOW the
        # cube, and pinning it to -1 would hang the ocean at cloud base.
        ocean_height = float(min(ocean_height, 1.0))
        ocean_size_x = ar_x * ocean_size_multiplier
        ocean_size_y = ar_y * ocean_size_multiplier
        ocean_reflectance = camera_config.get('ocean_reflectance', [0.2, 0.3, 0.4])

        ocean_transform = (
            mi.ScalarTransform4f.translate([0.0, 0.0, ocean_height]) @
            mi.ScalarTransform4f.scale([ocean_size_x, ocean_size_y, 1.0])
        )

        scene_dict['ocean'] = {
            'type': 'rectangle',
            'to_world': ocean_transform,
            'bsdf': {
                'type': 'twosided',  # Visible and reflective from above/below
                'bsdf': {
                    'type': 'diffuse',
                    'reflectance': {'type': 'rgb', 'value': ocean_reflectance},
                }
            }
        }

    scene = mi.load_dict(scene_dict)
    return scene


def tone_map(image, exposure=1.0, gamma=1.4):
    """Reinhard tone mapping with gamma correction."""
    exposed = image * exposure
    tone_mapped = exposed / (1.0 + exposed)
    rgb = np.power(np.clip(tone_mapped, 0, 1), 1.0 / gamma)
    return rgb


def render_view(
    sigma_ext: np.ndarray,
    dx: float,
    dy: float,
    dz: float,
    view_config: Dict,
    output_file: str,
    checkpoint_spp: Optional[list] = None,
    ice_fraction: np.ndarray = None
) -> np.ndarray:
    """
    Render a single view and save to file.

    Parameters
    ----------
    sigma_ext : ndarray
        Extinction coefficient field
    dx, dy, dz : float
        Grid spacings
    view_config : dict
        View configuration (camera position, sky, etc.).
        May include 'ar_x', 'ar_y', 'height_z' for proper domain geometry.
    output_file : str
        Path to save rendered image
    checkpoint_spp : list of int, optional
        SPP values at which to save checkpoint images (e.g., [2, 32, 128, 512, 2048])
    ice_fraction : ndarray, optional
        Ice mass fraction field (0 = liquid, 1 = ice) for mixed-phase clouds

    Returns
    -------
    img_np : ndarray
        Rendered and tone-mapped image
    """
    print("  RGB mode: single RGB render with luminance-weighted Mie phase")
    return render_view_single(sigma_ext, dx, dy, dz, view_config,
                              output_file, checkpoint_spp, ice_fraction)



def render_view_single(
    sigma_ext: np.ndarray,
    dx: float,
    dy: float,
    dz: float,
    view_config: Dict,
    output_file: str,
    checkpoint_spp: Optional[list] = None,
    ice_fraction: np.ndarray = None
) -> np.ndarray:
    """
    Render a single RGB view with wavelength-averaged Mie phase function.

    Uses full RGB rendering with physically-based sunsky.

    Internal function called by render_view.
    """
    # Create scene
    scene = create_mitsuba_scene(
        sigma_ext, dx, dy, dz,
        view_config,
        spp=view_config['spp'],
        ice_fraction=ice_fraction,
        ar_x=view_config.get('ar_x'),
        ar_y=view_config.get('ar_y'),
        height_z=view_config.get('height_z'),
    )

    # Helper function to save checkpoint images
    def save_checkpoint_image(img_np, filepath):
        dpi = 192
        height = view_config['height']
        width = view_config['width']
        fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(img_np, origin='upper')
        ax.axis('off')
        fig.savefig(filepath, dpi=dpi)
        plt.close(fig)

    # Helper function to apply tone mapping
    def apply_tone_map(img_np):
        return tone_map(img_np, exposure=view_config.get('exposure', 1.0))

    # Set up checkpoint configuration
    checkpoint_config = None
    if checkpoint_spp is not None and len(checkpoint_spp) > 0:
        # Generate output pattern based on output_file
        output_path = Path(output_file)
        output_pattern = str(output_path.parent / f"{output_path.stem}_spp{{spp}}{output_path.suffix}")

        checkpoint_config = {
            'checkpoints': checkpoint_spp,
            'output_pattern': output_pattern,
            'tone_map_func': apply_tone_map,
            'save_func': save_checkpoint_image
        }

    # Render
    step = view_config.get('progress_interval', 2)
    image = render_with_progress(scene,
                                spp_total=view_config['spp'],
                                step_spp=step,
                                seed=view_config.get('seed', 0),
                                checkpoint_config=checkpoint_config)

    # Convert to numpy
    img_np = np.array(image)

    # Tone mapping
    img_np = tone_map(img_np, exposure=view_config.get('exposure', 1.0))

    # Save final image
    dpi = 192
    height = view_config['height']
    width = view_config['width']
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img_np, origin='upper')
    ax.axis('off')
    fig.savefig(output_file, dpi=dpi)
    plt.close(fig)


    return img_np
