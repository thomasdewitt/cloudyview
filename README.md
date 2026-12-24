# CloudyView

A toolkit for 3D cloud field visualization with optical depth calculations and Monte Carlo radiative transfer.

## Interactive rendering in browser (recommended)

Visit [thomasddewitt.com/soar](https://thomasddewitt.com/soar), open your NetCDF file containing cloud condensate, adjust quality and time of day, and render images and videos. Soar flies with the `glimpse` or the `witness` renderer, and takes stills with `behold` too; all three are described below.

![Glimpse render of a STEAM cloud field, looking into the sun](https://raw.githubusercontent.com/thomasdewitt/cloudyview/main/docs/witness_small_c002_s0100_into_sun.png)

## Programmatic rendering: Overview

For rendering with more fine-grained control, `cloudyview` may be installed to give four terminal commands for renders in four increasing levels of cost:

- **Peek** (`peek`): Quick optical depth calculation + 2D visualization from above, like a satellite image
- **Glimpse** (`glimpse`): Ray marching on the GPU in a second or two, in a light that is worked out without photons
- **Witness** (`witness`): A Monte Carlo light bake on the GPU, then a ray march through it, in physical radiance; one bake serves any number of views
- **Behold** (`behold`): Monte Carlo path tracing on the GPU, with droplets, ice crystals, rain, air, haze and sea, in colour

The source code for Soar is in `web/soar`.

## Quick Start: Terminal Commands

For `glimpse` and `behold`, it is recommended to first choose your view in [Soar](https://thomasddewitt.com/soar), and use the "Render this view in terminal" command, which gives a command to copy-paste.

All scripts require a NetCDF file with cloud ice/water mixing ratio variables.

### Peek: Quick 2D View

```bash
peek example_cloud.nc
```

Generates a matplotlib visualization of column optical depth.

Options:

- `--output`, `-o`: Folder to write to, or the picture's own name, ending in `.png` (default: here)
- `--label-dirs`: Label N/S/W/E sections of the domain
- `--label`: Overlay camera marker and field-of-view on the top view
- `--camera-position X Y Z`, `--camera-azimuth`, `--camera-elevation`, `--fov`:
  Camera used by `--label` (same conventions as glimpse/behold)

### Glimpse: Fast Volumetric Rendering

```bash
glimpse example_cloud.nc
```

Draws the picture `witness` does, in a light made in a moment without photons
(by diffusion inside the cloud, and at each point by what it sees), so there is
nothing to bake. Sky, haze and sea are witness's; the light in the cloud is
within some 10 to 30 % of witness's from place to place. It also draws what
witness does not: with `--surface city`, soar's night city, whose clouds are lit
by the moon, the night sky and the streets.

`--size W H` sets the image size (default 600×400). `--quality` sets the tier:
`minimal`, `low`, `medium` or `high`, as in the app, or `max`, which the app does
not have: the shortest steps and, by day, the most rays.

Options:

| Argument                  | Default      | Description                                                                   |
| ------------------------- | ------------ | ----------------------------------------------------------------------------- |
| `--output`, `-o`          | `.`          | Folder to write to, or the picture's own name, ending in `.png`               |
| `--camera-position X Y Z` | `0 0 -0.999` | Camera position in relative coords (±1.0 = domain edge)                       |
| `--camera-azimuth`        | `0`          | Camera azimuth in degrees (0=N, 90=E, 180=S, 270=W)                           |
| `--camera-elevation`      | `35`         | Camera elevation in degrees (angle above horizon)                             |
| `--fov`                   | `100`        | Horizontal field of view in degrees                                           |
| `--sun-azimuth`           | `20`         | Sun azimuth in degrees                                                        |
| `--sun-elevation`         | `55`         | Sun elevation in degrees                                                      |
| `--exposure`              | automatic    | Tone-map exposure (soar's "render in terminal" writes its metered value here) |
| `--gamma`                 | `1.66`       | Tone-map gamma                                                                |
| `--white-point`           | `30.0`       | Extended-Reinhard white point: the exposed radiance mapping to 1.0            |
| `--contrast`              | `1.0`        | Display contrast about mid-grey, applied after the gamma encode               |
| `--haze`                  | `2.02e-05`   | Extinction of dry haze at the ground, per metre, as for `behold`              |
| `--ice-habit`, `--ice-roughness` | `8 columns`, `moderate` | The ice crystals, as for `behold`                         |
| `--periodic`              | off          | Wrap the domain in x and y, as soar does for LES fields                       |
| `--nest-group GROUP`      | —            | NetCDF group in the same file holding a finer field to render as a nest       |

The image controls are the same knobs the browser app exposes, so a soar
view reproduces exactly in the terminal. All three commands also accept the
dataset-selection overrides described under
[Input Data Requirements](#input-data-requirements) (`--group`,
`--liquid-water-var`, `--x-dim`, ...); see `glimpse --help` for the full
list.

### Soar: Render a Recorded Flight

```bash
soar cloudyview_track_20260901.json
```

Re-renders a flight track recorded in the browser app (R to record, then
"Save the track") into an H.264 mp4 next to the track. Every frame is
rendered with the quality tier's converged accumulation — the still the app
reaches when the camera stops — so the video has none of the in-flight
motion speckle, and the frame timing is the track's, whatever each frame
cost. Everything about the picture (field, sun, exposure, tone map, haze,
quality tier, size, the night city) comes from the track's header, so
the command needs only the track; the flags override one thing at a time.

| Argument             | Default              | Description                                                       |
| -------------------- | -------------------- | ----------------------------------------------------------------- |
| `--output`, `-o`     | track name + `.mp4`  | Video path                                                        |
| `--field FILE.nc`    | the header's path    | The cloud field, when it is not where the header says             |
| `--size W H`         | the capture size     | Video size (odd sizes round down to even)                         |
| `--fps`              | `60`                 | Frame rate                                                        |
| `--quality`          | the header's tier    | Render at another soar tier                                       |
| `--crf`              | `18`                 | x264 quality, lower is better                                     |
| `--nest-group GROUP` | —                    | As for `glimpse`                                                  |

Needs a GPU and the `ffmpeg` binary on PATH; there is no fallback encoder.
The browser renders the same track in the tab ("Render it to video") — this
is for a GPU under your own control, a render that survives the tab, and a
terminal to watch it from.

### Witness: Baked Light

```bash
witness example_cloud.nc --save-light example_cloud.light.npz
witness example_cloud.nc --light example_cloud.light.npz --camera-azimuth 90 -o east.png
```

Walks photons from the sun through the field and the air about it, keeping
the light scattered into every cell (the bake), then follows each pixel's
rays through the field and that light, adding the first scattering of the
sun's beam exactly (the march). The bake depends on the field, the sun, the
air and the sea, not on the camera: `--save-light` keeps it, and `--light`
renders another view from it without baking again. It takes behold's
camera, sun, air, ice and sea flags, writes `witness_example_cloud.png`,
and with `--radiance` the radiance, which `develop` reads as it reads
behold's.

It differs from behold in the light scattered more than once, which it takes
to leave every point of cloud evenly: on four demo fields a picture's cloud
summed to 0.90 to 1.11 times behold's, with thin edges too dark and the
darkest bases too bright. The air has one relative humidity throughout.

| Argument | Default | What it sets |
|---|---|---|
| `--light FILE` | — | Render from a light saved before; the sun, air, ice and sea are then the light's |
| `--save-light FILE` | — | Save the baked light |
| `--photons` | `10000000` | Photons from the sun. A low sun needs more |
| `--margin` | the box's top over the tangent of the sun's elevation | Clear air about an open field, m |
| `--air-grid` | `1000` | Width of the columns the air's light is kept in, m |
| `--seed` | `0` | Another sample of the bake's noise |
| `--size`, the camera, sun, air, ice and sea flags, `--periodic`, `--nest-group`, the picture | as `behold` | |

### Behold: Path Tracing

```bash
behold example_cloud.nc
```

Follows light paths back from every pixel, through droplets, ice crystals, rain,
air and haze and off the sea, and writes `behold_example_cloud.png`. With
`--radiance` it also saves the light itself, as `.npz`; `develop` makes more
pictures from that file without tracing again.

```bash
behold example_cloud.nc --spp 1024 --size 1920 1080 --radiance
develop behold_example_cloud.npz --exposure 0.5 -o darker.png
```

| Argument | Default | What it sets |
|---|---|---|
| `--spp` | `256` | Samples per pixel. Four times as many halves the noise |
| `--size W H` | `960 640` | Image size in pixels |
| `--radiance` | off | Also save the radiance |
| `--camera-position X Y Z` | `0 0 -0.999` | Relative position (±1.0 = domain edge; z = -1 is the sea) |
| `--camera-azimuth`, `--camera-elevation`, `--fov` | `0`, `35`, `100` | Camera, degrees (0=N, 90=E; `fov` is horizontal) |
| `--sun-azimuth`, `--sun-elevation` | `20`, `55` | Sun, degrees |
| `--haze` | `2.02e-05` | Extinction of dry haze at the ground, per metre |
| `--relative-humidity` | `0.8` | 0 to 1; haze thickens with it |
| `--ice-habit`, `--ice-roughness` | `8 columns`, `moderate` | The ice crystals |
| `--wind-speed` | `5` | Over the sea, m/s |
| `--no-ocean` | off | Black below, in place of the sea |
| `--periodic` | off | Repeat the field without end in x and y |
| `--nest-group GROUP` | — | NetCDF group in the same file holding a finer field, rendered in its place inside the field |
| `--exposure`, `--gamma`, `--white-point`, `--contrast` | automatic exposure | The picture |

## Installation for programmatic rendering

```bash
pip install cloudyview
```

`glimpse`, `witness` and `behold` need a GPU (WebGPU via wgpu-py; Metal on a Mac, Vulkan or D3D12
elsewhere). The soar shader and the ocean and city tiles ship inside the
package (`cloudyview/soar/`); the web app reaches the same files through
symlinks under `web/soar/`, so the browser and the Python host compile one
shader.

### Development install

```bash
git clone https://github.com/thomasdewitt/cloudyview
cd cloudyview
uv sync
```

or `pip install -e ".[dev]"`.

## Library usage

CloudyView is library-first. The CLIs are thin wrappers over these functions.

```python
import cloudyview as cv

# Load — one file with both variables, or split files (SAM LPT-style
# output writes one variable per file: ..._QC_*.nc, ..._QI_*.nc)
field = cv.load("cloud.nc")                          # autodetect qc + qi
field = cv.load("..._QC_0000000600.nc",
                ice="..._QI_0000000600.nc")          # split liquid/ice files
field = cv.load("cloud.nc", liquid_water_var="QC")   # explicit overrides

field.lwc, field.iwc      # (nx, ny, nz) float32 g/kg; iwc may be None
field.rwc                 # the rain's, or None
field.x, field.y, field.z # 1D coords, meters

cam = cv.Camera(position=(0, -0.8, -0.95),  # relative coords, ±1 = domain edge
                azimuth=0,                  # met bearing: 0=N, 90=E
                elevation=35,               # degrees above horizon
                fov=100)                    # horizontal field of view

albedo = cv.peek(field)                           # (ny, nx) two-stream visual albedo
img = cv.glimpse(field, camera=cam, size=(600, 400))   # (H, W, 3) in [0, 1]

light = cv.bake(field, sun_azimuth=120, sun_elevation=40)  # slow, once
view = cv.witness(field, camera=cam, light=light)      # a RadianceImage
light.save("cloud.light.npz")                          # cv.load_light reads it

view = cv.behold(field, camera=cam, spp=1024)          # a RadianceImage
view.save("view.npz")                                  # cv.load_radiance reads it
dark = cv.to_image(view, exposure=0.5)                 # (H, W, 3) in [0, 1]
bright = cv.to_image(view, exposure=4.0)               # from the same light

cv.save_image(bright, "render.png")
```

Notes:

- Render functions never write files; use `cv.save_image` or matplotlib for
  output.
- `cv.glimpse(...)`, `cv.witness(...)` and `cv.behold(...)` run the same WGSL
  shaders as the browser app, through wgpu.
- `cv.witness` keeps the field on the GPU between calls, so more views of
  it cost only their march; `from cloudyview.witness import release` lets
  it go. A field changed in place after its first bake or witness is still
  rendered as it was until `release()`.
- Library code raises exceptions and is quiet by default
  (`verbose=True` restores the CLI-style diagnostics).
- The functions `cv.peek` / `cv.glimpse` / `cv.witness` / `cv.behold` shadow the
  same-named submodules on the package namespace; the modules remain
  importable directly (e.g. `from cloudyview.glimpse import NestedLevel`).
- A finer field nested inside a coarser one renders as
  `cv.glimpse(field, camera, nest=fine_field)`, and the same in `cv.witness`,
  `cv.bake` and `cv.behold`. It is placed by the two fields' own metres, must lie
  inside the coarser one, and its cloud scatters with the coarser one's shares of
  ice and rain.
- `cloudyview.image.read_metadata("still.png")` returns what soar embedded
  in a still: the source file, camera, sun and the command that reproduces
  it.

## Input Data Requirements

NetCDF files must contain:

- **Liquid water variable** (required): One of `qc`, `QC`, `ql`, `QL`, `LWC`, `clw`, `cloud_liquid_water_mixing_ratio`, `liquid_water_content`, `q_liquid`, or `lwc`
- **Ice water variable** (optional): One of `qi`, `QI`, `qice`, `QICE`, `IWC`, `cli`, `cloud_ice_mixing_ratio`, `ice_water_content`, `q_ice`, or `iwc`
- **Rain water variable** (optional): One of `qr`, `QR`, `qrain`, `QRAIN`, `plw`, `RWC`, `rain_water_mixing_ratio`, `rain_water_content`, `q_rain`, or `rwc`, in the liquid's group. `--no-rain` leaves it out. SAM's `QP` is rain, snow and graupel together, and is not read as rain
- **Spatial dimensions**: Must be 3D, with physical x/y/z coordinates
- **Temporal dimension**: One timestep is rendered; pick it with `--timestep N` on a multi-step file

When autodetection is not enough — non-standard names, variables inside
NetCDF groups, unusual dimension names — all the commands accept the same
override flags: `--group`, `--liquid-water-var`, `--liquid-water-group`,
`--ice-water-var`, `--ice-water-group`, `--rain-water-var`, `--coords-group`,
`--x-coord`/`--y-coord`/`--z-coord`, and `--x-dim`/`--y-dim`/`--z-dim`.
Physical x/y/z coordinates are always required (index axes are not enough:
optical depth and rendering depend on grid spacing). See `glimpse --help`
for the rules and example patterns.

## Coordinate System

CloudyView uses the **meteorological convention**:

- **East** = +x direction
- **North** = +y direction
- **Up** = +z direction

Azimuth angles use the meteorological convention (clockwise from North):

- 0° = North, 90° = East, 180° = South, 270° = West

Elevation angles are measured from the horizon:

- 0° = horizon, 90° = zenith, -90° = nadir

## Usage Examples

### Quick Visualization Pipeline

```bash
# 1. Quick 2D overview
peek my_cloud_data.nc

# 2. Fast volumetric render
glimpse my_cloud_data.nc

# 3. Baked light, two views of it
witness my_cloud_data.nc --save-light light.npz
witness my_cloud_data.nc --light light.npz --camera-azimuth 180 -o south.png

# 4. Path-traced render
behold my_cloud_data.nc --spp 1024 --output ./renders
```

### Glimpse Examples

```bash
# Default render
glimpse cloud.nc

# The finest tier, custom camera
glimpse cloud.nc --quality max --camera-position 0 -0.9 -0.99 --camera-azimuth 0 --camera-elevation 35

# Custom size (default 600x400)
glimpse cloud.nc --size 1200 800
```

### Witness Examples

```bash
# Bake once, keep the light, and the radiance for develop
witness cloud.nc --save-light cloud.light.npz --radiance

# Another view of the same light: only the march runs
witness cloud.nc --light cloud.light.npz --camera-azimuth 270 --camera-elevation 10 -o west.png

# A low sun, with more photons for the clear air about the field
witness cloud.nc --sun-elevation 12 --photons 268435456
```

### Behold Examples

```bash
# Quick look
behold cloud.nc --spp 32

# A large, clean picture, with the light saved
behold cloud.nc --spp 4096 --size 1920 1080 --radiance --output ./final_renders

# Clear air, a low sun, smooth ice crystals (which make halos)
behold cloud.nc --haze 0 --sun-elevation 12 --ice-roughness smooth
```

## Where things are

- `cloudyview/` is the Python package: loading (`field.py`, `io.py`), the
  four renderers (`peek.py`, `glimpse.py`, `witness.py`, `behold.py`),
  what witness and behold share (`scene.py`), and `track.py`, which renders
  a recorded flight (`soar TRACK.json`).
- `cloudyview/soar/` is what the renderers and the browser share: the WGSL
  shaders (`shader/`), the surface tiles, and the Python hosts that run them
  through wgpu.
- `web/soar/` is the browser app.
- `docs/architecture.md` describes how the pieces fit.

## Features

### Visualizations

- **Peek**: 2D column optical depth visualization
- **Glimpse**: Witness's ray march in a light made without photons
- **Witness**: A Monte Carlo light bake and a ray march through it, in physical radiance
- **Behold**: Monte Carlo path tracing, in physical radiance

### Data Handling

- Automatic variable name inference (tries common naming conventions)
- Comprehensive validation (checks dimensions, units and coordinates)
- Cloud water, cloud ice and rain
- Works with different coordinate systems
- Uneven vertical levels, each read at its own height

### Radiative Transfer (Behold)

- Unlimited scattering in cloud, air and haze, on the GPU
- Phase functions and albedos of droplets, ice crystals and raindrops per colour channel
- Rayleigh scattering by the air, and haze that thickens with humidity
- A sea with waves, roughened by the wind
- Radiance out, for any number of pictures
- Ocean surface with realistic reflections

### Configuration

- Built-in defaults with CLI overrides
- Relative coordinate positioning (±1.0 = domain edge)
- Customizable rendering parameters via CLI flags

## Dependencies

### Core Dependencies

- `numpy>=1.20`: Array operations
- `matplotlib>=3.3`: 2D plotting
- `xarray>=0.18`: NetCDF file handling with labeled arrays
- `netCDF4>=1.5`: NetCDF4 file support
- `wgpu>=0.30`: WebGPU for glimpse, witness and behold (needs a GPU at run time)

## Scattering tables

`cloudyview/phase_tables.npz` holds the phase functions and albedos of cloud
droplets and rain (Mie theory) and ice crystals (Yang et al. 2013), per colour
channel.
`tools/make_phase_tables.py` makes it and gives the sources.

## Author

Thomas D. DeWitt (https://github.com/thomasdewitt/)

## License

MIT License - See LICENSE file for details
