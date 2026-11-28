# The path tracer in the shader host: first checks and speed

2026-11-28, RTX 5080, branch `full-monte-carlo`. The tracer is
`cloudyview/soar/shader/pathtrace.wgsl` and its host
`cloudyview/soar/pathtracer.py`; what it does is described at the top of the
shader file. The reference throughout is behold's local-majorant integrator
(`cloudyview/local_majorant.py` on branch `behold-majorants`), run from that
branch's checkout by `behold_reference.py`.

Timings were taken with the GPU to themselves (`flock
/run/user/1000/cloudyview-gpu.lock`). Standard errors are from independent
samples (the tracer) or independent passes (the reference), never from a
fit.

## 1. Checks with exact answers (`analytic_checks.py`)

A lumpy blob of cloud in a 64^3 box, bricks of 1, 4 and 8 cells.

- **Furnace** (albedo 1, sky of radiance 1 everywhere, no sun, no sea):
  every pixel is exactly 1.
- **Absorption** (albedo 0): each pixel is the mean of exp(-tau) over the
  pixel, integrated in numpy along the same rays through the same trilinear
  half-precision field. Over the 2,216 pixels the cloud covers, 4,096
  samples: z mean -0.027 to -0.016 (its standard error is 0.021), z rms
  0.96 to 1.01.
- No read of the field exceeded its brick's majorant in any run here or
  below.

## 2. Against behold (`behold_reference.py`, `compare.py`)

The two are given the same problem: behold's sky baked to a table and its
sun's irradiance taken from its own sampling weights, a box film filter,
the field's outer cells zeroed (Mitsuba mirrors at the box face where the
shader's field tapers to zero), and behold's phase functions *as behold
reads them* (evenly spaced in the cosine; see section 4). 240 x 160,
unbounded depth, shadow-ray roulette at 0.1, no throughput roulette.

| case | scatterings per path | tracer / reference over cloud pixels | per-pixel z rms | 8 x 8 block z rms |
|---|---|---|---|---|
| TWP-ICE test field 128^2, from above, 1024 spp | 0.34 | 0.9944 +- 0.0087 | 1.011 | 0.985 |
| the same, from below | 1.40 | 0.9999 +- 0.0023 | 1.017 | (see note) |
| TWP-ICE demo, 128^2 columns about its thickest, from below, ice scattered as liquid, 256 spp | 1310 | 0.9969 +- 0.0028 | 1.008 | 1.012 |

Note on the view from below: its clear-sky pixels differ by 0.02% (the sky
table's interpolation) with standard errors near zero, which swamps a z
statistic taken over all pixels, and the few pixels that show the sun
differ by 2.1% in sum. The second is Mitsuba's: a float64 quadrature of its
emitter over the disc gives 0.999 of the irradiance its samples carry, and
the tracer's disc sums to that irradiance over the pixel's solid angle,
while the reference image's disc is 2.1% short. Its cone test is a float32
`dot >= cos` on a disc where 1 - cos is 1.1e-5; the tracer tests
`|d - s|^2 / 2 <= 1 - cos` with the right-hand side passed from double.

## 3. Speed

Paths per second, same image, same samples, GPU to itself.

| case | behold local (no levers) | WGSL tracer |
|---|---|---|
| TWP-ICE test field from below, 1.4 scatterings per path | 6.5e7 | 4.2e7 |
| thick TWP-ICE crop from below, 1310 scatterings per path | 1.91e5 (51.6 s) | 1.17e6 (8.4 s) |

On thin cloud the two are alike. On deep paths the tracer is 6.1 times
faster, which is the lane design: every lane takes the same number of
tracker steps per dispatch, so none waits for the longest path or the
longest shadow walk (behold's kernel does useful work 6-8% of the time; its
results.md, section 5). Shadow walks are 70% of the tracer's tentative
collisions in the thick case, so the sun-roulette lever has as much to give
here as there.

## 4. The phase functions

behold hands its tables to Mitsuba's `tabphase`, which reads values as
evenly spaced in the scattering cosine, backward first. The tables are not
that:

- **Ice** (`IceMie0/IceMiePF3_normalized.txt`): written at the Baum
  database's 498 scattering angles from 0 degrees (forward) up, unevenly
  spaced. Read by `tabphase` the forward peak sits at backscatter:
  Mitsuba's evaluation of behold's ice function is 0.0206 /sr at 0 degrees
  and 2.16 /sr at 180, g = -0.30. The database's function has g = 0.80
  and 57% of its energy within 10 degrees of forward.
- **Liquid** (`Mie0/MiePF3_normalized.txt`): the right way round, but at
  0.1 degree steps in angle (read that way the fogbow is at 143.9 degrees
  and the glory at 177.7; read by cosine, at 126.8 and 167). A true angle
  theta is rendered at acos(1 - theta / 90): 1 degree at 8.5. g is 0.891
  as behold reads it and 0.872 read by angle.

`cloudyview/phase.py` reads both on their own grids, and the tracer's
tables take nodes at any spacing. Section 2 used behold's reading so that
the comparison was of the transport; the stills below use
`cloudyview/phase.py`.

## 5. The forward peak (`forward_peak_check.py`)

Read as tabulated, half of each function's energy is in a forward peak a
degree or a few wide. Followed literally, the sunlight that reaches a point
through such scatterings is found only when a path happens to be heading at
the sun as it scatters, and the picture is speckled at every angle from the
sun: 1.5% of the cirrus still's cloud pixels above twice their
neighbourhood at 1024 spp, 0.03% with the peaks cut out of the tables.

The tracer's default gathers that light by the shadow rays instead (the top
of `pathtrace.wgsl`), which approximates the direct beam's angular spread
and nothing else. Against the peak followed literally, two independent
literal runs each, at 240 x 121:

| view | literal runs | ratio of sums over cloud | 8 x 8 block ratios, 5th to 95th percentile | the two literal runs against each other |
|---|---|---|---|---|
| stratified cirrus (ice, sun 4.5 degrees up) | 262,144 spp, a share 0.3 of directions aimed at the sun | 1.0004 | 0.998 to 1.003 | 1.0003; 0.997 to 1.004 |
| marine congestus (thick liquid, sun 51.5 degrees up) | 65,536 spp, plain | 0.9993 | 0.984 to 1.014 | 0.9996; 0.980 to 1.016 |

In neither is the approximation resolved: it sits inside the scatter of two
exact answers. For equal noise it took about a hundredth of the samples on
the cirrus and about a thirtieth on the congestus.

Aiming a share of scattered directions at the sun (with the matching
weight) keeps the literal estimate unbiased and tames the peak where paths
are short. It cannot be used in thick cloud: the weights multiply along a
path, and over hundreds of scatterings a few paths carry everything. Two
aimed runs of 32,768 spp on the congestus view differed by 15% in their
sums, with block ratios from 0.54 to 1.69. The throughput roulette has to
be off with it for a related reason.

## 6. The demo stills

1920 x 963, `still.py`, the corrected phase functions, the forward peak by
the shadow rays, behold's sky as a table.

| still | samples | seconds of stepping | paths / s | cloud relative error, median / p90 |
|---|---|---|---|---|
| stratified cirrus | 4096 | 31 | 2.5e8 | 0.016 / 0.023 |
| marine congestus | 1024 | 54 | 3.5e7 | 0.055 / 0.092 |

behold's local-majorant integrator on the congestus still the night before
(old tables, no levers): 2.3e6 paths / s.

## 7. Like for like on the corrected tables

Both tracers with the corrected phase functions and the forward peak by
the shadow rays (behold: `local_majorant` at `a4e5d00`, `sky_by_escape` and
`peak_by_shadow`), the scene pinned as in section 2, the TWP-ICE demo
cropped to 128 x 128 columns from below, 1024 spp each, 1360 scatterings a
path:

| | tracer / behold over cloud | per-pixel z rms | 8 x 8 block z rms | seconds, behold / tracer |
|---|---|---|---|---|
| ice scattered as liquid | 0.9995 +- 0.0009 (R, G, B: 0.9994, 0.9996, 0.9996) | 1.006 | 0.951 | 226 / 45 |
| liquid and ice mixed by the ice fraction | 1.0000 +- 0.0009 | 1.007 | 0.954 | 303 / 59 |

That is with the tracer's sea reaching far. With the sea ending at behold's
100 box half-widths the tracer read 1.0061 +- 0.0009 (R, G, B: 1.0069,
1.0062, 1.0039), on the liquid scene and the mixed-phase one alike: beyond
the sea's edge the tracer shows the horizon's sky and behold shows black,
and that sliver under the horizon is 0.6% of the light under this cloud.
The tracer's default range is now 1e7 m, where the sliver is nothing. (The
mixed-phase scene is a weak test of the ice mix: the ice in this crop is
above what the view from below shows, and the two scenes' results agree to
three digits.)

The full congestus stills of the two tracers, each with its own scene
(behold: mirrored box faces, Gaussian film filter, cosine tables, its
finite sea; the tracer: tapered faces, box filter, angle tables, and at the
time the short sea range), by optical-depth band on behold's map, tracer /
behold: 1.006 (0.1-1), 1.014 (1-10), 1.000 (10-100), 0.987 (100+). Not
attributed band by band.

## Regenerating

    uv run python benchmarking/2026-11-28-full-monte-carlo/analytic_checks.py
    cd ../cloudyview-census && uv run --extra behold python \
        ../cloudyview/benchmarking/2026-11-28-full-monte-carlo/behold_reference.py \
        --field data/TWPICE_subvolume_128x128_5km.nc --view below --out CASE
    uv run python benchmarking/2026-11-28-full-monte-carlo/compare.py CASE

The cases, references and stills are under `cases/`, not in git.
