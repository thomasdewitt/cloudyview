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

## 8. The stepping (`levers.py`, `analytic_checks.py`)

Four changes to how the lanes are stepped, none to a sample's mean. What
each is, is at the top of `pathtrace.wgsl`.

| | before (`2fdd99a`) | after | |
|---|---|---|---|
| thick TWP-ICE crop of section 7, liquid, 1024 spp | 45 s | 7.5 s | tracer / behold 1.0002 +- 0.0009 and 0.9998 +- 0.0009 (two seeds), block z rms 1.03 and 0.98; behold 226 s |
| the same, liquid and ice mixed | 59 s | 11.7 s | 0.9999 +- 0.0009; behold 303 s |
| congestus still, 1920 x 963, 1024 spp | 53.6 s | 31.3 s | cloud relative error, median / p90: 0.0552 / 0.0921 before, 0.0555 / 0.0927 after |
| cirrus still, 4096 spp | 31 s | 22.6 s | 0.016 / 0.023 before, 0.0158 / 0.0236 after |

The same configuration timed at different hours of the afternoon varied by
up to 30% (the congestus still at 960 wide and 256 spp: 1.99 to 2.65 s),
on a GPU the lock gave to one job at a time; the comparisons below are each
within one process.

**Events, then a bounded walk.** Congestus still at 480 wide, 512 spp,
seconds against the tracker steps of a round: 1: 2.57, 2: 2.19, 4: 2.04,
8: 2.16, 16: 2.65, 32: 3.04. The film is bit for bit the single loop's at
every value. Two of those give the price of the parts: an event phase about
0.10 ns a lane, a tracker step about 0.026. behold's version of the same
restructure, in Dr.Jit, is slower than its nested loop at every length (its
results.md).

**The sun's roulette.** Congestus at 960 wide, 256 spp, bricks of 4:

| threshold | seconds | shadow collisions a path | summed variance over cloud | median relative error | 1 / (variance x seconds) |
|---|---|---|---|---|---|
| none | 2.92 | 106.1 | 1 | 0.1090 | 1 |
| 0.1 | 2.03 | 32.5 | 1.002 | 0.1091 | 1.44 |
| 0.3 | 1.99 | 26.9 | 1.010 | 0.1094 | 1.45 |
| 1 | 1.80 | 17.8 | 1.096 | 0.1129 | 1.48 |

Cloud sums against the run without it: within 0.0004 +- 0.0004 at every
threshold. On the cirrus still the roulette is worth 1.02 to 1.05 at 0.1 to
0.3 and costs at 1: there are few shadow collisions to save. On the thick
crop the shadow collisions go from 2882 a path to 91. The default is 0.3.
`analytic_checks.py` holds a sunlit render with the roulette (0.3, and 10,
which walks 4% of the shadow collisions) against one without, 16,384 spp
each: sums 1.00001 and 0.99992, per-pixel z rms 1.02 and 1.00.

The guide is the least optical depth toward the sun over a brick's eight
corners. With bricks of 2 it is finer and the shadow collisions fewer (14.3
a path on congestus at 0.3, against 26.9), and the variance is 3% more.

**The tail packed.** The thick crop at 256 spp is 9.4 paths to a lane, and
its last ticket was taken 1.28 s into a render of 4.41 s: the rest was a few
long paths among resting lanes. Packed, 2.62 s. What is left of the tail is
the longest path's own length, a second or so in thick cloud whatever the
image; a still of 2e9 paths does not notice either.

**Indexed phase tables.** With the tables thinned to 30 nodes the congestus
still (960 wide, 256 spp) took 2.05 s against 2.35 to 2.66 s: the search
from a table's two ends was 15 to 25% of a render. The index leaves it a
step or two, and the film is bit for bit the same.

**Tried and taken out: larger cubes where the cloud is thin.** Each brick
named a cube of bricks about itself, and the field's bound over it, chosen
to make a metre of ray cheapest (1 / distance to the cube's face +
a cost x the bound). It did what it was for: tracker steps a path from 211.6
to 195 to 204 on congestus, and from 43.3 to 17.6 on the cirrus. The time
did not follow: congestus 2.65 s to 2.64 to 2.75, cirrus 0.83 s to 0.94.
A render is rounds, each an event phase and a few steps, and these scenes
are short of events to share a round with, not of steps: a cirrus path is
17 steps and still a start, a sea, a shadow ray, a sky and a deposit.

**Brick size**, with the roulette at 0.3: congestus 2.09 / 1.99 / 2.15 s at
2 / 4 / 8 cells; cirrus 0.84 (at 0.1) / 0.82 / 0.77 s; the thick crop 8.2
to 8.7 s at 2 against 9.0 at 4, before the index. 4 stays.

**Against behold at equal noise**, the congestus still, both films a box
(behold's own is a Gaussian of 0.5 px, which shares each sample among
neighbouring pixels and gives a pixel 1 / pi of the variance; a filter
either tracer could have). behold with every lever that helps it
(`peak_by_shadow`, the sun's roulette, the work queue at 16 spp a launch;
its results.md): 326.5 s to a cloud median relative error of 0.055, from
256 spp in 76.7 s at 0.1135. The tracer: 31.3 s at 0.0555, so 31.9 s to
0.055. A factor of 10.2. Per sample the two have the same variance to 7%
(behold scaled to 1024 spp: 0.0568 / 0.0944 median / p90; the tracer
0.0555 / 0.0927).

What a step is made of on the stills (bricks of 4, roulette 0.3): congestus
211.5 a path = 78.8 jumps across empty bricks + 82.1 tentative collisions +
50.6 crossings of occupied bricks; cirrus 44.2 = 22.5 + 2.7 + 19.0.

## 9. A ray march lit by a function of optical depth (`march_fit.py`)

The congestus still at 960 x 482, a black sea (the tally below has no sea
and no light from under the horizon; with the horizon's sky shown below the
horizon instead, the path tracer's clouds are lit from underneath and a
march lit by the tally reads 0.62 of them). Four pictures:
`cases/fit/congestus_march_fit.png`.

The marcher works in the similarity-scaled cloud (extinction x
(1 - albedo g), scattering even in all directions) and emits at each step
the scalar flux there over 4 pi. The flux is the sun's and the sky's, from
the forward tally of the field (`tools/behold_fluence.py` on
`behold-majorants`, cells of 4 voxels, median relative error 1.85% in
cloud), or from that tally's mean at each value of one or two optical
depths (50 bins a variable, weighted by extinction).

| light at each point | variance of the sun's flux over cloudy cells accounted for | the sky's | luminance over cloud pixels, march / path tracer: sum | pixels, 5 / 50 / 95% | rms of the log ratio | correlation |
|---|---|---|---|---|---|---|
| the tally | (all) | (all) | 1.006 | 0.71 / 1.01 / 1.35 | 0.186 | 0.899 |
| f(depth to sun), g(depth straight up) | 0.42 | 0.42 | 1.342 | 0.83 / 1.30 / 2.43 | 0.340 | 0.681 |
| f(depth to sun, depth straight down), g(depth up, depth down) | 0.77 | 0.82 | 0.931 | 0.58 / 0.94 / 1.38 | 0.260 | 0.817 |

With the right light at each point a march gives the path tracer's
picture: its brightness to 1% and its shading, with a pixel scatter of 19%
that includes the path tracer's own noise (about 5%) and the tally's 40 m
cells. Knowing only the depth toward the sun, the cloud comes out flat and
a third too bright: cells at one depth from the sun are far darker near a
cloud's underside, where light leaves, than in its middle, where it is
held, and the function gives both the middle's value. The depth straight
down tells them apart.

Not shown by this: the fits were made on the scene they light, and are
tables of means, so they are the best any function of those variables
could do here and say nothing yet of another cloud or another sun
(tallies of DYCOMS and the stratified cirrus exist; `--fit-from`). The
marcher is this script's, not witness's.

## 10. The tiled field and the sea's waves (2026-12-01; `periodic_check.py`, `hero.py`)

**Tiled.** `PathTracer(periodic=True)` repeats the field without end along
x and y (the top of `pathtrace.wgsl`). Against an open tracer given 7 x 7
copies of a 48 x 40 x 32 field in one box, viewed steeply from above, with
bricks of 1, 4 and 8 cells: the furnace is exactly 1; absorption and a
sunlit cloud of albedo 0.99 (with the sun's roulette and without) agree in
sum to 0.9999 to 1.0007, per-pixel z rms 0.985 to 1.023; no read above its
majorant. A first version wrapped a brick's place with the integer
remainder, which is wrong for negative places on this backend: every ray
crossing x = 0 downward read the wrong brick's bound. The check found it
(millions of reads above their majorant, and a 0.05% excess); the wrap is
now a floor in floats.

**The sea's waves.** `render(sea_slope_variance=...)`: the march's wave
tile for the mean normal of a ray's footprint, a Beckmann distribution of
facets for the slopes below it, Fresnel reflection off each, and the matte
term for what comes back out of the water. Under a uniform sky of radiance
1 with no sun and no cloud, at a total mean square slope of 0.0289 (Cox and
Munk at 5 m/s), the sea's radiance looking down at 80, 45, 20, 10, 5 and 2
degrees below level: 0.0244, 0.0297, 0.121, 0.277, 0.361, 0.426. A flat
sea's Fresnel reflectance plus the water's own (0.0044) is 0.0244, 0.0265,
0.145, 0.402, 0.646, 0.845: the same looking down, and less toward the
horizon, where facets hide one another.

**The STEAM paper's opening view** (`hero.py`): the parent grid of
`small_c002_s0100.nc` (2048 x 1024 x 386 cells of 10 m), tiled, the camera
12.5 m over the sea, the sun at azimuth 126.9, elevation 53.1 (measured off
the paper's picture: the script that made it has the camera and another
sun). 16,384 spp: 960 x 720 in 269 s, 1280 x 720 in 396 s; 42 and 48
scatterings a path; cloud relative error (median) 0.018 and 0.019. No haze
between the camera and the cloud, and no nest.

## Regenerating

    uv run python benchmarking/2026-11-28-full-monte-carlo/analytic_checks.py
    cd ../cloudyview-census && uv run --extra behold python \
        ../cloudyview/benchmarking/2026-11-28-full-monte-carlo/behold_reference.py \
        --field data/TWPICE_subvolume_128x128_5km.nc --view below --out CASE
    uv run python benchmarking/2026-11-28-full-monte-carlo/compare.py CASE

The cases, references and stills are under `cases/`, not in git.
