# The ice's share, one value per 2 x 2 x 2 voxels

Until 2026-12-17 the share of the extinction that is ice was stored per
voxel, one byte each, half as many bytes as the field. It is now stored per
2 x 2 x 2 block (`cloudyview/ice_share.py`): the block's ice extinction over
its whole extinction, and in a block with no cloud the mean of its nearest
neighbours that have some. This is what that does to the picture and to the
bytes.

## What changes is the edges, not the resolution

The march reads the share linearly between its values. Per voxel, the clear
voxels held 0, so a sample at the edge of a cloud of pure ice read a mixture
of the ice's share and nothing's, and was drawn as part liquid. Filling the
empty blocks mends that. `ice_blocks.py` marches the same field and the same
light with three shares to tell the two changes apart: per voxel as before,
per voxel with the empty voxels filled, and per block. Luminance on pixels
with a cloud optical depth over 1; 640 wide, 2^27 photons, black floor.

utah-convection-coarse (512 x 512 x 118, 63 % of cloudy voxels of both
phases):

| view | filled / before | > 2 % off | block / filled | > 2 % off | 99th percentile |
|---|---|---|---|---|---|
| opening | 0.9973 | 1.3 % | 1.0000 | 0 | 0.1 % |
| under | 1.0026 | 3.8 % | 0.9999 | 0 | 0.2 % |
| dn30a0 | 1.0038 | 7.5 % | 1.0000 | 0 | 0.1 % |
| dn30a180 | 1.0032 | 5.7 % | 0.9999 | 0 | 0.1 % |

stratified (1024 x 1024 x 300, 99.98 % of cloudy voxels pure ice):

| view | filled / before | > 2 % off | block / filled | > 2 % off |
|---|---|---|---|---|
| opening | 0.9971 | 0.15 % | 1.0000 | 0 |
| under | 1.0022 | 0.10 % | 1.0000 | 0 |
| dn30a0 | 0.9922 | 4.2 % | 1.0000 | 0 |
| dn30a180 | 1.0022 | 0 | 1.0000 | 0 |

So halving the resolution costs nothing that shows in either demo, and the
whole of the change is the edges' mend.

utah-convection itself (2048 x 2048 x 495) was run without the filled
share, so the two changes are not told apart there, only their sum, which is
smaller than on the coarse demo:

| view | block / before, the light the same | > 2 % off | and the light's ice per block too | > 2 % off |
|---|---|---|---|---|
| opening | 0.9980 | 0.22 % | 0.9973 | 0.46 % |
| under | 1.0002 | 0.02 % | 0.9994 | 1.5 % |
| dn30a0 | 1.0025 | 2.2 % | 1.0026 | 3.8 % |
| dn30a180 | 0.9999 | 0.01 % | 1.0001 | 0.02 % |

The path tracer, which reads the share through the same shader, agrees in
the mean: block over voxel 0.989 to 1.002 on stratified, 0.992 to 1.003 on
utah-convection-coarse and 0.997 to 1.002 on utah-convection, its own seeds
0.9994 to 1.0004 apart. Its share of pixels more than 2 % off says nothing
here: at 1024 samples two seeds of the same scene put 73 to 89 % of the
pixels that far apart. It was not run with the filled share.

## The light

A light baked with the share per block against one baked with it per voxel,
marched through the same field, over cloud pixels:

| demo | coarse / full | > 2 % off | two seeds of one bake | > 2 % off |
|---|---|---|---|---|
| stratified | 0.9989 to 0.9996 | 0 | 1.0004 to 1.0014 | 0 to 1.0 % |
| utah-convection-coarse | 0.9977 to 1.0020 | 0 to 0.2 % | 0.9994 to 1.0000 | 0 to 1.0 % |
| utah-convection | 0.9992 to 1.0001 | 0 to 1.5 % | 0.9985 to 1.0004 | 4.9 to 19 % |

On utah-convection the light's change is within the bake's noise; on the
smaller two it is up to 0.23 % in the mean, somewhat more than the noise. A
lighting has to be made again all the same, because its file names the ice
file it was made with (size and CRC-32) and the app refuses it beside
another.

## Bytes

| demo | on the card, MiB | now | download, MB | now |
|---|---|---|---|---|
| utah-convection | 1980 | 248 | 94.1 | 19.4 |
| congestus | 1540 | 193 | 1.8 | 0.3 |
| stratified | 300 | 38 | 5.6 | 0.9 |
| twpice | 206 | 26 | 9.6 | 1.6 |

## Memory of this script

On 12-17 it was killed at 85 GB on utah-convection: the filled share put
float64 block sums on the field's own grid. That share is now asked for with
`--filled` and is for small fields. Loading utah-convection and making the
other two peaks at 35 GB, and the whole run at 12.3 GB on the card.
