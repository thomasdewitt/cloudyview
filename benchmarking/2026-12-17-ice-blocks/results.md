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

Not yet measured on utah-convection itself (2048 x 2048 x 495): the run on
12-18 found the card shared and stopped for want of its memory.

The path tracer, which reads the share through the same shader, agrees in
the mean: block over voxel 0.989 to 1.002 on stratified and 0.992 to 1.003
on utah-convection-coarse, its own seeds 0.9994 to 1.0004 apart. Its share
of pixels more than 2 % off says nothing here: at 1024 samples two seeds of
the same scene put 75 to 87 % of the pixels that far apart. It was not run
with the filled share.

## The light

A light baked with the share per block against one baked with it per voxel,
marched through the same field: 0.9989 to 0.9996 on stratified and 0.9977 to
1.0020 on utah-convection-coarse, no more than 0.2 % of cloud pixels more
than 2 % off. Two seeds of one bake are 0.9994 to 1.0014 apart. So the light
moves by 0.2 % at most, a little more than the bake's noise. A lighting has
to be made again all the same, because its file names the ice file it was
made with (size and CRC-32) and the app refuses it beside another.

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
other two peaks at 35 GB.
