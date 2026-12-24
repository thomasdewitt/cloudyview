# A nested field in Witness and Behold

2026-12-23, RTX 5080. The asked-for: "I'd like witness and behold to both take
nested fields."

**Is it right?** `tests/renderer/test_nested_light.py`: a fine field alone against
a pair that shows the same cloud, the outer field holding random cloud where the
nest hides it. At 16,384 samples a pixel behold's two pictures differ by their
noise (mean ratio 0.9997 to 1.0011, chi-squared 0.94 to 1.04), open and tiled, on
even and uneven levels. Witness's, with light cells of the same size in metres, are
0.3 to 0.4 % apart in the mean and 0.5 % rms.

**Witness inside a real nest** (`framed.py`): TWP-ICE at a quarter of its
resolution with its middle at full, the middle filling the frame, against behold
of the same, in blocks of 8 x 8 pixels. "Grid" is the spacing of the grid of the
optical depth toward the sun, in voxels of the outer field; "marched" finds that
depth from every point instead.

| Field | Light cells | Grid | From above: mean, rms | From the side: mean, rms |
|---|---|---|---|---|
| fine alone, as shipped | 4 | 2 | 0.981, 0.063 | 0.946, 0.171 |
| nested, as shipped | 4 | 1 | 0.977, 0.080 | 0.949, 0.174 |
| nested | 4 | 2 | 0.951, 0.199 | 0.949, 0.177 |
| nested | 2 | 2 | 0.952, 0.199 | 0.950, 0.166 |
| nested | 1 | 1 | 0.978, 0.078 | 0.951, 0.153 |
| nested | 4 | marched | 0.990, 0.036 | 0.949, 0.177 |
| fine alone | 16 | 2 | 0.978, 0.067 | 0.938, 0.220 |
| fine alone | 16 | 4 | 0.967, 0.103 | 0.938, 0.219 |
| fine alone | 16 | 8 | 0.941, 0.210 | 0.937, 0.221 |
| fine alone | 4 | marched | 0.992, 0.033 | 0.947, 0.171 |

- From above it is the grid that matters and not the light's cells: cells four
  times wider cost the fine field 0.004 of rms, a grid as coarse as the pair's 0.147.
- So Python's witness takes the grid at full resolution where there is a nest and
  it fits (`held.py` `march_of`), where it was at half for every field. In the
  browser a still, High and Medium had it so already; Low has it at half and
  Minimal at half or a quarter, nest or not.
- The grid still has the outer field's voxels. A nest many times finer than 4
  has shadows it does not resolve; marched, they are.

**Glimpse's nested pictures moved.** A brick of the majorant grid wholly inside
the nest is now bounded by the nest alone, not by the outer cloud it hides. Over
`tools/soar_shader_ab.py --scene nested`'s ten views the mean of a picture moves
by at most 0.03 % and its pixels by 0.2 to 1.4 % rms; with that one line put back
they are identical to 6893097. Pictures without a nest, by day and over the city,
are identical with it.
