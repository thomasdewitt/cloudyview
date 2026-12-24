"""The share of each picture that is pure white."""
import sys
import numpy as np
from PIL import Image
for f in sys.argv[1:]:
    a = np.asarray(Image.open(f).convert("RGB")) / 255.0
    w = (a >= 0.996).all(-1)
    print(f.split("/")[-1].ljust(30), "mean", a.mean((0, 1)).round(3), "pure white %.2f%%" % (100 * w.mean()))
