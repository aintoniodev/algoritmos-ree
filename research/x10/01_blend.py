"""Is there anything left in the blend?  No refits: only the candidates' cached walk-forward forecasts.
uv run python research/x10/01_blend.py"""

import numpy as np

from gridfc.dataset import load_dataset
from lab import POOL, frame, nested_blend, report

ds, ref = load_dataset(), frame()
print(report("committed pool (reproduction)", nested_blend(POOL, ds), ref))
print(report("weights per 4 day-parts", nested_blend(POOL, ds, groups=lambda h: np.digitize(h, [7, 11, 17, 21])), ref))
print(report("weights per 4-hour block", nested_blend(POOL, ds, groups=lambda h: h // 4), ref))
print(report("weights per hour", nested_blend(POOL, ds, groups=lambda h: h), ref))
for extra in (["ridge_v2"], ["best"], ["gbm_members", "gbm_blocks"], ["ridge_reg", "adapt_reg_b"], ["ridge_h16_hl365"]):
    print(report("pool + " + ", ".join(extra), nested_blend(POOL + extra, ds), ref))
