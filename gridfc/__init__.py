import os

# OpenMP threads (LightGBM, XGBoost, scikit-learn) sleep instead of spinning while they wait for each other.  On
# a machine whose cores are shared with other work, spinning threads hold cores that the thread everyone waits
# for needs: measured 216 s -> 26 s for the same LightGBM fit.  Waiting policy only: the arithmetic is the same.
# Set before any OpenMP runtime is loaded (every entry point imports this package first).
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
