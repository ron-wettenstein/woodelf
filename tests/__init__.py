import os

# One thread per test process: pytest-xdist already runs one process per core, and without this
# every process's OpenMP (HistGradientBoosting, xgboost) and BLAS pools start a thread per core.
# setdefault keeps a value given on the command line.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")
