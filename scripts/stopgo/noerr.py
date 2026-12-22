"""Run experiments.py without SFI's coefficient error bars (hours for 2,000 terms; the coefficients do not depend on them). Error bars from this run are meaningless."""
import runpy, sys, numpy as np
from SFI.inference import _uli_model_free as U
def skip(data, basis, A_inv, Lam, state, **k):
    p = np.asarray(state["G"]).shape[0]
    return np.eye(p), U.identification(np.ones(p), np.ones(p) * 1e-9)
U.longrun_covariance = skip
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
