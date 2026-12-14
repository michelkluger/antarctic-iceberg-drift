"""Point forecasts from an SFI cloud: the geometric median (RUN_gm), and the SFI cloud moved onto the trees' point
(RUN_tp: every start; RUN_tpm: moving bergs only, stuck ones keep the median). Writes detail files for eval_blocks.py.
Usage: point_swap.py OUT_DIR WIN RUN [TREES_RUN]   (names after detail_x_{WIN}_)"""
import sys
import numpy as np
SRC, WIN, RUN = sys.argv[1:4]; TR = sys.argv[4] if len(sys.argv) > 4 else None
def gmed(c, it=40):                            # Weiszfeld, all forecasts at once: c (N, n, 2) -> (N, 2)
    m = np.median(c, 1)
    for _ in range(it):
        d = np.maximum(np.hypot(*(c - m[:, None]).transpose(2, 0, 1)), 1e-6)
        m = (c / d[..., None]).sum(1) / (1 / d).sum(1)[:, None]
    return m
assert np.allclose(gmed(np.array([[[0, 0], [2, 0], [0, 2], [2, 2], [1, 1]]], float)), [[1, 1]])
z = dict(np.load(f"{SRC}/detail_x_{WIN}_{RUN}.npz", allow_pickle=True)); cl, xe = z["cl"].astype(float), z["xe"].astype(float)
def save(tag, mu, c):
    r = xe - mu; Xc = c - c.mean(1, keepdims=True)
    C = np.einsum("nki,nkj->nij", Xc, Xc) / (c.shape[1] - 1) + 1e-6 * np.eye(2)
    out = dict(z, err=np.hypot(*r.T), mu=mu, cl=c.astype(np.float32), d2=np.einsum("ni,nij,nj->n", r, np.linalg.inv(C), r))
    np.savez(f"{SRC}/detail_x_{WIN}_{RUN}_{tag}.npz", **out)
    gp = z["gpast"].astype(bool); e = out["err"]
    print(f"{WIN} {RUN}_{tag}: median all {np.median(e):.1f} moving {np.median(e[~gp]):.1f} stuck {np.median(e[gp]):.1f} km", flush=True)
gm = gmed(cl); save("gm", gm, cl)
if TR:
    t = np.load(f"{SRC}/detail_x_{WIN}_{TR}.npz", allow_pickle=True)
    assert np.allclose(t["xe"], xe) and np.allclose(t["x0"], z["x0"]), "trees: different forecast set"
    P = t["mu"].astype(float); save("tp", P, cl - gm[:, None] + P[:, None])
    gp = z["gpast"].astype(bool); Pm = np.where(gp[:, None], gm, P)
    save("tpm", Pm, cl - gm[:, None] + Pm[:, None])
