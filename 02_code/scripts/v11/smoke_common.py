import sys, time
sys.path.insert(0, "/home/sine/ProB/02_code/scripts/v11")
import numpy as np
import v11_common as C

t0 = time.time()
sym, z = C.load_axis()
print("axis", len(sym), time.time() - t0)
sig = C.load_signatures(sym)
print("sig keys", {k: (float(np.linalg.norm(sig[k])), int((sig[k] != 0).sum())) for k in C.AGE6})
W0 = C.weights_c0(sig)
W1 = C.weights_c1(sig)
print("W1 row sums", W1.sum(1).round(4))
X, M = C.load_screen()
print("screen shape", X.shape, M["cond_codes"].dtype, np.unique(M["cond_codes"]))
for ci, cn in enumerate(C.CONDS):
    A, tn = C.cond_matrix(X, M, ci)
    S0 = A @ W0.T
    S1 = A @ W1.T
    print(cn, A.shape, tn[:3], "C0", C.metrics_from_scores(S0), "C1", C.metrics_from_scores(S1))
B, mods = C.v2_basis(sym)
print("V2 basis", B.shape, mods[:3])
loco = C.loco_bases(sym)
print("loco", {k: v.shape for k, v in loco["loco"].items()}, loco["indep3"].shape)
a, nr = C.anchor_regulator("Rest")
print("reg anchor", nr)
b609 = C.load_gse179609(sym)
print("gse179609", {k: float(np.linalg.norm(v)) for k, v in b609.items()})
print("total", time.time() - t0)
