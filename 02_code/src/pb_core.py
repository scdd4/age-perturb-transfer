# ProB — 核心计算模块（由试算附录 check.py 抽取，接口保持兼容）

import numpy as np


def unit(a):
    b = a - a.mean(axis=-1, keepdims=True)
    return b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-14)


def gram(a):
    return a @ a.swapaxes(-1, -2)


def fingerprints(g, template):
    n = g.shape[-1]
    a = np.zeros(n)
    a[template] = 1 / len(template)
    H = np.eye(n) - a[None, :]
    S = H @ g @ H.T
    V = np.sqrt(np.maximum(S.diagonal(axis1=-1, axis2=-2), 1e-20))
    return unit((S / V[..., None, :] / V[..., None])[:, :, template])


def pairing(g):
    n = g.shape[-1]
    f = np.zeros((len(g), n, n, n))
    for i, j in zip(*np.triu_indices(n, 1)):
        anchors = np.delete(np.arange(n), [i, j])
        x = fingerprints(g, anchors)
        f[:, i, j, anchors] = x[:, i] - x[:, j]
        f[:, j, i] = -f[:, i, j]
    return f


def summary(a, b, same=True, reps=1999, rng=7301):
    """二选一匹配准确率：a (nA,n,n) 与 b (nB,n,n) Gram。same=True 只取非对角供体对。"""
    n = a.shape[-1]
    i, j = np.triu_indices(n, 1)
    A = pairing(a)[:, i, j]
    B = pairing(b)
    mask = ~np.eye(len(A), dtype=bool) if same else np.ones((len(A), len(B)), bool)

    def score(p, full=False):
        S = B[:, p[i], p[j]][:, :, p]
        sc = np.einsum('ijk,ljk->ilj', A, S)[mask]
        if full:
            return sc
        return (sc > 0).mean()

    x = score(np.arange(n), True)
    obs = (x > 0).mean()
    out = dict(panel=n, pairs=len(i), average=float(obs),
               bydonor=(x > 0).mean(1).tolist(), wins=int((x > 0).sum()),
               den=int(x.size), ties=int((x == 0).sum()))
    if reps:
        r = np.random.default_rng(rng)
        null = np.array([score(r.permutation(n)) for _ in range(reps)])
        out.update(p=float((1 + sum(null >= obs)) / (1 + reps)),
                   rng=np.quantile(null, [.025, .5, .975]).tolist())
    return out


def part(a, t):
    return a[:, t][:, :, t]


def split(a, b, same=True, reps=9999):
    n = a.shape[-1]
    ix = np.random.default_rng(7301).permutation(n)
    t = ix[:n // 2]
    q = ix[n // 2:]
    x = fingerprints(a, t)[:, q]
    y = fingerprints(b, t)[:, q]
    mask = ~np.eye(len(x), dtype=bool) if same else np.ones((len(x), len(y)), bool)
    M = np.einsum('ijk,mlk->imjl', x, y)[mask]
    true = np.arange(len(q))
    rank = 1 + (M > M[:, true, true][:, :, None]).sum(2)
    rng = np.random.default_rng(7301)
    pred = M.argmax(-1)
    null = (pred[None, :, :] == np.stack([rng.permutation(len(q)) for _ in range(reps)])[:, None, :]).mean((1, 2))
    return dict(top1=float((rank == 1).mean()), top3=float((rank <= 3).mean()),
                n=int(len(q)), hits=int((rank == 1).sum()), den=int(rank.size),
                p=float((1 + np.sum(null >= (rank == 1).mean())) / (reps + 1)))


def spearman_from_scores(v, w):
    """对两个 (D, T) 评分矩阵的每行排名后，跨供体（非同一行）的 Spearman。"""
    x = unit(v.argsort(axis=-1).argsort(axis=-1))
    y = unit(w.argsort(axis=-1).argsort(axis=-1))
    M = x @ y.T
    return M[~np.eye(len(x), dtype=bool)].mean(), M


def age(y, Z1, Z2):
    """主指标：供体内按 S=D·w/||w|| 排名；返回跨供体（不同供体+不同年龄来源）平均、同供体平均、共识。"""
    t = []
    for h in [Z1, Z2]:
        v = y @ (h / np.linalg.norm(h))
        t.append(v.argsort(axis=1).argsort(axis=1))
    X = unit(t[0])
    Y = unit(t[1])
    M = X @ Y.T
    a, b = unit(np.mean(t[0], 0)), unit(np.mean(t[1], 0))
    return dict(cross_donor=float(M[~np.eye(len(X), dtype=bool)].mean()),
                within_donor=float(np.diag(M).mean()),
                rank_consensus=float(a @ b))
