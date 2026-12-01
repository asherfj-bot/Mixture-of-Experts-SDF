"""Anchor selection: random, FPS, spectral clustering, k-DPP.

Every method returns indices into the candidate pool (points y_i with unit
normals nu_i). The two eigen-based methods use symmetric matrices:

spectral: kNN affinity W_ik = exp(-|y_i-y_k|^2 / s^2) * max(nu_i.nu_k, 0),
          symmetrised W <- (W + W^T)/2, normalised Laplacian
          L = I - D^-1/2 W D^-1/2, K smallest eigenvectors, k-means into K
          clusters, anchor = cluster point nearest the cluster's 3D centroid.
k-DPP:    PSD kernel L_ik = exp(-|y_i-y_k|^2 / (2 s^2)) * (1 + nu_i.nu_k)/2 on a
          random subsample of the pool; exact k-DPP sampling from the
          eigendecomposition L = sum_n lambda_n v_n v_n^T (Kulesza & Taskar).
"""
import numpy as np
from scipy import sparse
from scipy.cluster.vq import kmeans2
from scipy.sparse.linalg import eigsh
from scipy.spatial import cKDTree


def fps(points, k, rng):
    idx = np.empty(k, dtype=np.int64)
    dmin = np.full(len(points), np.inf)
    nxt = int(rng.integers(len(points)))
    for i in range(k):
        idx[i] = nxt
        dmin = np.minimum(dmin, ((points - points[nxt]) ** 2).sum(1))
        dmin[idx[: i + 1]] = -np.inf
        nxt = int(np.argmax(dmin))
    return idx


def covering_radius(points, idx):
    return float(cKDTree(points[idx]).query(points)[0].max())


def spectral(points, normals, k, rng, n_neigh=12):
    tree = cKDTree(points)
    dist, nb = tree.query(points, k=n_neigh + 1)
    dist, nb = dist[:, 1:], nb[:, 1:]
    s2 = np.median(dist) ** 2 * 4
    rows = np.repeat(np.arange(len(points)), n_neigh)
    # ((1 + nu.nu)/2)^2: 1 for same orientation, 0.25 at a 90-degree edge, 0 only for opposite
    # normals; keeps the graph connected (a disconnected graph stalls the eigen-solver).
    w = np.exp(-dist.ravel() ** 2 / s2) * ((1 + (normals[rows] * normals[nb.ravel()]).sum(1)) / 2) ** 2
    W = sparse.csr_matrix((w, (rows, nb.ravel())), shape=(len(points),) * 2)
    W = 0.5 * (W + W.T)                                   # the "mirror" step
    deg = np.asarray(W.sum(1)).ravel() + 1e-12
    Dm = sparse.diags(1 / np.sqrt(deg))
    S = Dm @ W @ Dm                                       # I - L; largest of S = smallest of L
    _, vecs = eigsh(S, k=k, which="LA", v0=rng.standard_normal(len(points)), tol=1e-4, maxiter=5000)
    emb = vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12)
    _, labels = kmeans2(emb, k, minit="++", seed=rng, iter=50)
    out = []
    for c in range(k):
        members = np.flatnonzero(labels == c)
        if len(members) == 0:
            continue
        centroid = points[members].mean(0)
        out.append(members[np.argmin(((points[members] - centroid) ** 2).sum(1))])
    out = np.array(out, dtype=np.int64)
    if len(out) < k:  # empty clusters: top up with FPS-style farthest points
        dmin = cKDTree(points[out]).query(points)[0]
        dmin[out] = -1
        out = np.concatenate([out, np.argsort(-dmin)[: k - len(out)]])
    return out


def _elementary(lams, k):
    E = np.zeros((k + 1, len(lams) + 1))
    E[0, :] = 1
    for l in range(1, k + 1):
        for n in range(1, len(lams) + 1):
            E[l, n] = E[l, n - 1] + lams[n - 1] * E[l - 1, n - 1]
    return E


def kdpp(points, normals, k, rng, subsample=2048, scale=None):
    sub = rng.choice(len(points), size=min(subsample, len(points)), replace=False)
    y, nu = points[sub], normals[sub]
    if scale is None:
        scale = covering_radius(points, fps(points, k, rng))
    d2 = ((y[:, None] - y[None]) ** 2).sum(-1)
    L = np.exp(-d2 / (2 * scale ** 2)) * (1 + nu @ nu.T) / 2
    lams, V = np.linalg.eigh(L)
    lams = np.clip(lams, 0, None)
    lams = lams / lams.max() * 50  # rescaling L does not change the k-DPP; avoids overflow
    E = _elementary(lams, k)
    chosen, l = [], k
    for n in range(len(lams), 0, -1):          # pick k eigenvectors
        if l == 0:
            break
        if rng.random() < lams[n - 1] * E[l - 1, n - 1] / E[l, n]:
            chosen.append(n - 1)
            l -= 1
    Vs = V[:, chosen]
    picked = []
    for _ in range(k):                          # sequential projection sampling
        prob = (Vs ** 2).sum(1)
        i = int(rng.choice(len(prob), p=prob / prob.sum()))
        picked.append(i)
        j = np.argmax(np.abs(Vs[i]))
        vj = Vs[:, j].copy()
        Vs = np.delete(Vs, j, axis=1)
        Vs = Vs - np.outer(vj, Vs[i] / vj[i])
        if Vs.shape[1]:
            Vs, _ = np.linalg.qr(Vs)
    return sub[np.array(picked)]


def select(points, normals, k, method, seed=2026):
    rng = np.random.default_rng(seed)
    if method == "random":
        return rng.choice(len(points), size=k, replace=False)
    if method == "fps":
        return fps(points, k, rng)
    if method == "spectral":
        return spectral(points, normals, k, rng)
    if method == "kdpp":
        return kdpp(points, normals, k, rng)
    raise ValueError(method)
