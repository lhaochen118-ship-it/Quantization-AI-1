"""Synthetic source-conditioned worlds with EXACT conditional mutual information (C0-02 C-T06 reference, C1-01 C-T09..T12).

A world mimics the LLM setting at toy scale:
  * G parameter groups (3 'attention-like' small groups, 3 'MLP-like' large groups; sizes SIZES) each produce one
    discrete representation channel Z_g in {0..K-1} (K = 8 native levels).
  * S = 4 knowledge-source strata (P closed-book, C context-only, X conflict, M multi-hop -- names only; the toy has no
    language). Source s reads a source-specific relevant set R_s of channels: p(y | z, s) depends only on z_{R_s}.
  * Quantizing group g to b bits replaces Z_g by a coarsened, noisy bin index (2^(b-1) bins, flip prob EPS[b]).
    FP = native channel, no noise. Channels are independent given s, so I(Y; Zq | S=s) = I(Y; Zq_{R_s} | S=s) and is
    computed EXACTLY by enumerating z_{R_s} (<= 8^3 states).
Regimes: 'disjoint' (sources rely mostly on different groups: minimax allocation should matter), 'shared' (all sources
read the same groups: null regime where pooled and conditional objectives should agree), 'mixed' (random overlap).
Misspecification knob gamma adds a non-additive pairwise interaction (a linear one-hot probe cannot represent it)."""
from dataclasses import dataclass, field
import itertools

import numpy as np

from .common import rng, entropy

G = 6
K = 8
C = 4
SOURCES = ("P", "C", "X", "M")
SIZES = np.array([1, 1, 1, 3, 3, 3], dtype=float)  # relative parameter counts (attn-like 0-2, mlp-like 3-5)
BITS = (2, 3, 4)
EPS = {2: 0.10, 3: 0.05, 4: 0.02}
BUDGET = 3.0  # size-weighted average bits
REGIMES = ("disjoint", "shared", "mixed")
PROPORTIONS = ((0.25, 0.25, 0.25, 0.25), (0.4, 0.3, 0.2, 0.1), (0.1, 0.2, 0.3, 0.4), (0.55, 0.15, 0.15, 0.15))


@dataclass
class World:
    seed: int
    regime: str
    gamma: float
    class_bias: float
    pi: tuple
    R: list                    # relevant groups per source
    beta: np.ndarray           # dependence strength per source
    pz: np.ndarray             # [S, G, K] channel marginals
    theta: np.ndarray          # [S, G, K, C] additive tables (zero outside R_s)
    psi: np.ndarray            # [S, K, K, C] interaction table on (R_s[0], R_s[1])
    bias: np.ndarray           # [S, C]
    meta: dict = field(default_factory=dict)


def make_world(seed, regime=None, gamma=None, class_bias=None, pi=None):
    r = rng("ccipq-world", seed)
    regime = regime or REGIMES[int(r.integers(len(REGIMES)))]
    gamma = float(gamma if gamma is not None else [0.0, 1.0][int(r.integers(2))])
    class_bias = float(class_bias if class_bias is not None else [0.0, 1.5][int(r.integers(2))])
    pi = tuple(pi if pi is not None else PROPORTIONS[int(r.integers(len(PROPORTIONS)))])
    S = len(SOURCES)
    if regime == "disjoint":
        prim = r.permutation(G)[:S]
        R = []
        for s in range(S):
            rs = [int(prim[s])]
            if r.random() < 0.5:
                rs.append(int(r.choice([g for g in range(G) if g != prim[s]])))
            R.append(sorted(rs))
    elif regime == "shared":
        base = sorted(int(x) for x in r.choice(G, size=2, replace=False))
        R = [list(base) for _ in range(S)]
    else:
        R = [sorted(int(x) for x in r.choice(G, size=int(r.integers(1, 4)), replace=False)) for _ in range(S)]
    beta = np.array([[0.5, 1.0, 2.0, 3.0][int(r.integers(4))] for _ in range(S)])
    pz = r.dirichlet(2.0 * np.ones(K), size=(S, G))
    theta = np.zeros((S, G, K, C))
    zz = (np.arange(K) + 0.5) / K
    for s in range(S):
        for g in R[s]:
            t = np.zeros((K, C))
            for f in (1, 2, 3):
                a = r.normal(0, 1.0 / f, size=C)
                ph = r.uniform(0, 2 * np.pi, size=C)
                t += a[None, :] * np.cos(np.pi * f * zz[:, None] + ph[None, :])
            t = (t - t.mean()) / (t.std() + 1e-12)
            theta[s, g] = t
    psi = r.normal(0, 1, size=(S, K, K, C))
    bias = r.normal(0, 1, size=(S, C)) * class_bias
    return World(seed=int(seed), regime=regime, gamma=gamma, class_bias=class_bias, pi=pi, R=R, beta=beta, pz=pz,
                 theta=theta, psi=psi, bias=bias,
                 meta={"regime": regime, "gamma": gamma, "class_bias": class_bias, "pi": list(pi),
                       "R": [list(x) for x in R], "beta": beta.tolist()})


# --------------------------------------------------------------------------------------------- quantization channel
def n_bins(b):
    return K if b is None else 2 ** (b - 1)


def transition(b):
    """K x n_bins(b) channel matrix T[z, q] = P(Zq = q | Z = z). b=None -> identity (FP)."""
    if b is None:
        return np.eye(K)
    nb = n_bins(b)
    w = K // nb
    T = np.zeros((K, nb))
    e = EPS[b]
    for z in range(K):
        q = z // w
        T[z, q] += 1 - e
        for d in (-1, 1):  # +-1 shift, reflected at the edges
            qq = q + d
            if qq < 0 or qq >= nb:
                qq = q - d
            T[z, qq] += e / 2
    return T


def dequant_level(b):
    """Representative native level for each bin (used by the fixed-readout 'teacher-student' proxies)."""
    if b is None:
        return np.arange(K)
    nb = n_bins(b)
    w = K // nb
    return np.arange(nb) * w + w // 2


# --------------------------------------------------------------------------------------------- exact quantities
def logits_R(world, s):
    """logits[z_{R_s}..., y] over the full grid of relevant channels."""
    Rs = world.R[s]
    shape = [K] * len(Rs) + [C]
    L = np.zeros(shape)
    for i, g in enumerate(Rs):
        L = L + world.beta[s] * world.theta[s, g].reshape([K if j == i else 1 for j in range(len(Rs))] + [C])
    if len(Rs) >= 2 and world.gamma > 0:
        shp = [K, K] + [1] * (len(Rs) - 2) + [C]
        L = L + world.gamma * world.beta[s] * world.psi[s].reshape(shp)
    L = L + world.bias[s].reshape([1] * len(Rs) + [C])
    return L


def posterior_R(world, s):
    L = logits_R(world, s)
    L = L - L.max(-1, keepdims=True)
    P = np.exp(L)
    return P / P.sum(-1, keepdims=True)


def joint_R(world, s):
    """p(z_R, y | s) on the grid."""
    Rs = world.R[s]
    pzr = np.ones([K] * len(Rs))
    for i, g in enumerate(Rs):
        pzr = pzr * world.pz[s, g].reshape([K if j == i else 1 for j in range(len(Rs))])
    return pzr[..., None] * posterior_R(world, s)


def exact_info(world, s, alloc=None):
    """Exact I(Y; Zq | S=s) in nats for allocation `alloc` (tuple of bits per group, or None = FP)."""
    J = joint_R(world, s)
    for i, g in enumerate(world.R[s]):
        b = None if alloc is None else alloc[g]
        T = transition(b)
        J = np.moveaxis(np.tensordot(J, T, axes=([i], [0])), -1, i)
    py = J.reshape(-1, C).sum(0)
    pq = J.sum(-1)
    hy = entropy(py)
    with np.errstate(divide="ignore", invalid="ignore"):
        cond = np.where(J > 0, -J * np.log(J / pq[..., None]), 0.0).sum()
    return float(hy - cond)


def exact_hy(world, s):
    return float(entropy(joint_R(world, s).reshape(-1, C).sum(0)))


def exact_fixed_readout_kl(world, s, alloc):
    """E KL(p(y|z) || p(y|z~(zq))) where z~ = representative level of the quantized bin: a 'teacher-student' fidelity
    quantity (readout NOT refit). Exact by enumeration over (z_R, zq_R)."""
    Rs = world.R[s]
    P = posterior_R(world, s)
    pzr = joint_R(world, s).sum(-1)
    tot = 0.0
    grids = [range(K)] * len(Rs)
    Ts = [transition(alloc[g]) for g in Rs]
    dq = [dequant_level(alloc[g]) for g in Rs]
    for z in itertools.product(*grids):
        pt = P[z]
        for q in itertools.product(*[range(T.shape[1]) for T in Ts]):
            w = pzr[z] * np.prod([Ts[i][z[i], q[i]] for i in range(len(Rs))])
            if w <= 0:
                continue
            ps = P[tuple(int(dq[i][q[i]]) for i in range(len(Rs)))]
            tot += w * float(np.sum(pt * (np.log(pt) - np.log(ps))))
    return tot


# --------------------------------------------------------------------------------------------- sampling
def sample(world, s, n, tag):
    """n iid samples for source s: z [n, G] native levels, y [n]."""
    r = rng("ccipq-sample", world.seed, s, n, tag)
    z = np.stack([r.choice(K, size=n, p=world.pz[s, g]) for g in range(G)], axis=1)
    P = posterior_R(world, s)
    py = P[tuple(z[:, g] for g in world.R[s])]
    u = r.random(n)[:, None]
    y = (u > np.cumsum(py, axis=1)).sum(1)
    y = np.minimum(y, C - 1)
    return z, y


def quantize_obs(world, z, alloc, tag):
    """Apply the stochastic quantization channel per group. Returns bin indices [n, G] (FP -> z itself)."""
    if alloc is None:
        return z.copy()
    r = rng("ccipq-qnoise", world.seed, tuple(alloc), tag)
    out = np.empty_like(z)
    for g in range(G):
        T = transition(alloc[g])
        cdf = np.cumsum(T[z[:, g]], axis=1)
        u = r.random(len(z))[:, None]
        out[:, g] = np.minimum((u > cdf).sum(1), T.shape[1] - 1)
    return out


# --------------------------------------------------------------------------------------------- allocations
def avg_bits(alloc):
    return float(np.dot(SIZES, alloc) / SIZES.sum())


def feasible_allocs(budget=BUDGET):
    return [a for a in itertools.product(BITS, repeat=G) if avg_bits(a) <= budget + 1e-9]


def rank_allocs(world_seed, n=16):
    """Deterministic per-world sample of n feasible allocations (always includes uniform-3)."""
    fe = feasible_allocs()
    r = rng("ccipq-allocs", world_seed)
    idx = r.choice(len(fe), size=n - 1, replace=False)
    out = [(3,) * G] + [fe[i] for i in idx if fe[i] != (3,) * G]
    return out[:n] if len(out) >= n else out + [fe[i] for i in r.choice(len(fe), size=n - len(out), replace=False)]


def single_perturbations(base=(3,) * G):
    out = []
    for g in range(G):
        for b in BITS:
            if b != base[g]:
                a = list(base)
                a[g] = b
                out.append(tuple(a))
    return out
