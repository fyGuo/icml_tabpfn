"""Prior C: random conditional densities f0(y | s) on y in [0, 1], s in [0, 1]^d (PyTorch).

    raw(s, y) = sum_{j=1}^J c_j(s) * sqrt(2) cos(pi j y)
    g(s, y)   = G * tanh(raw(s, y) / G)                       (so |g| < G)
    f0(y | s) = exp{g(s, y)} / Z(s),   Z(s) = int_0^1 exp{g(s, t)} dt

    c_j(s) = amp_j * m_j(s),   amp_j = rho * j^(-gamma) / sqrt(sum_l l^(-2 gamma)),

and m_1, ..., m_J are independent random wavelet series in s (Step 1 of doc/prior_C.pdf),
following Liu, Mukherjee, Newey & Robins (arXiv 1705.07577, App. E.1):

    m~(s) = sum_l 2^(-j0(beta+d/2)) eps_l phi_{j0,l}(s)
          + sum_{j=j0}^{jmax} sum_{e != 0} sum_l 2^(-j(beta+d/2)) eps_{j,e,l} psi^e_{j,l}(s),
    eps iid Rademacher (+-1),   m = (m~ - mean m~) / sd m~   (over s ~ U[0,1]^d),

with periodised tensor-product Daubechies db6 wavelets on [0,1]^d (tables from PyWavelets).
Every coefficient at level j has size exactly 2^(-j(beta+d/2)): the Besov B^beta_{inf,inf}
norm is fixed. That is Holder-beta for non-integer beta < 2.19 (the regularity of db6) and
Holder-Zygmund for integer beta. Mean and sd follow exactly from the coefficients.

Two entry points:
    PriorC(d, beta, ...).draw(T, generator)   T random tasks at once, on any device (for
                                              pretraining; float32 on the GPU)
    DensityTask(d, beta, rep)                 one seeded task, NumPy in and out, float64 on
                                              the CPU (for the notes and for evaluation)

Targets (density, mean, bin probabilities) are computed on a 6401-point y grid; samples by
rejection from U[0, 1]. The random signs of DensityTask depend on (d, rep) only, so tasks
are paired across beta.
"""
import itertools

import numpy as np
import pywt
import torch

M_GRID = 6401   # 6400 intervals: divisible by K = 2, 4, 5, 8, 10, 16, 20, 25, 32, 50, 64, 100, ...
YGRID = np.linspace(0.0, 1.0, M_GRID)

# Levels of the wavelet series. Coarsest level j0: 2^((j0+1)d) = 8 or 16 coarse coefficients.
# Finest level jmax: 2^(jmax d) = 4096 finest cells.
J0 = {1: 2, 2: 1, 3: 0, 4: 0}
JMAX = {1: 12, 2: 6, 3: 4, 4: 3}
WAVELET = "db6"
DENSE_MAX = 64      # levels with 2^j <= 64 shifts: dense basis matrices and matmul; finer: gather
ROWS = 2 ** 15      # rows (tasks x points) per chunk


class Wavelet1D:
    """Periodised phi_{j,l} and psi_{j,l} on [0, 1), l = 0..2^j-1, by linear interpolation in
    the PyWavelets tables of phi and psi (support [0, S], step 2^-L)."""

    def __init__(self, name=WAVELET, L=16):
        phi, psi, x = pywt.Wavelet(name).wavefun(level=L)
        self.S = int(round(x[-1]))
        self.res = 2 ** L
        self.tab64 = torch.tensor(np.stack([phi, psi]))
        self.tabs = {}

    def _tab(self, like):
        key = (like.device, like.dtype)
        if key not in self.tabs:
            self.tabs[key] = self.tab64.to(device=like.device, dtype=like.dtype)
        return self.tabs[key]

    def level(self, x, j):
        """x: tensor (...) in [0, 1). Returns idx (..., S) and values (2, ..., S) (phi, psi):
        phi^per_{j,l}(x) = sum_t values[0, ..., t] 1{idx[..., t] = l}; repeated l add up."""
        Nj = 2 ** j
        u = torch.remainder(x, 1.0) * Nj
        fl = torch.floor(u)
        t = torch.arange(self.S, device=x.device)
        arg = (u - fl).unsqueeze(-1) + t.to(x.dtype)                 # in [0, S)
        idx = torch.remainder(fl.long().unsqueeze(-1) - t, Nj)
        tab = self._tab(x)
        pos = arg * self.res
        k = pos.long().clamp(max=tab.shape[1] - 2)
        w = pos - k.to(x.dtype)
        vals = tab[:, k] * (1 - w) + tab[:, k + 1] * w
        return idx, vals * 2 ** (j / 2)

    def dense(self, x, j):
        """(2, ..., 2^j): phi^per_{j,l}(x) and psi^per_{j,l}(x) for every shift l."""
        idx, vals = self.level(x, j)
        out = vals.new_zeros(vals.shape[:-1] + (2 ** j,))
        return out.scatter_add_(-1, idx.expand_as(vals), vals)


_WAVELETS = {}


def wavelet(name=WAVELET):
    if name not in _WAVELETS:
        _WAVELETS[name] = Wavelet1D(name)
    return _WAVELETS[name]


class PriorC:
    """The prior for fixed (d, beta, J, gamma, rho, G, levels). draw(T) gives T tasks."""

    def __init__(self, d, beta, J=8, gamma=1.5, rho=0.8, G=1.5, j0=None, jmax=None,
                 wavelet_name=WAVELET, device="cpu", dtype=torch.float64):
        if d not in J0:
            raise ValueError(f"d = {d} not supported (levels defined for d <= 4)")
        self.d, self.beta, self.J, self.gamma, self.rho, self.G = d, beta, J, gamma, rho, G
        self.j0 = J0[d] if j0 is None else j0
        self.jmax = JMAX[d] if jmax is None else jmax
        self.device, self.dtype = torch.device(device), dtype
        self.W = wavelet(wavelet_name)
        jj = np.arange(1, J + 1)
        self.amp = rho * jj ** (-gamma) / np.sqrt(np.sum(jj ** (-2.0 * gamma)))
        # (j, e) for every term: e in {0,1}^d, 0 = phi and 1 = psi in that coordinate
        self.terms = []
        for j in range(self.j0, self.jmax + 1):
            types = [e for e in itertools.product((0, 1), repeat=d) if any(e)]
            if j == self.j0:
                types = [(0,) * d] + types
            self.terms += [(j, e) for e in types]

    def draw(self, T, generator=None):
        """T tasks with independent random signs, drawn on self.device."""
        signs = []
        for j, e in self.terms:
            shape = (T,) + (2 ** j,) * self.d + (self.J,)
            b = torch.randint(0, 2, shape, generator=generator, device=self.device)
            signs.append(2 * b.to(self.dtype) - 1)
        return self.from_signs(signs)

    def from_signs(self, signs):
        """Tasks from given signs, one tensor (T, 2^j, ..., 2^j, J) per term."""
        d, J = self.d, self.J
        T = signs[0].shape[0]
        sumsq = torch.zeros(T, J, device=self.device, dtype=self.dtype)
        mean = torch.zeros_like(sumsq)
        coefs = []
        for (j, e), eps in zip(self.terms, signs):
            C = 2.0 ** (-j * (self.beta + d / 2)) * eps.to(self.device, self.dtype)
            flat = C.reshape(T, -1, J)
            sumsq += (flat ** 2).sum(1)
            if not any(e):                                  # int phi^per_{j0,l} = 2^(-j0 d/2)
                mean += 2.0 ** (-j * d / 2) * flat.sum(1)
            coefs.append(C)
        sd = torch.sqrt(sumsq - mean ** 2)                  # exact: the basis is orthonormal
        scale = torch.as_tensor(self.amp, device=self.device, dtype=self.dtype) / sd   # (T, J)
        coefs = [C * scale.reshape((T,) + (1,) * d + (J,)) for C in coefs]
        # Group by level. Coarse levels (2^j <= DENSE_MAX): one tensor (T, 2Nj, ..., 2Nj, J)
        # whose axis i runs over (phi shifts, psi shifts), so a level is one contraction.
        # Fine levels: the list of (e, C), evaluated by gathering the active shifts.
        levels = {}
        for (j, e), C in zip(self.terms, coefs):
            levels.setdefault(j, []).append((e, C))
        out = []
        for j, terms in levels.items():
            Nj = 2 ** j
            if Nj <= DENSE_MAX:
                M = torch.zeros((T,) + (2 * Nj,) * d + (J,), device=self.device, dtype=self.dtype)
                for e, C in terms:
                    M[(slice(None),) + tuple(slice(b * Nj, (b + 1) * Nj) for b in e)] = C
                out.append((j, "dense", M))
            else:
                out.append((j, "sparse", terms))
        return Tasks(self, out, scale * mean)


class Tasks:
    """T tasks of prior C. Points S have shape (T, n, d); outputs are (T, n, ...)."""

    def __init__(self, prior, levels, offset):
        self.p, self.levels, self.offset = prior, levels, offset
        self.T, self.J, self.d, self.G = offset.shape[0], prior.J, prior.d, prior.G
        self.amp = prior.amp

    # --- the density ----------------------------------------------------------------
    def coef(self, S):
        """c_j(s): (T, n, d) -> (T, n, J)."""
        T, n, d, J = self.T, S.shape[1], self.d, self.J
        W = self.p.W
        out = []
        m = max(1, ROWS // T)
        for a in range(0, n, m):
            X = S[:, a:a + m]
            r = X.shape[1]
            acc = -self.offset.unsqueeze(1).expand(T, r, J).clone()
            for j, kind, data in self.levels:
                Nj = 2 ** j
                if kind == "dense":                         # contract one axis at a time
                    B = [W.dense(X[..., i], j).permute(1, 2, 0, 3).reshape(T * r, 1, 2 * Nj)
                         for i in range(d)]                 # (phi row, psi row) per point
                    Y = torch.bmm(B[0].reshape(T, r, 2 * Nj), data.reshape(T, 2 * Nj, -1))
                    for i in range(1, d):
                        Y = torch.bmm(B[i], Y.reshape(T * r, 2 * Nj, -1))
                    acc += Y.reshape(T, r, J)
                else:                                       # gather the W.S active shifts
                    L = [W.level(X[..., i], j) for i in range(d)]
                    for e, C in data:
                        idx = [torch.arange(T, device=X.device).reshape((T,) + (1,) * (d + 1))]
                        wt = 1.0
                        for i, (ix, v) in enumerate(L):
                            shape = [T, r] + [1] * d
                            shape[2 + i] = W.S
                            idx.append(ix.reshape(shape))
                            wt = wt * v[e[i]].reshape(shape)
                        G = C[tuple(idx)]                                   # (T, r, S..S, J)
                        acc += (G * wt.unsqueeze(-1)).reshape(T, r, -1, J).sum(2)
            out.append(acc)
        return torch.cat(out, 1)

    @staticmethod
    def raw_from_coef(C, y):
        """raw at (s, y) from c_j(s): C (..., J), y (...) -> (...)."""
        j = torch.arange(1, C.shape[-1] + 1, device=C.device, dtype=C.dtype)
        return (C * np.sqrt(2) * torch.cos(np.pi * y.unsqueeze(-1) * j)).sum(-1)

    @staticmethod
    def _ygrid(like):
        return torch.as_tensor(YGRID, device=like.device, dtype=like.dtype)

    def g_grid(self, S):
        """g(s, y) on the y grid: (T, n, M)."""
        C = self.coef(S)
        yg = self._ygrid(C)
        j = torch.arange(1, self.J + 1, device=C.device, dtype=C.dtype)
        cosb = np.sqrt(2) * torch.cos(np.pi * torch.outer(j, yg))             # (J, M)
        return self.G * torch.tanh(C @ cosb / self.G)

    def density(self, S):
        """f0(y | s) on the y grid, normalised by the trapezoid rule: (T, n, M)."""
        e = torch.exp(self.g_grid(S))
        return e / torch.trapezoid(e, self._ygrid(e), dim=-1).unsqueeze(-1)

    # --- targets --------------------------------------------------------------------
    def mean(self, S):
        f = self.density(S)
        yg = self._ygrid(f)
        return torch.trapezoid(f * yg, yg, dim=-1)

    def bin_probs(self, S, K):
        """p0_k(s) = P(Y in [(k-1)/K, k/K) | s): (T, n, K). Exact up to quadrature."""
        per, rem = divmod(M_GRID - 1, K)
        assert rem == 0, f"K = {K} must divide {M_GRID - 1}"
        f = self.density(S)
        cell = (f[..., :-1] + f[..., 1:]) / 2 / (M_GRID - 1)                  # trapezoid cells
        return cell.reshape(f.shape[:-1] + (K, per)).sum(-1)

    # --- sampling -------------------------------------------------------------------
    def sample_y_from_coef(self, C, generator=None):
        """Rejection from U[0,1] given c_j(s) (C: (..., J)): accept y if U < exp{g(s,y) - G}.
        Acceptance probability at s is Z(s) e^(-G) >= e^(-2G). c_j(s) is computed once."""
        Cf = C.reshape(-1, C.shape[-1])
        Y = torch.empty(len(Cf), device=C.device, dtype=C.dtype)
        todo = torch.arange(len(Cf), device=C.device)
        while len(todo):
            y = torch.rand(len(todo), generator=generator, device=C.device, dtype=C.dtype)
            u = torch.rand(len(todo), generator=generator, device=C.device, dtype=C.dtype)
            g = self.G * torch.tanh(self.raw_from_coef(Cf[todo], y) / self.G)
            ok = u < torch.exp(g - self.G)
            Y[todo[ok]] = y[ok]
            todo = todo[~ok]
        return Y.reshape(C.shape[:-1])

    def sample_y(self, S, generator=None):
        return self.sample_y_from_coef(self.coef(S), generator)

    def sample(self, n, generator=None):
        """S ~ U[0,1]^d and Y | S for each task: S (T, n, d), Y (T, n)."""
        p = self.p
        S = torch.rand(self.T, n, self.d, generator=generator, device=p.device, dtype=p.dtype)
        return S, self.sample_y(S, generator)


class DensityTask:
    """One seeded task (signs from NumPy seed (d, rep)), float64 on the CPU. NumPy in and
    out: points S have shape (n, d); outputs (n, ...). Sampling takes a NumPy Generator."""

    def __init__(self, d, beta, rep, **kw):
        self.prior = PriorC(d, beta, **kw)
        g = np.random.default_rng([20261216, d, rep])
        signs = [torch.from_numpy(np.moveaxis(g.choice([-1.0, 1.0], size=(self.prior.J,)
                                                       + (2 ** j,) * d), 0, -1)[None])
                 for j, e in self.prior.terms]               # shapes free of beta
        self.t = self.prior.from_signs(signs)
        self.d, self.J, self.G, self.amp = d, self.prior.J, self.prior.G, self.prior.amp

    @staticmethod
    def _S(S):
        return torch.as_tensor(np.atleast_2d(S), dtype=torch.float64)[None]

    def coef(self, S):
        return self.t.coef(self._S(S))[0].numpy()

    def g_grid(self, S):
        return self.t.g_grid(self._S(S))[0].numpy()

    def density(self, S):
        return self.t.density(self._S(S))[0].numpy()

    def mean(self, S):
        return self.t.mean(self._S(S))[0].numpy()

    def bin_probs(self, S, K):
        return self.t.bin_probs(self._S(S), K)[0].numpy()

    @staticmethod
    def _gen(rng):
        return torch.Generator().manual_seed(int(rng.integers(2 ** 62)))

    def sample_y_from_coef(self, C, rng):
        return self.t.sample_y_from_coef(torch.as_tensor(C), self._gen(rng)).numpy()

    def sample_y(self, S, rng):
        return self.sample_y_from_coef(self.coef(S), rng)

    def sample(self, n, rng):
        S = rng.random((n, self.d))
        return S, self.sample_y(S, rng)


def location_task_A(m, lam=0.7, tau=0.1):
    """Control prior A (location only): Y | s ~ (1-lam) U[0,1] + lam TN(m(s), tau^2, [0,1]).
    Returns f(y | s) on YGRID for an array of means m: shape (len(m), M)."""
    from scipy.stats import norm
    m = np.asarray(m)[:, None]
    tn = norm.pdf(YGRID, m, tau) / (norm.cdf(1, m, tau) - norm.cdf(0, m, tau))
    return (1 - lam) + lam * tn
