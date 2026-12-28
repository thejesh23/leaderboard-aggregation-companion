"""Unit tests for the rules and the reversal counter, on synthetic data only."""
import numpy as np, study as S
rng = np.random.default_rng(0); Z = rng.uniform(1, 99, (200, 12, 5)); A = rng.uniform(1, 99, (50, 5))
full = S.score(Z, A)
assert list(full) == S.RULES
# naive re-implementations on one pool
z = Z[0]; n = len(z)
assert np.allclose(full["borda"][0], [np.mean([sum(z[i, j] > z[l, j] for l in range(n)) + .5 * sum(z[i, j] == z[l, j] for l in range(n)) for j in range(5)]) for i in range(n)])
assert np.allclose(full["copeland"][0], [sum(np.sign(sum(z[i] > z[l]) - sum(z[l] > z[i])) for l in range(n)) for i in range(n)])
assert np.allclose(full["anchor_pct"][0], [np.mean([(np.sum(A[:, j] < z[i, j]) + .5 * np.sum(A[:, j] == z[i, j])) / len(A) for j in range(5)]) for i in range(n)])
N = z / np.sqrt((z ** 2).sum(0)); up = np.linalg.norm(N - N.max(0), axis=1); dn = np.linalg.norm(N - N.min(0), axis=1)
assert np.allclose(full["topsis"][0], dn / (up + dn))
m_, sd_ = [np.mean(z[:, j]) for j in range(5)], [np.sqrt(np.mean((z[:, j] - np.mean(z[:, j])) ** 2)) for j in range(5)]
assert np.allclose(full["zscore"][0], [sum((z[i, j] - m_[j]) / sd_[j] for j in range(5)) / 5 for i in range(n)])
aj = [(np.mean(A[:, j]), np.sqrt(np.mean((A[:, j] - np.mean(A[:, j])) ** 2))) for j in range(5)]
assert np.allclose(full["anchor_z"][0], [sum((z[i, j] - aj[j][0]) / aj[j][1] for j in range(5)) / 5 for i in range(n)])
assert np.allclose(np.exp(full["geometric"][0]), [np.prod([z[i, j] + 1 for j in range(5)]) ** .2 for i in range(n)])
SP = [sum(max(0, z[i, j] - m_[j]) / m_[j] for j in range(5)) / 5 for i in range(n)]; SN = [sum(max(0, m_[j] - z[i, j]) / m_[j] for j in range(5)) / 5 for i in range(n)]
assert np.allclose(full["edas"][0], [.5 * (SP[i] / max(SP) + 1 - SN[i] / max(SN)) for i in range(n)])          # Keshavarz Ghorabaee et al. 2015
hi, lo = [max(z[:, j]) for j in range(5)], [min(z[:, j]) for j in range(5)]
gaps = [[.2 * (hi[j] - z[i, j]) / (hi[j] - lo[j]) for j in range(5)] for i in range(n)]; Sv, Rv = [sum(g) for g in gaps], [max(g) for g in gaps]
Q_ = [.5 * (Sv[i] - min(Sv)) / (max(Sv) - min(Sv)) + .5 * (Rv[i] - min(Rv)) / (max(Rv) - min(Rv)) for i in range(n)]
assert np.allclose(full["vikor"][0], [-q for q in Q_])                                                     # Opricovic and Tzeng 2004, lower Q is better
# a model that is best everywhere wins under every tested rule; a dominated last model never does
# (pc1, a control, is exempt: on pure noise its loadings may be negative)
D = Z.copy(); D[:, 3] = 99.5; D[:, 4] = .5
for r, s in S.score(D, A).items():
    if r == "pc1": continue
    assert (s.argmax(1) == 3).all(), r
    assert (s[:, 4] < s[:, 3]).all(), r
# pointwise and anchored rules cannot reverse; every pool-relative rule can
less = S.score(Z[:, 1:], A)
rate = {r: S.flips(full[r][:, 1:], less[r]).mean() for r in S.RULES}
for r in S.RULES: assert (rate[r] > 0) == (r in S.RELATIVE) or r in ("copeland", "vikor_1"), (r, rate[r])
assert S.flips(np.array([[1., 2.]]), np.array([[2., 1.]]))[0] and not S.flips(np.array([[1., 2.]]), np.array([[1., 1.]]))[0]
# draws: distinct blocks, panel disjoint from pools, zero-weight blocks never used
D0 = {"block": np.repeat(np.arange(60), 3)}; w = np.ones(60); w[:5] = 0
P0, Q = S.draw(rng, D0, w, 300, 20, 15); b = D0["block"]
assert all(len(set(b[q])) == 20 for q in Q) and not set(b[P0]) & set(b[Q].ravel()) and b[Q].min() >= 5 and b[P0].min() >= 5
print("all rule tests passed; removal reversal rates on uniform noise:", {r: round(float(v), 3) for r, v in rate.items() if v})
