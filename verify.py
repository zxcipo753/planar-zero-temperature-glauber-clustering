#!/usr/bin/env python3
"""Finite checks for clustering in planar zero-temperature Glauber dynamics.

All data are generated here. The main tests count directed wall paths,
check local moves, and evaluate inequalities on explicit probability laws.
The auxiliary tests concern related finite geometries and update histories.
The infinite-volume and long-time arguments are analytic.
"""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, permutations, product
from math import comb, factorial

if not __debug__:
    raise SystemExit("Run without -O so that all checks execute.")

VERBOSE = False


def detail(*fields):
    """Show auxiliary tables only when requested. Assertions always run."""
    if VERBOSE:
        print(*fields)


# Directed walls and primal bonds on square tori
DIR = ((1, 0), (0, 1), (-1, 0), (0, -1))


def add(a, b):
    return a[0] + b[0], a[1] + b[1]


class Square:
    """Primal (i,j) and centre (i+1/2,j+1/2) of its NE face share index i*n+j."""

    def __init__(self, n):
        self.n = n
        self.N = n * n
        self.idx = lambda x: (x[0] % n) * n + x[1] % n
        self.pts = [divmod(i, n) for i in range(self.N)]
        self.nb = [[self.idx(add(x, a)) for a in DIR] for x in self.pts]
        self.across = []
        for x in self.pts:
            # Ends of the primal edge crossed by each dual edge.
            ring = [self.idx(add(x, v)) for v in ((1, 0), (1, 1), (0, 1), (0, 0))]
            self.across.append([(ring[i], ring[(i + 1) % 4]) for i in range(4)])

    def dual(self, s):
        return tuple(
            tuple(i for i, (a, b) in enumerate(row) if ((s >> a) ^ (s >> b)) & 1)
            for row in self.across
        )

    def count(self, s, x):
        return sum((s >> x ^ s >> y) & 1 for y in self.nb[x])

    def energy(self, s):
        return sum((s >> x ^ s >> y) & 1 for x in range(self.N) for y in self.nb[x][:2])

    def trace(self, G, z, a, m):
        # Stop at the first vertex of degree four, the length cap or a return.
        if len(G[z]) != 2:
            return
        pts = [z]
        steps = []
        for _ in range(m):
            steps.append(a)
            z = self.nb[z][a]
            pts.append(z)
            if len(G[z]) != 2:
                return
            if z == pts[0]:
                break
            j, k = G[z]
            assert (a ^ 2) in (j, k)
            a = j ^ k ^ (a ^ 2)
        assert len(set(pts[:-1])) == len(pts) - 1
        assert pts[-1] == pts[0] or pts[-1] not in pts[:-1]
        return tuple(pts), tuple(steps)


def crosses(B, s, G, L):
    # A failed straight ray from a degree-four vertex identifies an
    # entire primal run, starting at the site nearest the crossing.
    long = []
    starts = set()
    for z, A in enumerate(G):
        if len(A) != 4:
            continue
        for a in A:
            u, v = B.across[z][a]
            first = (u, v)
            for ell in range(1, L + 1):
                x, y = B.nb[u][a], B.nb[v][a]
                if (s >> x ^ s >> u) & 1 or (s >> y ^ s >> v) & 1:
                    break
                u, v = x, y
            else:
                continue
            side = int(not ((s >> x ^ s >> u) & 1))
            t = first[side]
            assert (a, side, t, ell) not in starts
            starts.add((a, side, t, ell))
            b = next(k for k in range(4) if B.nb[t][k] == first[1 - side])
            assert a % 2 != b % 2
            bit = (s >> t) & 1
            assert (s >> B.nb[t][a ^ 2]) & 1 != bit
            for i in range(ell):
                assert (s >> t) & 1 == bit and (s >> B.nb[t][b]) & 1 != bit
                t = B.nb[t][a]
            assert (s >> t) & 1 != bit
            break
        else:
            long.append(z)
    blocks = [B.idx(add(B.pts[z], t)) for z in long for t in product(range(L), repeat=2)]
    assert len(set(blocks)) == len(blocks)
    assert len(long) + len(starts) == sum(len(A) == 4 for A in G)
    return len(long), len(starts)


def contour_tests(n, m):
    B = Square(n)
    stats = Counter()
    totals = Counter()

    @lru_cache(None)
    def get(s):
        return B.dual(s)

    # Positive, nonsymmetric square masses on both tori.
    W = [(1 + bin(s).count("1") + s % 7) for s in range(1 << B.N)]
    Z = sum(w * w for w in W)
    mu = defaultdict(int)
    D = S = X = ties = 0
    for s, b in enumerate(W):
        G = get(s)
        assert all(len(q) in (0, 2, 4) for q in G)
        assert sum(map(len, G)) == 2 * B.energy(s)
        X += b * b * sum(len(q) == 4 for q in G)
        for x in range(B.N):
            k = B.count(s, x)
            S += b * b * (k > 2)
            ties += b * b * (k == 2)
            D += (b - W[s ^ (1 << x)]) ** 2 * (k == 2)
        for L in (1, 2):
            long, short = crosses(B, s, G, L)
            totals["long"] += long
            totals["short"] += short
        seen = set()
        sizes = {}
        hits = 0
        middles = set()
        for z, A in enumerate(G):
            for first in A:
                T = B.trace(G, z, first, m)
                if T is None:
                    hits += 1
                    continue
                V, w = T
                k = len(w)
                cycle = V[0] == V[-1]
                mu[cycle, w] += b * b
                if not cycle:
                    middle = (V[m // 2], w[m // 2])
                    assert middle not in middles
                    middles.add(middle)
                    totals["open"] += 1
                if cycle:
                    # Small test tori also have winding cycles. The proof
                    # uses only lengths below the torus side.
                    net = tuple(sum(DIR[j][i] for j in w) for i in (0, 1))
                    if net == (0, 0):
                        assert 4 * sum(w.count(a) * w.count(a ^ 2) for a in range(4)) >= k * k
                        totals["contractible"] += 1
                    else:
                        assert k >= n
                        totals["winding"] += 1
                totals["roots"] += 1
                # For each sign walk along the primal sites on that side.
                for sign in (0, 1):
                    prev = None
                    for v, j in zip(V, w):
                        u = next(x for x in B.across[v][j] if (s >> x) & 1 == sign)
                        if prev is not None and prev != u and prev not in B.nb[u]:
                            face = {x for edge in B.across[v] for x in edge}
                            assert prev in face and u in face
                            assert any(
                                (s >> x) & 1 == sign
                                for x in face & set(B.nb[u]) & set(B.nb[prev])
                            )
                            totals["bridges"] += 1
                        prev = u
                for i, (a, c) in enumerate(zip(w, w[1:])):
                    assert a ^ 2 != c
                    if a == c:
                        stats["identical"] += 1
                        continue
                    v, h = V[i : i + 2]
                    u = B.nb[v][c]
                    # Recover the flip site by intersecting primal edges.
                    (x,) = set(B.across[v][a]) & set(B.across[h][c])
                    assert (x, a, c, i) not in seen
                    seen.add((x, a, c, i))
                    # At fixed state an ordered corner lies either on a unique
                    # short cycle or on an arc with only full-length windows.
                    assert sizes.setdefault((x, a, c), (cycle, k)) == (cycle, k)
                    q = B.count(s, x)
                    assert q >= 2
                    if q > 2:
                        stats["strict"] += 1
                        continue
                    H = get(s ^ (1 << x))
                    assert len(H[h]) == 0 and len(H[u]) == len(G[u]) + 2
                    if len(H[u]) == 4:
                        stats["new crossing"] += 1
                        continue
                    stats["swapped"] += 1
                    tmp = w[:i] + (c, a) + w[i + 2 :]
                    tv = V[: i + 1] + (u,) + V[i + 2 :]
                    assert B.trace(H, z, tmp[0], m) == (tv, tmp)
                    assert B.nb[tv[i]][tmp[i + 1]] == h and not H[h]
                    assert B.count(s ^ (1 << x), x) == 2
        totals["discarded"] += hits
        assert hits <= 4 * (m + 1) * sum(len(q) == 4 for q in G)
    if n == 3:
        N = B.N * Z
        # Compare word measures to adjacent transpositions, including an
        # index chosen separately at each length, with no symmetry of the law.
        for step in range(m):
            moved = Counter()
            for (closed, w), u in mu.items():
                i = step % (len(w) - 1)
                moved[closed, w[:i] + (w[i + 1], w[i]) + w[i + 2 :]] += u
            cost = sum(abs(mu[k] - moved[k]) for k in set(mu) | set(moved))
            b = max(0, cost - 16 * (S + X))
            assert b * b <= 16 * ties * D <= 16 * N * D
    assert all(stats[k] > 0 for k in ("strict", "new crossing", "swapped"))
    expected = {
        3: (5904, 3312, 1872, 144, 1296, 4032, 5040, 576, 2304, 7920),
        4: (1658880, 438272, 299008, 45056, 94208, 711168, 829440, 216064, 303616, 1349120),
    }
    counts = (
        totals["discarded"],
        totals["roots"],
        totals["open"],
        totals["contractible"],
        totals["winding"],
        stats["identical"],
        stats["strict"],
        stats["new crossing"],
        stats["swapped"],
        totals["bridges"],
    )
    assert counts == expected[n]
    print(f"Side {n}, cutoff {m}: {1 << B.N} states, {counts[1]} retained roots")
    print(f"  Reversible {counts[8]}, strict {counts[6]}, new junctions {counts[7]}")
    exchange_schedules(mu, B.N * Z, D, S, X, ties, n)
    get.cache_clear()
    periodic_caps(B)


def structured_tests():
    # Long-arm crossings, a short cycle, and a winding cycle. No limit
    # estimates depend on these particular patterns.
    count = 0
    for gap in (3, 4, 5, 8, 13, 21):
        n = 6 * gap
        B = Square(n)
        s = sum(1 << j for j, (x, y) in enumerate(B.pts) if (x // gap + y // gap) % 2)
        G = B.dual(s)
        assert crosses(B, s, G, gap - 1) == (36, 0)
        assert crosses(B, s, G, gap) == (0, 36)
        assert B.energy(s) == 12 * n
        for ell in (1, 2, gap - 1, gap, gap + 1):
            lost = sum(B.trace(G, z, a, ell) is None for z, A in enumerate(G) for a in A)
            assert lost == 2 * B.energy(s) - 144 * max(0, gap - ell - 1)
            count += 1
        # A periodic strip has no unstable site and no crossing. A full
        # winding word cannot be treated as a zero-displacement loop.
        s = sum(1 << j for j, (x, y) in enumerate(B.pts) if x % gap == 0 or x % gap == 1)
        if gap >= 4:
            G = B.dual(s)
            assert all(B.count(s, x) < 2 for x in range(B.N))
            z = next(i for i, A in enumerate(G) if A)
            V, w = B.trace(G, z, G[z][0], n)
            assert V[0] == V[-1] and len(w) == n and len(set(w)) == 1
            assert B.trace(G, z, G[z][0], n - 1)[0][-1] != z
        # Discarding a new degree-four vertex is essential. At a
        # crossing the two opposite signs on an incoming bond need
        # not both have paths to the next outgoing bond in this face.
        s = sum(1 << j for j, (x, y) in enumerate(B.pts) if x < gap and y < gap)
        G = B.dual(s)
        z = next(i for i, A in enumerate(G) if A)
        V, w = B.trace(G, z, G[z][0], 4 * gap)
        assert V[0] == V[-1] and len(w) == 4 * gap < n
        assert sum(w.count(a) * w.count(a ^ 2) for a in range(4)) == len(w) ** 2 // 4
    # Uniform mixture of stripes along perpendicular directions.
    # A vertical or horizontal crossing occurs with positive probability,
    # but their intersection is empty, contradicting association.
    vertical = horizontal = both = 0
    for direction, shift in product(range(2), range(5)):
        plus = lambda x, y: ((x, y)[direction] + shift) % 5 < 3
        a = any(all(plus(x, y) for y in range(6)) for x in range(6))
        b = any(all(plus(x, y) for x in range(6)) for y in range(6))
        vertical += a
        horizontal += b
        both += a * b
    assert (vertical, horizontal, both) == (5, 5, 0)
    # Conditioning on seeing an unoriented disagreement destroys the
    # product-law association, already at the initial time.
    p = F(3, 5)
    mass = {
        (i, j): p ** (i + j) * (1 - p) ** (2 - i - j)
        for i, j in product((0, 1), repeat=2)
        if i != j
    }
    total = sum(mass.values())
    assert total == F(12, 25)
    mx, my, mxy = [
        sum(w * fn(i, j) for (i, j), w in mass.items()) / total
        for fn in (lambda i, j: i, lambda i, j: j, lambda i, j: i * j)
    ]
    assert mxy - mx * my == -F(1, 4)
    print(f"Structured tori: {count} length tests, plus winding and stripe examples")


def word_tests():
    # Check all words, even those with forbidden adjacent opposites.
    for m in range(2, 9):
        for i in range(m):
            for j in range(m):
                if i == j:
                    continue
                used = 0
                inds = list(range(m))
                for t in (i, j):
                    k = inds.index(t)
                    while k > int(t == j):
                        inds[k], inds[k - 1] = inds[k - 1], inds[k]
                        k -= 1
                        used += 1
                assert inds[:2] == [i, j]
                assert used <= 2 * m - 3
    trials = 0
    seen = set()
    for m in range(2, 8):
        for w in product(range(4), repeat=m):
            count = [w.count(i) for i in range(4)]
            opp = sum(count[i] * count[i ^ 2] for i in range(4))
            net = sum((count[i] - count[i + 2]) ** 2 for i in range(2))
            assert net + opp == sum(x * x for x in count)
            # The two axis totals give net >= m^2/2-2*opp.
            assert net + 2 * opp == (count[0] + count[2]) ** 2 + (count[1] + count[3]) ** 2
            assert 2 * net + 4 * opp >= m * m
            for i in range(4):
                k = count[i]
                if (m, k) in seen:
                    continue
                seen.add((m, k))
                # Uniform sampling without replacement of a prefix.
                for h in range(1, m):
                    var = F(h * (m - h) * k * (m - k), m * m * (m - 1))
                    sq = F()
                    for r in range(min(h, k) + 1):
                        sq += (
                            F(comb(k, r) * comb(m - k, h - r), comb(m, h))
                            * F(r * m - h * k, m) ** 2
                        )
                    assert sq == var <= m
                    # For centered coefficients sum zero, sum of absolute
                    # products is at most m^2, including ordered pairs.
                    assert 2 * h * (m - h) <= m * m
            trials += 1
    assert trials == 21840
    print(f"Direction words: {trials} cases, plus prefix variance checks")


def drift_tests():
    # An absolute deviation of a weighted cut count. Average the tests
    # over translations to get a translation-invariant law on the torus.
    B = Square(3)
    S = range(1 << B.N)
    mass = [(2 + (s % 7) + bin(s).count("1")) ** 2 for s in S]
    shift = [[B.idx(add(x, v)) for v in B.pts] for x in B.pts]

    def moved(s, perm):
        return sum(((s >> i) & 1) << u for i, u in enumerate(perm))

    rho = [sum(mass[moved(s, u)] for u in shift) for s in S]
    # Use square masses to keep the current test rational.
    Z = sum(r * r for r in rho)
    D = J = loss = ties = 0
    for s, w in enumerate(rho):
        for x in range(B.N):
            v = s ^ (1 << x)
            diff = B.energy(s) - B.energy(v)
            if diff == 0:
                D += (w - rho[v]) ** 2
                ties += w * w
                J += abs(w * w - rho[v] ** 2)
            if diff > 0:
                loss += w * w * diff
    assert J * J <= 4 * ties * D <= 4 * B.N * Z * D
    # Gradient and absolute-deviation drift tested for every sign and site.
    for weights in ([2, 1, 0, 1, 0, 0, 1, 0, 0], [1] * B.N, [1, 0, 0, 0, 0, 0, 0, 0, 0]):
        W = sum(weights)

        def obs(s):
            return sum(
                weights[x] * ((s >> x ^ s >> y) & 1) for x in range(B.N) for y in B.nb[x][:2]
            )

        H = list(map(obs, S))
        for target in (0, F(3, 5), 1, 2):
            V = [abs(F(h, W) - target) for h in H]
            tied = strict = paired = F()
            for s, w in enumerate(rho):
                for x in range(B.N):
                    v = s ^ (1 << x)
                    diff = B.energy(s) - B.energy(v)
                    if diff < 0:
                        continue
                    increment = V[v] - V[s]
                    if diff == 0:
                        tied += w * w * increment / 2
                        paired += (w * w - rho[v] ** 2) * increment / 4
                    else:
                        strict += w * w * increment
                    assert abs(increment) <= F(abs(H[v] - H[s]), W)
            assert tied == paired
            assert abs(strict) * B.N <= 2 * loss
            assert abs(tied) <= J
            if len(set(weights)) == 1:
                assert tied == 0
    # Tent weights on the square lattice, total variation over all four
    # incident-edge masks in the infinite box.
    for r in (1, 2, 3, 5, 12, 35):
        pts = list(product(range(-r, r + 1), repeat=2))
        w = lambda x: max(0, r - max(map(abs, x)))
        M = sum(w(x) for x in pts)
        assert 3 * M == 4 * r**3 - r
        assert 4 * M >= r**3
        val = 0
        for x in pts:
            a, b, c, d = sorted([w(x), w(x), w(add(x, (-1, 0))), w(add(x, (0, -1)))])
            assert d - a <= 1
            val += d + c - a - b
        assert val <= 2 * (2 * r + 1) ** 2 and val * r <= 72 * M
    print("Weighted cut density: 12 drift comparisons")


def positive_association_tests():
    # Independent, ordered single-site attempts on a 3x3 torus. Verify
    # monotonicity in input and in each accepted up / suppressed down mark.
    B = Square(3)
    words = range(512)
    for site in range(9):
        for direction in (0, 1):
            for tie in (0, 1):

                def apply(s):
                    plus = sum((s >> z) & 1 for z in B.nb[site])
                    k = plus if direction else 4 - plus
                    if k + (tie if k == 2 else 0) > 2:
                        return (s & ~(1 << site)) | (direction << site)
                    return s

                cols = [apply(s) for s in words]
                for s, a in enumerate(cols):
                    assert (s & a) == (s if direction else a)
                    assert all(a & ~cols[s | (1 << j)] == 0 for j in range(9))
    for old, k in product((0, 1), range(5)):
        rates = []
        for new in (0, 1):
            opp = k if new else 4 - k
            rates.append(
                sum(int(old != new and (opp > 2 or (opp == 2 and tie))) for tie in (0, 1))
            )
        assert sum(rates) == sum(int(old != int(k > 2 or k == 2 and tie)) for tie in (0, 1))

    for gamma in (F(1, 7), F(1, 2), F(3, 4), F(1)):
        for old, k in product((0, 1), range(5)):
            opposite = 4 - k if old else k
            actual = sum(
                rate * int((k if new else 4 - k) >= threshold)
                for new in (0, 1) if new != old
                for threshold, rate in ((3, 1 - gamma), (2, gamma))
            )
            assert actual == (gamma if opposite == 2 else int(opposite > 2))

    # Increasing crossing events at independent inputs after several
    # random ordered proposals. Exact integer multiplicities.
    def crossing(s, axis):
        allowed = {x for x in range(9) if (s >> x) & 1}
        C = {x for x in allowed if B.pts[x][axis] == 0}
        for _ in range(9):
            C |= {
                y
                for x in C
                for y in allowed
                if sum(abs(a - b) for a, b in zip(B.pts[x], B.pts[y])) == 1
            }
        return any(B.pts[x][axis] == 2 for x in C)

    A, Bv = ([int(crossing(s, k)) for s in words] for k in (0, 1))
    cnt = 0
    for p in (F(1, 2), F(3, 5), F(4, 5)):
        prob = Counter(
            {
                s: p.numerator ** bin(s).count("1")
                * (p.denominator - p.numerator) ** (9 - bin(s).count("1"))
                for s in words
            }
        )
        for site in [0, 2, 6, 4, 1, 5, 8]:
            for direction in (1, 0):
                new = Counter()
                for s, z in prob.items():
                    k = sum(((s >> i) & 1) == direction for i in B.nb[site])
                    a = 0 if k < 2 else 1 if k == 2 else 2
                    new[s] += z * (6 - a)
                    new[(s & ~(1 << site)) | (direction << site)] += z * a
                prob = new
                left = sum(z * A[s] * Bv[s] for s, z in prob.items()) * sum(prob.values())
                right = sum(z * A[s] for s, z in prob.items()) * sum(
                    z * Bv[s] for s, z in prob.items()
                )
                assert left >= right
                cnt += 1
    # Lattice segment crossings and determinant margins of the two tubes.
    for u, v in product(DIR, repeat=2):
        if u[0] * v[1] == u[1] * v[0]:
            continue
        for a in product(range(-2, 3), repeat=2):
            t = sum(a[i] * u[i] for i in (0, 1))
            s = -sum(a[i] * v[i] for i in (0, 1))
            if 0 <= s <= 1 and 0 <= t <= 1:
                assert {a, add(a, v)} & {(0, 0), u}
    assert F(1, 8) > 4 * F(1, 100) and 2 * F(1, 2) ** 2 < 1
    assert cnt == 42
    print(f"Proposal rates and monotonicity, {cnt} crossing covariances")


def periodic_caps(B):
    """Inspect each maximal exposed run in all eight orientations.

    At each charged site, recover the original cap from the intermediate
    state and the total length alone. Length one and length n-1 are allowed.
    """
    n = B.n
    caps = inspections = 0
    steps = B.nb
    for s in range(1 << B.N):
        for start, directions in enumerate(steps):
            bit = (s >> start) & 1
            for d in range(4):
                if ((s >> directions[d ^ 2]) & 1) == bit:
                    continue
                run = [start]
                end = directions[d]
                while ((s >> end) & 1) == bit:
                    run.append(end)
                    end = steps[end][d]
                length = len(run)
                assert length < n
                for side in ((d + 1) % 4, (d - 1) % 4):
                    if any(((s >> steps[x][side]) & 1) == bit for x in run):
                        continue
                    caps += 1
                    state = s
                    for i, x in enumerate(run):
                        inspections += 1
                        sign = (state >> x) & 1
                        j = 0
                        y = x
                        while (state >> y) & 1 == sign:
                            j += 1
                            y = steps[y][d]
                            assert j < n
                        assert j == length - i
                        restored = state
                        y = x
                        for _ in range(length - j):
                            y = steps[y][d ^ 2]
                            restored ^= 1 << y
                        assert y == start and restored == s
                        degree = B.count(state, x)
                        assert degree >= 2
                        if degree > 2:
                            break
                        state ^= 1 << x
                    else:
                        raise AssertionError("Cap inspection missed a strict site")
    assert (caps, inspections) == {3: (6912, 8064), 4: (1441792, 1671168)}[n]
    print(f"  {caps} oriented caps, {inspections} inspections through the strict site")


def dependent_start():
    """Average over the union of the two five-bit input neighbourhoods."""
    left = {(0, 0), *DIR}
    right = {add(x, (1, 0)) for x in left}
    sites = sorted(left | right)
    assert len(sites) == 8 and len(left & right) == 2
    joint = single = F()
    for values in product((0, 1), repeat=len(sites)):
        bits = dict(zip(sites, values))
        u, v = [F(1, 4) + F(sum(bits[x] for x in group), 10) for group in (left, right)]
        assert 0 < u < 1 and 0 < v < 1
        single += u
        joint += u * v
    assert single / 256 == F(1, 2)
    assert joint / 256 - (single / 256) ** 2 == F(1, 200)
    print("Dependent start: adjacent covariance 1/200")


def gap_tests():
    """Check changed states, including periodic seams and every possible stopping length."""
    B = Square(25)
    inspected, images, stops = {}, {}, set()
    for L in (1, 2, 5):
        assert 1 <= L < F(B.n, 4)
        for h, sign, row in product((0, 11), (0, 1), product((0, 1), repeat=L - 1)):
            # The dual origin lies between primal indices h-1 and h on both axes.
            def index(x, y):
                return B.idx((x + h, y + h))

            def vertex(x, y):
                return index(x - 1, y - 1)

            def value(x, y):
                if y == 1 and 1 <= x < L:
                    return row[x - 1] ^ sign
                return int((x >= 0) == (y >= 0)) ^ sign

            state = source = sum(value(x, y) << index(x, y)
                                 for x, y in product(range(-12, 13), repeat=2))
            center = vertex(0, 0)
            G = B.dual(source)
            assert len(G[center]) == 4
            for axis in DIR:
                for i in range(1, L + 1):
                    assert len(G[vertex(axis[0] * i, axis[1] * i)]) == 2
            q = 0
            for i in range(L):
                x = index(i, 0)
                bit = (state >> B.nb[x][3]) & 1
                j = 0
                while j <= L and ((state >> index(i - j, -1)) & 1) == bit:
                    j += 1
                assert j == i + 1
                restored = state ^ sum(1 << index(a, 0) for a in range(i - j + 1, i))
                assert source == restored
                key = (L, state, x)
                assert inspected.setdefault(key, (source, center)) == (source, center)
                assert B.count(state, x) >= 2
                if B.count(state, x) > 2:
                    break
                state ^= 1 << x
                q += 1
                G = B.dual(state)
                gap = next(j for j in range(L + 1) if 0 in G[vertex(j, 0)])
                assert gap == q
                assert images.setdefault((L, state, center), (source, q)) == (source, q)
                assert all((1 in G[vertex(0, j)]) == (j != 0) for j in range(-L, L))
                assert all({1, 3}.intersection(G[vertex(0, j)]) for j in range(-L, L + 1))
                assert all(G[vertex(-j, 0)] == (0, 2) for j in range(1, L + 1))
                # Exclude other centers in the same image using necessary conditions only.
                for a, b in product(range(1 - L, L), repeat=2):
                    if not a and not b:
                        continue
                    vertical = all((1 in G[vertex(a, b + j)]) == (j != 0)
                                   for j in range(-L, L))
                    west = all(G[vertex(a - j, b)] == (0, 2) for j in range(1, L + 1))
                    assert not (vertical and west)
            stops.add((L, q))
    assert stops == {(L, i) for L in (1, 2, 5) for i in range(1, L + 1)}
    print(f"Long arms: {len(inspected)} inspections, {len(images)} gap images")


def check_interfaces():
    contour_tests(3, 5)
    contour_tests(4, 6)
    structured_tests()
    large_torus_examples()
    gap_tests()
    stripe_exchange()
    word_tests()
    drift_tests()
    positive_association_tests()
    dependent_start()


def exchange_schedules(mu, normalizer, D, S, X, ties, n):
    """Maximize over adjacent choices independently at each type and length.

    The state weights and the four costs below are unnormalized integers.
    Only the final inequality needs the common denominator.
    """
    bins = defaultdict(Counter)
    for (closed, w), weight in mu.items():
        bins[closed, len(w)][w] = weight
    worst = 0
    schedules = 1
    for (_, k), hist in bins.items():
        schedules *= k  # k-1 transpositions and the identity
        costs = [0]
        for i in range(k - 1):

            def swap(w):
                return w[:i] + (w[i + 1], w[i]) + w[i + 2 :]

            # Positive differences count each nontrivial orbit once,
            # including orbits with only one observed word.
            costs.append(2 * sum(max(0, mass - hist[swap(w)]) for w, mass in hist.items()))
        worst += max(costs)
    assert max(0, worst - 16 * (S + X)) ** 2 <= 16 * ties * D
    assert ties <= normalizer
    expected = {
        3: (300, 361503, 253632, 18612, 112863, 43386),
        4: (144, 159382288, 65826700, 3980832, 49610373, 19790784),
    }
    assert (schedules, normalizer, worst, D, S, X) == expected[n]
    print(f"  {schedules} swap schedules, maximum sum norm {F(worst, normalizer)}")


def stripe_exchange():
    """A weighted stripe law with no strict sites or junctions.

    Half the columns are plus. Extend that band by one column for ell
    consecutive rows, uniformly translated. Each configuration in the
    support has four tie moves, two at each end of the interval. The
    straight and indented walls can both be enumerated by cyclic words.
    """
    n, m = 900, 84
    assert m < n // 10
    f = [max(0, min(ell - 1, 81 - ell)) for ell in range(n + 1)]
    Z = sum(y * y for y in f)
    assert Z == 42680
    # For each pair of successive lengths there are two extensions
    # and two reverse moves per starting row. Include zero-mass endpoints.
    ND = F(4 * sum((x - y) ** 2 for x, y in zip(f, f[1:])), Z)
    assert ND == F(8, 1067)
    words = Counter()
    for ell, y in enumerate(f):
        if not y:
            continue
        assert 2 <= ell <= 80
        for loop in ("N" * n, "E" + "N" * ell + "W" + "N" * (n - ell)):
            reverse = loop[::-1].translate(str.maketrans("NESW", "SWNE"))
            for oriented in (loop, reverse):
                wrapped = oriented + oriented[: m - 1]
                for j in range(len(oriented)):
                    words[wrapped[j : j + m]] += y * y
    assert sum(words.values()) == 3604 * Z and len(words) == 6962
    permuted = Counter({w[1] + w[0] + w[2:]: b for w, b in words.items()})
    cost = F(sum(abs(words[w] - permuted[w]) for w in words.keys() | permuted.keys()), Z)
    assert cost == F(4 * sum(abs(x * x - y * y) for x, y in zip(f, f[1:])), Z)
    assert cost == F(320, 1067) == 40 * ND
    # Both cost and D have been multiplied by the number n^2 of sites.
    assert cost > 32 * ND and cost**2 <= 16 * 4 * ND  # n^2 times the tie density is four.
    # Independent small members of the same family, including a=1.
    for a in range(1, 9):
        length = 2 * a + 4
        side = 10 * length + 2
        hist = Counter()
        for r in range(2, 2 * a + 1):
            path = "E" + "N" * r + "W" + "N" * (side - r)
            for loop in (path, path[::-1].translate(str.maketrans("NESW", "SWNE"))):
                for j in range(len(loop)):
                    hist[(loop + loop)[j:j + length]] += min(r - 1, 2 * a + 1 - r) ** 2
        assert sum(hist.values()) * 3 == 2 * (side + 2) * (2 * a**3 + a)
        assert 2 * sum(max(0, v - hist[w[1] + w[0] + w[2:]])
                       for w, v in hist.items()) == 8 * a**2
    print(f"Stripe law, first exchange: scaled norm {cost}, scaled tie cost {ND}")


def large_torus_examples():
    """Examples at m < n/10, with and without junctions."""
    B = Square(120)
    m, L = 10, 7
    assert m < B.n / 10 and L < B.n / 4

    def paths(s):
        G = B.dual(s)
        hist = Counter()
        seen = set()
        excluded = 0
        for z, directions in enumerate(G):
            for a in directions:
                trace = B.trace(G, z, a, m)
                if trace is None:
                    excluded += 1
                    continue
                v, w = trace
                closed = v[0] == v[-1]
                hist[closed, w] += 1
                if not closed:
                    middle = v[m // 2], w[m // 2]
                    assert middle not in seen
                    seen.add(middle)
        assert sum(hist.values()) + excluded == 2 * B.energy(s)
        return hist, excluded, crosses(B, s, G, L)

    stripe = sum(1 << i for i, (x, y) in enumerate(B.pts) if x % 6 < 3 or (x == 3 and y < 2))
    hist, lost, arms = paths(stripe)
    assert lost == 0 and arms == (0, 0) and sum(hist.values()) == 9604
    assert all(not c for c, w in hist)
    assert sum(B.count(stripe, i) == 2 for i in range(B.N)) == 4
    assert all(B.count(stripe, i) <= 2 for i in range(B.N))
    assert sum(b * sum(i != j for i, j in zip(w, w[1:])) for (c, w), b in hist.items()) == 72
    costs = []
    for i in range(m - 1):
        moved = Counter(
            {(c, w[:i] + (w[i + 1], w[i]) + w[i + 2 :]): v for (c, w), v in hist.items()}
        )
        costs.append(sum(abs(hist[k] - moved[k]) for k in hist.keys() | moved.keys()))
    assert costs == [8, 8, 16, 16, 16, 16, 16, 8, 8]
    blocks = sum(1 << i for i, (x, y) in enumerate(B.pts) if (x // 10 + y // 10) % 2)
    assert paths(blocks) == (Counter(), 5760, (144, 0))
    mixed = sum(
        1 << i
        for i, (x, y) in enumerate(B.pts)
        if x in (20, 21)
        or (x, y) == (0, 0)
        or (40 <= x <= 41 and 40 <= y <= 41)
        or (80 <= x <= 81 and 80 <= y <= 82)
        or (62 <= x <= 66 and 60 <= y <= 66)
        or (95 <= x <= 110 and 2 <= y <= 19 and (x + y) % 3 == 1)
    )
    hist, _, _ = paths(mixed)
    assert {len(w) for c, w in hist if c} == {4, 8, 10}
    assert sum(b for (c, w), b in hist.items() if c) == 52
    assert sum(b for (c, w), b in hist.items() if not c) == 528
    print("Three 120 by 120 tori, path length 10 and arm cutoff 7 passed")


# Finite graphs, cut counts and edge transport
def graph(n, d, periodic):
    points = list(product(range(n), repeat=d))
    ids = {x: i for i, x in enumerate(points)}
    E = []
    for i, x in enumerate(points):
        for j in range(d):
            y = list(x)
            y[j] += 1
            if periodic:
                y[j] %= n
            if tuple(y) in ids:
                E.append((i, ids[tuple(y)]))
    neighbors = [set() for x in points]
    for a, b in E:
        neighbors[a].add(b)
        neighbors[b].add(a)
    return points, E, neighbors


def cut(s, edges):
    return tuple(e for e, (x, y) in enumerate(edges) if (s >> x ^ s >> y) & 1)


def spatial_checks():
    tested = 0
    for n, d in ((3, 2), (2, 3)):
        pts, edges, nb = graph(n, d, False)
        N = len(pts)
        side = [2 * d - len(adj) for adj in nb]
        perimeter = [len(cut(s, edges)) for s in range(2**N)]
        outside = [sum(side[i] for i in range(N) if (s >> i) & 1) for s in range(2**N)]
        for s in range(2**N):
            a = bin(s).count("1")
            assert perimeter[s] * n * N >= 2 * a * (N - a)
            small = min(a, N - a)
            assert 2 * (2 * perimeter[s]) ** d >= small ** (d - 1)
            if 0 < a <= N // 2:
                A = {x for i, x in enumerate(pts) if s >> i & 1}
                sidebox = next(b for b in range(1, n + 1) if b**d >= 2 * a)
                translated = [
                    {tuple((u + v) % n for u, v in zip(x, y)) for x in A}
                    for y in product(range(sidebox), repeat=d)
                ]
                assert sum(len(A & T) for T in translated) <= a * a
                assert max(len(A ^ T) for T in translated) <= 2 * (sidebox - 1) * perimeter[s]
                assert max(len(A ^ T) for T in translated) >= a
            assert 2 * (perimeter[s] + outside[s]) ** d >= a ** (d - 1)
            # Canonical cube paths, including every ordered pair.
            if s == 0:
                paths = defaultdict(int)
                for x, y in product(pts, repeat=2):
                    w = list(x)
                    for j in range(d):
                        while w[j] != y[j]:
                            v = tuple(w)
                            w[j] += 1 if w[j] < y[j] else -1
                            paths[tuple(sorted((v, tuple(w))))] += 1
                assert max(paths.values()) <= n * N
            # Allow arbitrary exterior signs at each step. Even an adversary
            # may give all exterior neighbours the desired new sign.
            for i, adj in enumerate(nb):
                if (s >> i) & 1:
                    continue
                if sum((s >> j) & 1 for j in adj) + side[i] < d:
                    continue
                new = s | (1 << i)
                assert perimeter[new] - perimeter[s] <= side[i]
                assert (perimeter[new] + outside[new]) - (
                    perimeter[s] + outside[s]
                ) <= 2 * side[i]
            # Enumerate every attainable union at fixed initial state.
            # Removals and repeat visits can be dropped for a monotone upper bound.
            reach = {s}
            pending = [s]
            while pending:
                v = pending.pop()
                assert perimeter[v] + outside[v] <= perimeter[s] + 2 * outside[v]
                tested += 1
                for i, adj in enumerate(nb):
                    u = v | (1 << i)
                    if u not in reach and sum((v >> j) & 1 for j in adj) + side[i] >= d:
                        reach.add(u)
                        pending.append(u)
    detail("attainable unions with exterior help, cube cuts and order:", tested)


def split_checks():
    # Model an interval by the initial set and single-site changes inside
    # one of the covering boxes. Every possible change of size one is allowed.
    tests = 0
    for a, N in [(2, 5), (3, 6)]:

        def search(states, union):
            nonlocal tests
            if bin(union).count("1") >= 2 * a:
                u = 0
                for j, w in enumerate(states):
                    u |= w
                    if bin(u).count("1") >= a:
                        break
                v = 0
                for w in states[j:]:
                    v |= w
                assert (
                    bin(u).count("1") == a
                    and bin(v).count("1") >= a
                    and 0 < j < len(states) - 1
                )
                tests += 1
                return
            if len(states) == 2 * N:
                return
            # Quotient unused labels by symmetry, keep all possible returns.
            for b in range(min(N, bin(union).count("1") + 1)):
                w = states[-1] ^ (1 << b)
                if bin(w).count("1") < a:
                    search(states + [w], union | w)

        for k in range(a):
            search([(1 << k) - 1], (1 << k) - 1)
    assert tests
    for d in range(2, 9):
        B = 2 * 3**d
        C = 16 * d * B
        for j in range(5):
            r = C * 2**j
            a = (r // C) ** d
            tau = F(a, 3 * r)
            # P >= a^((d-1)/d)/2, exterior cost <= 4d B a/r.
            assert F((r // C) ** (d - 1), 2) - F(4 * d * B * a, r) >= tau
            assert 2 * a < (2 * r + 1) ** d and 2**d < B
            assert F((r // C) ** (d - 1), 4) >= tau
            assert 2 * r + 1 <= 3 * r
            for x in range(-2 * r, 2 * r + 1) if d == 2 else (-2 * r, -r, 0, r, 2 * r):
                assert any(abs(x - y) <= r for y in (-r, 0, r))
    detail("two positive-length child intervals and scale constants:", tests)


@lru_cache(None)
def log_bounds(x):
    # Rational outward endpoints for log(x), with range reduction.
    x = F(x)
    assert x > 0
    if x < 1:
        l, u = log_bounds(1 / x)
        return -u, -l
    k = x.numerator.bit_length() - x.denominator.bit_length()
    if x < 2**k:
        k -= 1

    def small(z):
        r = (z - 1) / (z + 1)
        assert 0 <= r <= F(1, 3)
        val = 2 * sum(r ** (2 * i + 1) / (2 * i + 1) for i in range(12))
        return val, val + 2 * r**25 / (25 * (1 - r * r))

    l, u = small(x / 2**k)
    l2, u2 = small(F(2))
    scale = 10**12
    return F((l + k * l2) * scale // 1, scale), F(-(-(u + k * u2) * scale // 1), scale)


def chain_checks():
    n, d = 3, 2
    pts, E, nb = graph(n, d, True)
    N = n**d
    energy = [len(cut(s, E)) for s in range(2**N)]
    # Nonconstant Lipschitz weight on underlying sites, take the
    # larger endpoint value on each bond. Check total tie increment.
    weights = [F(4 - x - 2 * y, 4) if x + 2 * y <= 4 else F() for x, y in pts]
    ew = [max(weights[i], weights[j]) for i, j in E]
    obs = [sum((ew[j] for j in cut(s, E)), F()) for s in range(2**N)]
    kernel = []
    for s in range(2**N):
        row = defaultdict(F)
        for i in range(N):
            a = sum((s >> j) & 1 for j in nb[i])
            for coin in (0, 1):
                new = int(a > d or (a == d and coin))
                v = s ^ ((new ^ ((s >> i) & 1)) << i)
                row[v] += F(1, 2 * N)
                assert energy[v] <= energy[s]
                if v != s:
                    assert (energy[v] == energy[s]) == (a == d)
                    if a != d:
                        assert energy[s] - energy[v] >= 2
        assert sum(row.values()) == 1
        assert sum(p for v, p in row.items() if s != v and energy[s] == energy[v]) <= F(
            energy[s], N
        )
        kernel.append(row)
    for s, row in enumerate(kernel):
        for v, p in row.items():
            if v != s and energy[v] == energy[s]:
                assert kernel[v][s] == p == F(1, 2 * N)
    columns = [F() for _ in kernel]
    for s, row in enumerate(kernel):
        for v, p in row.items():
            if energy[s] > energy[v]:
                columns[v] += p
    assert max(columns) <= 1
    # Four random updates from each of five fixed patterns. The
    # initial point mass causes some reversed transitions to have zero rate.
    M = 4
    total = 0
    for root in (1, 3, 11, 77, 173):
        k = energy[root]
        mu = [{root: F(1)}]
        fwd = []
        rev = []
        cost = loss = qv = current = F()
        for step in range(M):
            p = mu[-1]
            pp = defaultdict(F)
            a, b = defaultdict(F), defaultdict(F)
            prior = current
            lost = loss
            prior_cost = cost
            for s, prob in p.items():
                for v, c in kernel[s].items():
                    flow = c * prob
                    pp[v] += flow
                    if energy[v] < energy[s]:
                        loss += flow
                    else:
                        z = obs[v] - obs[s]
                        a[s] += c * z
                        b[v] += flow * z
                        qv += flow * z * z
            assert sum(pp.values()) == 1
            for v in pp:
                b[v] /= pp[v]
                assert sum(p[s] * kernel[s].get(v, 0) / pp[v] for s in p) == 1
            # Direct current on unoriented tie pairs versus conditional drift.
            change = sum(p[s] * a[s] for s in p)
            assert change == sum(pp[v] * b[v] for v in pp)
            pair = F()
            for s in range(2**N):
                for v, c in kernel[s].items():
                    if v <= s or energy[v] != energy[s]:
                        continue
                    x = p.get(s, 0)
                    y = p.get(v, 0)
                    if x + y:
                        cost += c * (x - y) ** 2 / (x + y)
                        current += c * abs(x - y)
                        pair += c * (x - y) * (obs[v] - obs[s])
            assert pair == change
            # Move one index in the reversed compensator. Test the time-law
            # correction separately and check the resulting paired bound.
            totalvar = sum(abs(pp.get(s, 0) - p.get(s, 0)) for s in set(p) | set(pp))
            cj = current - prior
            lj = loss - lost
            assert totalvar <= 2 * (cj + lj)
            amp = max(
                abs(obs[s] - obs[v]) for s in p for v in kernel[s] if energy[s] == energy[v]
            )
            # Include transitions from states outside the previous support.
            full = max(
                abs(obs[s] - obs[v])
                for s in range(2**N)
                for v in kernel[s]
                if energy[s] == energy[v]
            )
            assert amp <= full
            direct = F()
            for v in pp:
                drift = sum(
                    c * (obs[w] - obs[v])
                    for w, c in kernel[v].items()
                    if energy[w] == energy[v]
                )
                direct += pp[v] * abs(b[v] + drift)
            assert direct <= full * (2 * cj + totalvar)

            def entropy_bounds(prob):
                intervals = [(v, log_bounds(1 / v)) for v in prob.values()]
                return tuple(sum(v * it[i] for v, it in intervals) for i in (0, 1))

            old = entropy_bounds(p)
            new = entropy_bounds(pp)
            assert cost - prior_cost <= 2 * (new[0] - old[1] + lj * log_bounds(M)[0] + F(1, M))
            for v in pp:
                tie_in = sum(
                    c for w, c in kernel[v].items() if v != w and energy[v] == energy[w]
                )
                assert kernel[v].get(v, 0) >= tie_in
                assert tie_in + kernel[v].get(v, 0) + columns[v] / M <= 1 + F(1, M)
            mu.append(dict(pp))
            fwd.append(a)
            rev.append(b)
        assert 2 * loss <= k
        assert current**2 <= cost * M * k / N
        # Entropy budget from the comparison between consecutive laws.
        ehi = sum(p * log_bounds(1 / p)[1] for p in mu[-1].values())
        assert ehi <= log_bounds(2 * (d * N + 1) ** k)[0]
        assert cost <= 2 * (ehi + loss * log_bounds(M)[1] + 1)
        assert cost <= 8 * k * log_bounds(2 * (d * N + 1) * M)[0]
        # Check each path and both maximal L2 bounds independently.
        paths = [([root], F(1))]
        for _ in range(M):
            paths = [
                (states + [v], p * c)
                for states, p in paths
                for v, c in kernel[states[-1]].items()
            ]
        assert sum(p for _, p in paths) == 1
        ma = mb = va = vb = F()
        for path, prob in paths:
            S = [F()]
            T = [F()]
            drift = strict = F()
            for j, (s, v) in enumerate(zip(path, path[1:])):
                delta = obs[v] - obs[s]
                tie = delta if energy[s] == energy[v] else F()
                strict += delta - tie
                S.append(S[-1] + tie - fwd[j][s])
                T.append(T[-1] + tie - rev[j][v])
                drift += fwd[j][s] + rev[j][v]
                assert 2 * (obs[v] - obs[root] - strict) == S[-1] + T[-1] + drift
                grouped = (
                    fwd[0][root]
                    + rev[j][v]
                    + sum(fwd[i][path[i]] + rev[i - 1][path[i]] for i in range(1, j + 1))
                )
                assert grouped == drift
            ma += prob * max(z**2 for z in S)
            mb += prob * max((T[-1] - z) ** 2 for z in T)
            va += prob * S[-1] ** 2
            vb += prob * T[-1] ** 2
        assert va <= qv and vb <= qv and ma <= 4 * va and mb <= 4 * vb
        total += len(paths)
    detail("reversal, tie currents, entropy budget and martingales:", total, "paths")


def gradient_checks():
    for d in range(2, 5):
        for R in (1, 2, 3) if d <= 3 else (1, 2):
            # Gradients of the cutoff on bonds incident to the origin.
            for x in product(range(-2 * R - 1, 2 * R + 2), repeat=d):
                dist = max(map(abs, x))
                origin = min(R, max(0, 2 * R - dist))
                weights = []
                for j, u in product(range(d), (-1, 1)):
                    v = list(x)
                    v[j] += u
                    weights.append(max(origin, min(R, max(0, 2 * R - max(map(abs, v))))))
                assert max(weights) - min(weights) <= 1
                assert sum(sorted(weights)[d:]) - sum(sorted(weights)[:d]) <= d
                assert not any(weights) or dist <= 2 * R
    for d in range(2, 7):
        for h in (2**i for i in (12, 20, 32, 64)):
            n = h * h
            N = n**d
            m = 4 * N * h
            L = m.bit_length()
            assert 2 ** (L - 1) <= m < 2**L and L <= (2 * d + 4) * h.bit_length()
            C = 32 * d * 3**d
            if h >= C * C * L:
                r = C
                while 4 * r * r * L <= h:
                    r *= 2
                R = (L + 4) * r
                assert r * r * L <= h < 4 * r * r * L and 5 * R < n
                a = (r // C) ** d
                assert F(a, 3 * r) == F(r ** (d - 1), 3 * C**d)
                assert R**2 > h // 4
                assert (2**d) * h * L < (10 * R) ** 2 * 2**d
            assert n // 4 >= 16 * d * h and N * h >= n
            assert 2 * d * h * 3 * 2 <= n // 4 and 2 * d * h * 2 <= n // 4
            assert 2 * (n - 1) * n ** (d - 1) <= 2 * N
    detail("cutoff losses, path length and scale arithmetic passed")


def shadow_checks():
    # All 1- and 2-ring orders on a lattice edge, all four omissions.
    x, y = (0, 0), (1, 0)

    def nbr(s):
        i, j = s
        return ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1))

    sites = sorted({x, y, *nbr(x), *nbr(y)})
    full = (1 << len(sites)) - 1
    words = range(full + 1)
    sizes = [bin(s).count("1") for s in words]

    def law(a):
        return [a**k * (1 - a) ** (len(sites) - k) for k in sizes]

    # a=b^(3/2) for each pair. Include b=1/4 and a=1/8.
    laws = []
    for r in (F(1, 2), F(3, 5), F(2, 3)):
        b = r * r
        a = r**3
        laws.append((a, b, law(a), law(b)))
    # Test the opposite bias power separately using p=w^2.
    upper = [(law(1 - w * w), law(1 - w)) for w in (F(4, 5), F(7, 8))]
    counts = improved = 0
    mixtures = [[] for _ in laws]
    for m in range(3):
        for schedule in product(list(product((x, y), range(4))), repeat=m):
            fx = set()
            fy = set()
            for w in words:
                val = {s: (w >> i) & 1 for i, s in enumerate(sites)}
                for center, omit in schedule:
                    val[center] = int(
                        sum(val[z] for i, z in enumerate(nbr(center)) if i != omit) >= 2
                    )
                if val[x]:
                    fx.add(w)
                if val[y]:
                    fy.add(w)
            for f, g in ((fx, fy), (fy, fx)):
                counts += 1
                diff = f - g
                shadow = set(diff)
                for i in range(len(sites)):
                    shadow |= {s | (1 << i) for s in shadow}
                mins = {
                    s
                    for s in f
                    if all(s ^ (1 << i) not in f for i in range(len(sites)) if (s >> i) & 1)
                }
                assert shadow <= (f)
                assert shadow == {w for w in words if any((s & w) == s for s in mins - g)}
                opposite = {s for s in words if any((s & v) == v for v in g - f)}
                lower = {full ^ s for s in opposite}
                assert diff == shadow & lower
                assert lower == {s for s in words if any((v & s) == s for v in diff)}
                improved += int(shadow != f)
                for low, high in upper:
                    assert sum(low[s] for s in lower) <= sum(high[s] for s in lower) ** 2
                for j, (a, b, wa, wb) in enumerate(laws):

                    def prob(event, mass):
                        return sum((mass[s] for s in event), F())

                    e = prob(diff, wa)
                    u = prob(shadow, wb)
                    z = prob(f, wb)
                    # Harris with the opposite down-set and conditional entropy.
                    down = prob(lower, wa)
                    assert e <= prob(shadow, wa) * down
                    assert e * e <= u**3 * down**2 <= z**3
                    mixtures[j].append((e, u, z, down))
                    if f == fx and schedule == ((x, 0),):
                        assert u == b * b and z == b * b * (3 - 2 * b)
                        assert e == a * a * (1 - a) and down == 1 - a
                        assert e * e == u**3 * down**2
                    if not schedule:
                        assert u == b and e == a * (1 - a)
    for rows in mixtures:

        def avg(fun):
            return sum(fun(*row) for row in rows) / len(rows)

        target = avg(lambda e, u, z, d: e)
        q = avg(lambda e, u, z, d: z)
        m2 = avg(lambda e, u, z, d: z * z)
        a1 = avg(lambda e, u, z, d: d * u)
        a2 = avg(lambda e, u, z, d: d * u * u)
        assert (
            target**2
            <= a1 * a2
            < avg(lambda e, u, z, d: u) * avg(lambda e, u, z, d: u * u)
            < q * m2
        )
        assert m2 > q * q
    assert improved and counts == 146
    detail("directed edge shadows:", counts, "cases,", improved, "strict upper-set reductions")


def planar_enclosures():
    # Build interval enclosures from
    # ordinary 4-connected components in both spin orientations.
    n = 4
    pts, edges, nb = graph(n, 2, False)
    lines = [[i for i, x in enumerate(pts) if x[j] == b] for j in (0, 1) for b in range(n)]
    cases = 0
    for mask in range(1 << len(pts)):
        cost = len(cut(mask, edges))
        uniform = [{(mask >> v) & 1 for v in line} for line in lines]
        if not all(any(len(g) == 1 for g in uniform[j : j + n]) for j in (0, n)):
            assert cost >= n
            continue
        signs = {next(iter(g)) for g in uniform if len(g) == 1}
        assert len(signs) == 1
        bg = signs.pop()
        defects = {i for i in range(len(pts)) if ((mask >> i) & 1) != bg}
        pending = defects.copy()
        rects = []

        def bounds(c):
            return tuple((min(pts[i][j] for i in c), max(pts[i][j] for i in c)) for j in (0, 1))

        def budget():
            return sum(b - a + 1 for rec in rects for a, b in rec)

        while pending:
            comp = {pending.pop()}
            stack = list(comp)
            while stack:
                v = stack.pop()
                for u in nb[v] & pending:
                    pending.remove(u)
                    comp.add(u)
                    stack.append(u)
            rects.append(bounds(comp))
            for j, (a, b) in enumerate(rects[-1]):
                assert len({pts[i][j] for i in comp}) == b - a + 1
        assert budget() <= cost
        while True:
            chosen = None
            for i, A in enumerate(rects):
                for j, H in enumerate(rects[:i]):
                    if sum(max(0, a - f, e - b) for (a, b), (e, f) in zip(A, H)) <= 2:
                        chosen = i, j
                        break
                if chosen:
                    break
            if not chosen:
                break
            before = budget()
            i, j = chosen
            A, H = rects.pop(i), rects.pop(j)
            rects.append(tuple((min(a, e), max(b, f)) for (a, b), (e, f) in zip(A, H)))
            assert budget() <= before
        area = sum((b - a + 1) * (f - e + 1) for (a, b), (e, f) in rects)
        assert 4 * area <= cost**2 and budget() + 2 * len(rects) <= 2 * cost
        assert all(
            any(all(a <= x <= b for x, (a, b) in zip(pts[i], rec)) for rec in rects)
            for i in defects
        )
        cases += 1
    for n in range(1, 32):
        m = n + 2
        cells, E, _ = graph(m, 2, True)
        spins = sum(1 << i for i, (x, y) in enumerate(cells) if x < 2 or y < 2)
        assert len(cut(spins, E)) == 4 * n
        assert F(n * n, 3 * m * m) / F(4 * n, m * m) == F(n, 12)
    detail(
        "planar edge budgets:", cases, "eligible masks among", 2**16, "and 31 periodic grids"
    )


def tag_checks():
    # Enumerate the random matchings independently of the single tag.
    for d in range(2, 6):
        for k in range(d, 2 * d + 1):
            l = 2 * d - k
            hits = [0] * k
            count = 0
            for matching in permutations(range(k), l):
                count += 1
                for i in matching:
                    hits[i] += 1
            assert all(F(h, count) == F(l, k) for h in hits)
            if k > d:
                assert F(l, k) <= F(d - 1, d + 1)
            if d == 2 and k > d:
                assert (k, l) in ((3, 1), (4, 0))
    # Work with an unnormalised ensemble of ALL initial disagreeing edges.
    # Track ordinary spin transitions and the non-killed proposed tag with
    # its survival weights separately. The latter must reconstruct the
    # spin mass on each individual edge at each time.
    n = 3
    pts, E, nb = graph(n, 2, True)
    N = len(pts)
    cuts = [set(cut(s, E)) for s in range(2**N)]
    for density in (F(1, 2), F(3, 4)):
        mu = {
            s: density ** (N - bin(s).count("1")) * (1 - density) ** bin(s).count("1")
            for s in range(2**N)
        }
        particles = {(s, e): mass for s, mass in mu.items() for e in cuts[s]}
        assert sum(particles.values()) == 4 * N * density * (1 - density)
        # Integer multiplicity c out of 2*N per transition.
        for step in range(2):
            nxt = defaultdict(F)
            follow = defaultdict(F)
            predicted = F()
            for s, mass in mu.items():
                for i in range(N):
                    k = sum(((s >> i) ^ (s >> j)) & 1 for j in nb[i])
                    for flip, c in (
                        (False, 2 if k < 2 else 1 if k == 2 else 0),
                        (True, 2 if k > 2 else 1 if k == 2 else 0),
                    ):
                        if c == 0:
                            continue
                        v = s ^ (1 << i) if flip else s
                        rate = F(c, 2 * N)
                        nxt[v] += mass * rate
                        born = cuts[v] - cuts[s]
                        removed = cuts[s] - cuts[v]
                        if flip:
                            assert len(born) == 4 - k and len(removed) == k
                            predicted += mass * rate * 2 * (k - 2)
                        for e in cuts[s]:
                            # Propose a uniform outgoing edge, multiply
                            # by the fractional survival of this step.
                            f = particles[s, e] * rate
                            if e not in removed:
                                follow[v, e] += f
                            elif born:
                                for z in born:
                                    follow[v, z] += f * F(len(born), k) / len(born)
            assert sum(nxt.values()) == 1
            assert sum(particles.values()) - sum(follow.values()) == predicted > 0
            assert follow == {(s, e): p for s, p in nxt.items() for e in cuts[s]}
            assert sum(follow.values()) == len(E) * sum(
                p for s, p in nxt.items() if 0 in cuts[s]
            )
            particles, mu = follow, nxt
    # Test geometric terminal-time comparison, no survival past infinity
    # assumed. The high-contact cap is checked using rational log bounds.
    for d in (2, 3, 4):
        b = 0 if d == 2 else 2 * d - 1  # twice the power on the logarithm
        for j in range(1, 40):
            weight2 = 2**j * (1 + j) ** b
            assert weight2 >= 2 * 2 ** (j - 1) * j**b
            discarded = F(d - 1, d + 1) ** (d * j)
            assert 2**j * discarded**2 <= F(1, 2**j)
            if d == 2:
                assert 2**j * F(1, 3) ** (2 * j) == F(2, 9) ** j
            assert (F(d + 1, d - 1)) ** d >= 1 + F(2 * d, d - 1) > 2
            assert weight2 <= 2 ** (j + 1) * (j + 2) ** b <= 2 ** (b + 1) * weight2
            assert 2 * (2**j - 1) < 2 ** (j + 1)
    assert 2 * log_bounds(3)[0] > log_bounds(2)[1]
    detail("edge label matching through d=5, two exact torus steps, contact caps passed")


def arm_checks():
    # Peel every connected set in the two small boxes, ignoring exterior
    # spins beyond its frozen opposite boundary.
    tests = 0
    for n, d in ((3, 2), (2, 3)):
        pts, E, nb = graph(n, d, False)

        def neighbors(x):
            for i, u in product(range(d), (-1, 1)):
                yield x[:i] + (x[i] + u,) + x[i + 1 :]

        for s in range(1, 1 << len(pts)):
            S = {x for i, x in enumerate(pts) if s >> i & 1}
            C = {min(S)}
            while True:
                A = C | ({y for x in C for y in neighbors(x)} & S)
                if A == C:
                    break
                C = A
            if C != S:
                continue
            D = {y for x in S for y in neighbors(x)} | S
            k = len(S)
            assert len(D) <= (2 * d + 1) * k
            live = set(S)
            # Oriented from inside to outside. Allow every possible
            # descendant of every label, not just its expected mass.
            edges = {(x, y) for x in S for y in neighbors(x) if y not in S}
            for x in sorted(S, reverse=True):
                gone = {(z, y) for z, y in edges if z == x}
                live.remove(x)
                born = {(y, x) for y in neighbors(x) if y in live}
                assert len(gone) >= d and len(gone) + len(born) == 2 * d
                assert len(gone) >= len(born)
                edges = (edges - gone) | born
                assert edges == {(z, y) for z in live for y in neighbors(z) if y not in live}
            assert not edges
            tests += 1
    # Check the exact integer scale choice, with a conservative 3 > e.
    for d in range(2, 8):
        for j in (1, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096):
            m = 0
            while (2 * 3 ** (2 * d + 1)) ** (m + 1) * factorial(m + 1) <= 2 ** (j // 2):
                m += 1
            assert (2 * 3 ** (2 * d + 1)) ** m * factorial(m) <= 2 ** (j // 2)
            assert (2 * 3 ** (2 * d + 1)) ** (m + 1) * factorial(m + 1) > 2 ** (j // 2)
            assert (2**j + 2 ** (j // 2)) ** 2 <= 4 * 2 ** (2 * j)
    detail("complete erasures, incident edge sets and scale choices:", tests)

    # Exact size-restricted events on adjacent outputs in a finite layer.
    # Check inclusion of new shadows in old, product bounds, and their
    # identification with connected witnesses independently of flood fill.
    n = 3
    pts, E, nb = graph(n, 2, True)
    N = len(pts)
    full = 2**N - 1
    x, y = 0, 1
    words = range(full + 1)
    a, b = F(1, 8), F(1, 4)
    ww = [
        [u ** bin(z).count("1") * (1 - u) ** (N - bin(z).count("1")) for z in words]
        for u in (a, b)
    ]

    def component(s, x):
        c = {x}
        while True:
            cc = c | {j for i in c for j in nb[i] if ((s >> x) ^ (s >> j)) & 1 == 0}
            if cc == c:
                return c
            c = cc

    def grow(x, h):
        groups = {frozenset([x])}
        for _ in range(1, h):
            groups = {A | {j} for A in groups for i in A for j in nb[i] - A}
        return [sum(1 << i for i in A) for A in groups]

    for order in ((), (x,), (y,), (x, y), (y, x)):

        def evolve(s):
            for i in order:
                val = int(sum((s >> j) & 1 for j in sorted(nb[i])[:3]) >= 2)
                s ^= (val ^ ((s >> i) & 1)) << i
            return s

        output = {s: evolve(s) for s in words}
        old_u = old_d = set(words)
        for h in (1, 2, 3, 4, 5):
            gx, gy = grow(x, h), grow(y, h)
            event = {
                s
                for s, z in output.items()
                if any(z & A == A for A in gx) and any(z & A == 0 for A in gy)
            }
            assert event == {
                s
                for s, z in output.items()
                if (z >> x) & 1
                and not (z >> y) & 1
                and min(len(component(z, x)), len(component(z, y))) >= h
            }
            U = set(event)
            D = set(event)
            for i in range(N):
                U |= {s | (1 << i) for s in U}
                D |= {s & ~(1 << i) for s in D}
            assert U & D == event and U <= old_u and D <= old_d
            old_u, old_d = U, D

            def pr(S, i):
                return sum((ww[i][s] for s in S), F())

            assert pr(event, 0) <= pr(U, 0) * pr(D, 0)
            assert pr(event, 0) ** 2 <= pr(U, 1) ** 3 * pr(D, 0) ** 2
    detail("two connected witnesses and nested shadows: 25 finite tables passed")


def continuous_checks():
    # An odd spatial median obtained from every single-neighbour omission
    # agrees at every threshold with the corresponding Boolean gate.
    grid = (F(0), F(1, 4), F(1, 2), F(3, 4), F(1))
    for d in (2, 3):
        for row in product(range(5), repeat=2 * d):
            medians = []
            for i in range(2 * d):
                odd = row[:i] + row[i + 1 :]
                med = sorted(odd)[d - 1]
                medians.append(med)
                for h in range(5):
                    assert (med <= h) == (sum(a <= h for a in odd) >= d)
            assert sorted(medians) == [sorted(row)[d - 1]] * d + [sorted(row)[d]] * d
    trials = 0
    # Exact sums of transformed increments over all threshold intervals.
    for X in product(range(5), repeat=5):
        history = [X[0]]
        chosen = list(X[1:])
        for omit in (2, 0, 3):
            history.append(sorted(chosen[:omit] + chosen[omit + 1 :])[1])
            chosen[omit] = history[-1]
        for power in (1, 3, 5):
            values = [(2 * z - 1) ** power for z in grid]
            Y = [values[z] for z in history]
            assert all(values[i] == -values[4 - i] for i in range(5))
            osc = tv = F()
            for i in range(4):
                weight = values[i + 1] - values[i]
                region = [v <= i for v in history]
                osc += weight * (any(region) and not all(region))
                tv += weight * sum((a <= i) != (X[0] <= i) for a in X[1:])
            assert osc == max(Y) - min(Y)
            assert tv == sum(abs(values[v] - Y[0]) for v in X[1:])
            trials += 1
    detail("continuous medians and transformed threshold sums:", trials)


def check_energy():
    planar_enclosures()
    spatial_checks()
    split_checks()
    chain_checks()
    gradient_checks()
    shadow_checks()
    tag_checks()
    arm_checks()
    continuous_checks()


# Boundary runs, entropy inequalities and time intervals
X, Y = (0, 0), (1, 0)
p = F(3, 5)
a = 1 - p


def nbr(z):
    i, j = z
    return ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1))


def cutoff(j):
    m = 0
    while 486 ** (m + 1) * factorial(m + 1) <= 2 ** (j // 2):
        m += 1
    return m


def first_contact():
    outer = (set(nbr(X)) | set(nbr(Y))) - {X, Y}
    assert len(outer) == 6
    # Given X minus, Y plus, the first of these eight rings is an
    # endpoint. The other six initial spins are still iid.
    live, oriented = [], []
    for z in (X, Y):
        hits = Counter()
        matched = actual = raw3 = weighted3 = F()
        for bits in product((0, 1), repeat=6):
            spins = {**dict(zip(sorted(outer), bits)), X: 1, Y: 0}
            mass = a ** sum(bits) * p ** (6 - sum(bits))
            old = [t for t in nbr(z) if spins[t] != spins[z]]
            new = [t for t in nbr(z) if spins[t] == spins[z]]
            k = len(old)
            hits[k] += mass
            for omit in nbr(z):
                post = int(sum(spins[t] for t in nbr(z) if t != omit) >= 2)
                if post == spins[z]:
                    matched += mass / 4
                else:
                    assert k >= 2
                    # Assign outgoing slots by an independent matching.
                    choices = list(permutations(old, len(new)))
                    other = Y if z == X else X
                    survival = F(sum(other in c for c in choices), len(choices))
                    assert survival == F(4 - k, k)
                    matched += survival * mass / 4
                    if k == 3:
                        raw3 += mass / 4
                        weighted3 += survival * mass / 4
                b = {**spins, z: post}
                if b[X] and not b[Y] and all(any(b[v] == b[u] for v in nbr(u)) for u in (X, Y)):
                    actual += mass / 4
        assert sum(hits.values()) == 1 and raw3 == 3 * weighted3 == hits[3]
        assert hits[3] == (F(54, 125) if z == X else F(36, 125))
        assert hits[4] == (F(27, 125) if z == X else F(8, 125))
        live.append(matched)
        oriented.append(actual)
    assert live == [F(62, 125), F(93, 125)] and sum(live) / 2 == F(31, 50)
    assert oriented == [a * a * (3 - a) * (1 - a**3) / 2, p * p * (3 - p) * (1 - p**3) / 2]
    assert a * p * (1 - F(1, 4) * (1 - sum(live) / 2)) == F(543, 2500)
    assert a * p * F(1, 4) * (1 - sum(live) / 2) == F(57, 2500)
    for side in (p, a):
        # Exact polynomial in t=exp(-u) for the number of unringed
        # opposite neighbours at the first endpoint ring.
        poly = Counter()
        for i in range(4):
            loss = (F(), F(), F(2, 3), F(1))[i]
            for j in range(4 - i):
                poly[i + j] += loss * comb(3, i) * comb(3 - i, j) * side ** (i + j) * (-1) ** j
            for other in range(4 - i):
                assert loss <= (F(), F(), F(2, 3), F(1))[i + other]
        assert poly[0] == poly[1] == 0 and poly[2] == 2 * side**2 and poly[3] == -(side**3)
    assert (p**2 + a**2) / 2 == F(13, 50) and (p**3 + a**3) / 5 == F(7, 125)
    assert a * p * (1 - F(13, 50) + F(7, 125)) == F(597, 3125)
    detail(
        "first contact: surviving tag",
        live,
        "mean",
        sum(live) / 2,
        "conditional pair after update",
        oriented,
        "strict factor 3",
    )
    # Releasing one exterior neighbour lets a boundary label escape.
    # C={X}. Y has X and (2,0) minus, other neighbours plus, and flips.
    field = {X, (2, 0)}
    assert sum(v in field for v in nbr(Y)) == 2
    field.add(Y)
    assert sum(v in field for v in nbr(X)) == 1
    field.remove(X)
    assert Y in field and (1, 1) not in field


def animals(root, m):
    levels = {frozenset([root])}
    for _ in range(m):
        levels = {c | {u} for c in levels for z in c for u in nbr(z) if u not in c}
    return levels


@lru_cache(None)
def basis(n):
    # One integer per coordinate of the truth table, bit j represents word j.
    full = (1 << (1 << n)) - 1
    cols = []
    for i in range(n):
        run = 1 << i
        bits = ((1 << run) - 1) << run
        for j in range(i + 1, n):
            bits |= bits << (1 << j)
        cols.append(bits)
    layers = [full]
    for col in cols:
        layers = [(b & (full ^ col)) | (c & col) for b, c in zip(layers + [0], [0] + layers)]
    assert sum(layers) == full
    return full, cols, layers


def counts(table, layers):
    return tuple(bin(table & lay).count("1") for lay in layers)


def prob(poly, r):
    n = len(poly) - 1
    return F(
        sum(
            c * r.numerator**i * (r.denominator - r.numerator) ** (n - i)
            for i, c in enumerate(poly)
        ),
        r.denominator**n,
    )


def root_bounds(q, k):
    unit = 10**18
    x, y = 0, unit
    while x + 1 < y:
        mid = (x + y) // 2
        if mid**k * q.denominator <= q.numerator * unit**k:
            x = mid
        else:
            y = mid
    lo, hi = F(x, unit), F(y, unit)
    assert lo**k <= q < hi**k
    return lo, hi


blo, bhi = root_bounds(a**4, 5)  # b=1-v, alpha=5/4
wlo, whi = root_bounds(p, 2)
assert a < blo < bhi < F(1, 2) and p < wlo < whi < 1


def truth(V, gx, gy, m, site=None, omit=None):
    args = [] if site is None else [u for u in nbr(site) if u != omit]
    labels = sorted((V - {site}) | set(args))
    n = len(labels)
    full, columns, layers = basis(n)
    col = dict(zip(labels, columns))
    out = {u: col[u] for u in V - {site}}
    if args:
        u, v, w = map(col.get, args)
        out[site] = (u & v) | (u & w) | (w & v)

    def all_in(A, s):
        b = full
        for t in A:
            b &= out[t] if s else full ^ out[t]
        return b

    def union(G, s):
        b = 0
        for A in G:
            b |= all_in(A, s)
        return b

    M = union(gx, 1)
    P = union(gy, 0)
    E = M & P
    # Test joint certificates separately, skipping intersecting ones.
    compatible = 0
    for A in gx:
        for B in gy:
            u = all_in(A, 1) & all_in(B, 0)
            if A & B:
                assert not u
            else:
                compatible |= u
    assert compatible == E

    # Independent m-step flood followed by a cardinality DP.
    def size_test(root, minus):
        allowed = {u: t if minus else full ^ t for u, t in out.items()}
        seen = {root: allowed[root]}
        for _ in range(m):
            new = seen.copy()
            for u, t in seen.items():
                for v in nbr(u):
                    if v in V:
                        new[v] = new.get(v, 0) | (t & allowed[v])
            seen = new
        at_least = [full] + [0] * (m + 1)
        for t in seen.values():
            for r in reversed(range(1, m + 2)):
                at_least[r] |= at_least[r - 1] & t
        return at_least[-1]

    assert M == size_test(X, True) and P == size_test(Y, False)
    U = D = E
    for i, t in enumerate(columns):
        U |= (U & (full ^ t)) << (1 << i)
        D |= (D & t) >> (1 << i)
    assert U & D == E and U & M == U and D & P == D

    def essential(f):
        return {labels[i] for i, t in enumerate(columns) if (f ^ (f >> (1 << i))) & (full ^ t)}

    overlap = essential(U) & essential(D)
    e, u, d = [counts(z, layers) for z in (E, U, D)]
    target = prob(e, a)
    A, B = prob(u, a), prob(d, a)
    assert target <= A * B and (target < A * B) == bool(overlap)
    lowU, lowD = prob(u, blo), prob(d, 1 - wlo)
    hiU, hiD = prob(u, bhi), prob(d, 1 - whi)
    assert lowU <= hiU <= bhi and lowD <= hiD <= 1
    if m:
        # An exact monomial attains equality and cannot be certified
        # by downward rounding b or w. Check its entire rank polynomial.
        def monomial(poly):
            k = next(i for i, c in enumerate(poly) if c)
            return poly == tuple(0 if i < k else comb(n - k, i - k) for i in range(n + 1))

        assert A**4 <= lowU**5 or monomial(u)
        assert B <= lowD**2 or monomial(d[::-1])
        assert target**4 <= (lowU * lowD**2) ** 3 * (lowU**2 * lowD**2)
    if m == 1 and not args:
        assert target == A * B == F(68796, 390625)
        assert not overlap
    if m == 1 and site == (0, 1) and omit == (-1, 1):
        assert overlap == {(1, 1)}
        assert target == F(3024, 15625) and A * B - target == a**4 * p**5
        assert A == a * (1 - p**4) and B == p * (1 - a**3)
        assert target == a * p * (a * (1 - a * a) + p * (1 - p**3))
    return n, target, bool(overlap), tuple((lowU**i * lowD**2, hiU**i * hiD**2) for i in (1, 2))


def add_I(row, n, r, c):
    # A row is a linear combination of J_k and L_k, the averages of
    # exp(-ks) and s exp(-ks) over the full shell. No underflow.
    if r == n:
        row[n, 1] += c / 4
    else:
        row[r, 0] += c / (4 * (n - r))
        row[n, 0] -= c / (4 * (n - r))


def endpoint_terms(row, T):
    # Antiderivative at both endpoints, keyed by exponent of exp(-T).
    out = defaultdict(F)
    for (r, b), c in row.items():
        for l in (1, 2):
            k = F(1, r) if b == 0 else F(l * T * r + 1, r * r)
            out[l * r] += (1 if l == 1 else -1) * c * k / T
    return {i: v for i, v in out.items() if v}


def check_kernel(n, r, T):
    # The coefficient of an individual marked ring solves
    # f'+n f=exp(-rs)/4 and f(0)=0. Then integrate by parts.
    coeff = defaultdict(F)
    add_I(coeff, n, r, F(1))
    deriv = defaultdict(F)
    for (k, i), c in coeff.items():
        deriv[k, i] += (n - k) * c
        if i:
            deriv[k, i - 1] += i * c
    assert {k: v for k, v in deriv.items() if v} == {(r, 0): F(1, 4)}
    assert sum(c for (k, i), c in coeff.items() if not i) == 0
    lhs = defaultdict(F)
    for k, c in endpoint_terms(coeff, T).items():
        lhs[k] += n * T * c
    for (k, i), c in coeff.items():
        lhs[2 * k] += c * (2 * T) ** i
        lhs[k] -= c * T**i
    assert {k: v for k, v in lhs.items() if v} == {r: F(1, 4 * r), 2 * r: F(-1, 4 * r)}


def shell_tests():
    assert [cutoff(j) for j in (17, 18, 37, 38, 59, 60)] == [0, 1, 1, 2, 2, 3]
    for j in (18, 38):
        T = 1 << j
        m = cutoff(j)
        gx, gy = animals(X, m), animals(Y, m)
        V = set().union(*gx, *gy)
        n = len(V)
        assert n == 2 * (m + 1) ** 2
        for z in V:
            assert min(abs(z[0]) + abs(z[1]), abs(z[0] - 1) + abs(z[1])) <= m
        raw = Counter(bool(A & B) for A in gx for B in gy)
        tables = [truth(V, gx, gy, m)]
        for site in sorted(V):
            for omit in nbr(site):
                tables.append(truth(V, gx, gy, m, site, omit))
        assert len(tables) == 1 + 4 * n
        freq = Counter((r, shared) for r, e, shared, c in tables[1:])
        assert any(shared for _, shared in freq)
        # Keep each C_i linear through integration. The nonlinear
        # interpolant is bounded above after integration by Holder.
        total, spin, u1, u2, h1, h2 = [defaultdict(F) for _ in range(6)]
        for i, (r, e, _, C) in enumerate(tables):
            if i:
                check_kernel(n, r, T)
            for row, val in zip(
                (total, spin, u1, u2, h1, h2), (F(1), e, C[0][0], C[1][0], C[0][1], C[1][1])
            ):
                if i:
                    add_I(row, n, r, val)
                else:
                    row[n, 0] += val

        # Certify signs of full-shell expressions for the no/one-ring
        # sector without evaluating any transcendental numbers.
        def pos(row):
            b = endpoint_terms(row, T)
            k = min(b)
            assert b[k] > 0 and b[k] * 2 ** min(128, T) > sum(abs(v) for v in b.values())

        for row in (total, spin, u1, u2, h1, h2):
            pos(row)
        for L, H in ((spin, total), (u1, h1), (u2, h2), (h2, h1)):
            pos({k: H[k] - L[k] for k in set(H) | set(L)})
        # Verify conditional interpolation for every positive mixture
        # group in the table. No cancellations of signed coefficients.
        for r in {z[0] for z in tables}:
            group = [(e, c) for rr, e, _, c in tables if rr == r]
            assert sum(e for e, c in group) ** 4 <= sum(c[0][0] for e, c in group) ** 3 * sum(
                c[1][0] for e, c in group
            )
        # Regression values for the exact integrated formula for the first two sectors.
        keys = [(n - 1, 0), (n, 0), (n, 1), (n + 1, 0), (n + 2, 0)]
        expect = {
            18: [
                F(3942, 15625),
                F(12000951, 19531250),
                F(5868, 15625),
                -F(252693, 390625),
                -F(854001, 19531250),
            ],
            38: [
                F(7399718172, 6103515625),
                -F(29338473267, 152587890625),
                F(3696183144, 6103515625),
                -F(5078097846, 6103515625),
                -F(5733966483, 152587890625),
            ],
        }
        assert dict(spin) == dict(zip(keys, expect[j]))
        assert (raw[False], raw[True], sum(k for (r, b), k in freq.items() if b)) == (
            (9, 7, 12) if m == 1 else (126, 198, 66)
        )
        assert F(12, 25 * T) * 2 ** (j // 2) * (j + 1) ** 2 < 1
        assert (2 * m + 2) < n
        # True bound for residual small sizes, not a calculation of large ones.
        for k in range(1, m + 1):
            assert 4 - (k - 1) >= 3
        detail(
            "shell",
            j,
            "m",
            m,
            "spatial pairs (disjoint/overlap)",
            raw[False],
            raw[True],
            "one-ring (active count, shared support):",
            dict(sorted(freq.items())),
        )
        detail(
            "  exact shell spin sector (rate,power)->coefficient:",
            {k: str(v) for k, v in sorted(spin.items()) if v},
        )
        # Coefficients using the positive kernel basis, grouped
        # by the size of the active set. Round outward, never cancel terms.
        groups = [tables[:1]] + [
            [z for z in tables[1:] if z[0] == r] for r in range(n - 1, n + 3)
        ]
        scale = 10**8
        for i in (0, 1):
            boxes = []
            for group in groups:
                lo, hi = [sum(z[3][i][k] for z in group) * scale for k in range(2)]
                assert hi >= lo > 0 and hi - lo < 1
                boxes.append((lo // 1, -((-hi) // 1)))
            certified = {
                (18, 0): [24219783, 144113386, 203097259, 351080886, 48604655],
                (18, 1): [10004462, 53719593, 87275378, 149187331, 20046554],
                (38, 0): [22620680, 709775869, 362976861, 498960813, 45240548],
                (38, 1): [8750912, 280706961, 140803246, 193497831, 17497799],
            }
            assert boxes == [(z, z + 1) for z in certified[j, i]]
            detail(
                "  C_%d integrated coefficients x10^8 [J_n, K_(n,r) for r=n-1..n+2]:" % (i + 1),
                boxes,
            )
        detail("  only zero and one active ring evaluated here")


def face_checks():
    # Exhaustively test components in nested half-spaces and all their
    # exposed runs. The chosen sign is one, exterior zero. Complementing
    # every input tests the other sign. Last coordinate is the tangent.
    tested = paths = 0
    bad = 0
    for n, d in ((4, 2), (2, 3), (2, 4)):
        pts = list(product(range(n), repeat=d))
        N = len(pts)
        ids = {z: i for i, z in enumerate(pts)}

        def move(i, j, s):
            z = pts[i]
            return ids.get(z[:j] + (z[j] + s,) + z[j + 1 :], N)

        B = [
            sum(1 << v for v in (move(i, j, s) for j in range(d) for s in (-1, 1)) if v < N)
            for i in range(N)
        ]
        # Translate a set of roots into a mask and count independently.
        rows = [((1 << n) - 1) << (i * n) for i in range(N // n)]
        fwd = [
            sum(1 << v for v in (move(i, j, 1) for j in range(d - 1)) if v < N)
            for i in range(N)
        ]
        rank = [bin(i).count("1") for i in range(1 << N)]
        masks = [sum(1 << i for i, t in enumerate(pts) if t[0] >= v) for v in range(n)]

        def bits(S):
            while S:
                u = S & -S
                yield u.bit_length() - 1
                S -= u

        def flood(S, i):
            C = Q = 1 << i
            while Q:
                u = Q & -Q
                Q -= u
                new = B[u.bit_length() - 1] & S & ~C
                Q |= new
                C |= new
            return C

        def runs(S):
            while S:
                i = (S & -S).bit_length() - 1
                k = i
                while k < N and k // n == i // n and S >> k & 1:
                    k += 1
                run = ((1 << (k - i)) - 1) << i
                yield i, run
                S ^= run

        used = set()
        for s in range(1, 1 << N):
            caps = {}
            for i, run in runs(s):
                if any(fwd[v] & s for v in bits(run)):
                    continue
                caps[i] = run
                ell = rank[run]
                state = s
                for j in range(ell):
                    v = i + j
                    opp = 2 * d - rank[B[v] & state]
                    assert opp >= d
                    remaining = next(
                        h
                        for h in range(1, n + 1)
                        if (v + h) // n != v // n or not state >> (v + h) & 1
                    )
                    assert remaining == ell - j
                    key = (state, v, ell)
                    assert key not in used
                    used.add(key)
                    assert s == state ^ (((1 << j) - 1) << (v - j))
                    paths += 1
                    if opp > d:
                        break
                    state ^= 1 << v
                else:
                    raise AssertionError("missed strict flip")
            groups = defaultdict(list)
            for i in bits(s):
                S = flood(s & masks[pts[i][0]], i)
                highest = rows[(S.bit_length() - 1) // n] & S
                h = (highest & -highest).bit_length() - 1
                assert h in caps and caps[h] & S == caps[h]
                groups[h].append((rank[S], S, i))
                tested += 1
            for h, group in groups.items():
                prior = 0
                for j, (k, S, i) in enumerate(sorted(group), 1):
                    assert prior & S == prior and j <= k and rank[caps[h]] <= k
                    prior = S
                if len(group) > rank[caps[h]]:
                    bad += 1
        # The number of roots can be larger than the length of their cap.
        assert used
    assert bad
    for L in range(1, 241):
        assert sum(F(1, max(L, i) ** 3) for i in range(1, 501)) <= F(3, 2 * L * L)
        assert 1 + F(1, 2 * L) <= F(3, 2)
        # For r>=2, (r-1)^(-1/2)-r^(-1/2) >= 1/(2r^(3/2)).
        if L >= 2:
            assert 4 * L**3 >= (L - 1) * (2 * L + 1) ** 2
        # i^(-1/2) <= 2(sqrt(i)-sqrt(i-1)).
        assert 4 * L * (L - 1) <= (2 * L - 1) ** 2
    detail(
        "nested half-space roots, reversible-or-strict steps, nontrivial multiplicities:",
        tested,
        paths,
        bad,
    )


def entropy_checks():
    pts, E, adj = graph(3, 2, True)
    N = len(pts)
    energy = [len(cut(v, E)) for v in range(1 << N)]
    trials = 0
    for T in (2, 16, 512):
        logT = log_bounds(T)
        for q in (F(2, 5), F(1, 2), F(7, 10)):
            # Positive, nonstationary law with interactions. Give each
            # state a square weight for exact Dirichlet-form arithmetic.
            base = [
                q ** bin(s).count("1")
                * (1 - q) ** (N - bin(s).count("1"))
                * (2 + energy[s] + (s & 1))
                for s in range(1 << N)
            ]
            Z = sum(b * b for b in base)
            mass = [b * b / Z for b in base]
            diff = [F() for x in mass]
            tie_diff = [F() for x in mass]
            S = D = delta = F()
            for s, w in enumerate(mass):
                for i in range(N):
                    v = s ^ (1 << i)
                    loss = energy[s] - energy[v]
                    if loss < 0:
                        continue
                    flow = w if loss else w / 2
                    diff[v] += flow
                    diff[s] -= flow
                    if loss:
                        S += w
                        delta += loss * w
                    else:
                        tie_diff[v] += w
                        tie_diff[s] -= w
                        D += (base[s] - base[v]) ** 2 / Z
            assert (
                sum(diff) == 0
                and sum(x * y for x, y in zip(diff, energy)) == -delta
                and delta >= 2 * S
            )
            hlow = sum(-z * log_bounds(x)[z > 0] for z, x in zip(diff, mass))
            assert hlow + logT[0] * delta + F(N, T * T) >= D
            for gamma in (F(1, 7), F(3, 4), F(1)):
                deriv = [u + (gamma - F(1, 2)) * v for u, v in zip(diff, tie_diff)]
                low = sum(-z * log_bounds(x)[z > 0] for z, x in zip(deriv, mass))
                assert low + logT[0] * delta + F(N, T * T) >= 2 * gamma * D
            Hhi = sum(-x * log_bounds(x)[0] for x in mass)
            assert Hhi - logT[0] * sum(x * y for x, y in zip(mass, energy)) <= log_bounds(2)[
                0
            ] + F(2 * N, T)
            # Direct cap cost on all torus states, nonwrapping lengths 1,2.
            charge = F()
            for s, w in enumerate(mass):

                def bit(i, j):
                    return s >> (3 * (i % 3) + j % 3) & 1

                for i, j in pts:
                    sign = bit(i, j)
                    if bit(i, j - 1) == sign:
                        continue
                    ell = 1 + int(bit(i, j + 1) == sign)
                    if all(bit(i + 1, j + k) != sign for k in range(ell)):
                        charge += w / ell**2
            assert charge <= 4 * (S + D)
            trials += 1
    # Scale recursion. For d>=2 the ratio of a_{j+1}/a_j is <=2^d.
    for d in range(2, 9):
        for j in (2, 3, 10, 20, 40, 60, 80, 128, 192, 256, 512):
            T = 2**j
            K = 144 * d * d * 2 ** (d + 2)
            r = 0
            while (1 << (3 * r + 3)) * K * (1 + j) <= T:
                r += 1
            M = 1 << r
            if K * (1 + j) <= T:
                assert K * (1 + j) * M**3 <= T < 8 * K * (1 + j) * M**3
                assert 144 * d * d * (1 + j) * M**3 * 2**d * 4 <= T
            assert 2 * (j + 2) ** (2 * d - 1) <= 4**d * (j + 1) ** (2 * d - 1)
            if d == 2 and j >= 60:
                assert M > cutoff(j)
    for j, m in [(18, 1), (38, 91), (60, 12705), (80, 1174331), (128, 65902580892)]:
        assert m**3 * 9216 * (j + 1) <= 2**j < (m + 1) ** 3 * 9216 * (j + 1)
    assert trials == 9
    print(f"Entropy, energy derivatives and cap weights: {trials} cases")


def history_test():
    pts, E, nb = graph(3, 2, True)
    goal = E.index((0, 1))
    N = len(pts)
    full = (1 << N) - 1
    words = range(full + 1)
    edges = [set(cut(s, E)) for s in words]

    # At cutoff one, all coordinate half-spaces have a companion
    # precisely when there are at least two same-sign neighbours.
    def good(s, e):
        for u in E[e]:
            aligned = {v for v in nb[u] if not ((s >> u) ^ (s >> v)) & 1}
            assert all(aligned - {v} for v in nb[u]) == (len(aligned) >= 2)
            if len(aligned) < 2:
                return False
        return True

    flags = [{e for e in edges[s] if good(s, e)} for s in words]
    # Six equal subintervals in a single earlier window, then two
    # further updates. The artificial times are only for finite identities.
    orders = [(0, 1, 4, 8, 2, 5, 0, 1), (3, 7, 6, 4, 2, 1, 0, 5), (5, 6, 0, 3, 8, 4, 7, 1)]
    mixed = lost = checks = sectors = 0
    for ordno, order in enumerate(orders):
        hist = {}
        final = set()
        residual = F()
        avg = F()
        for s in words:
            mass = a ** bin(s).count("1") * p ** (N - bin(s).count("1"))
            v = s
            path = []
            # Forward unnormalised mass of all initial tags.
            tags = Counter({(e, 0, 0): F(1) for e in edges[s]})
            for step, i in enumerate(order):
                omit = sorted(nb[i])[(ordno + step) % 4]
                bit = int(sum((v >> z) & 1 for z in nb[i] - {omit}) >= 2)
                z = v ^ ((bit ^ ((v >> i) & 1)) << i)
                gone, new = edges[v] - edges[z], edges[z] - edges[v]
                path.append((v, gone, new))
                nxt = Counter()
                for (e, b, c), w in tags.items():
                    b += int(step < 6 and e not in flags[v])
                    if e not in gone:
                        nxt[e, b, c] += w
                    elif new:
                        mult = F(len(new), len(gone))
                        for f in new:
                            nxt[f, b, c + int(mult < 1)] += w * mult / len(new)
                v, tags = z, nxt
                assert sum(tags.values()) == len(edges[v])
            # Independent backward parent sampling. Check the full
            # joint histogram of time spent bad and strict contacts.
            for e in edges[v]:
                rev = Counter({(e, 0, 0): F(1)})
                for step in reversed(range(len(path))):
                    state, gone, new = path[step]
                    nxt = Counter()
                    for (f, b, c), w in rev.items():
                        for t in gone if f in new else {f}:
                            val = w / len(gone) if f in new else w
                            nxt[
                                t,
                                b + int(step < 6 and t not in flags[state]),
                                c + int(f in new and len(gone) == 3),
                            ] += val
                    rev = nxt
                law = Counter()
                for (t, b, c), w in rev.items():
                    law[b, c] += w
                assert sum(law.values()) == 1
                assert law == {(b, c): w for (t, b, c), w in tags.items() if t == e}
                checks += 1
                if e != goal or not v & 1 or e not in flags[v]:
                    continue
                final.add(s)
                H = sum((w for (b, c), w in law.items() if b <= 2 and c < 2), F())
                hist[s] = H
                mixed += int(0 < H < 1)
                lost += int(H == 0)
                assert 1 - H <= sum(w * (F(b, 3) + int(c >= 2)) for (b, c), w in law.items())
                avg += mass * H
                residual += mass * (1 - H)
        if ordno == 2:
            assert (residual, avg) == (F(37206, 1953125), F(70794, 1953125))
            assert len(final) == 24 and set(hist.values()) == {0, F(1, 2), 1}
        else:
            assert not final and residual == avg == 0

        def closures(A):
            U, D = set(A), set(A)
            for i in range(N):
                U |= {t | (1 << i) for t in U}
                D |= {t & ~(1 << i) for t in D}
            return U, D

        oldU, oldD = closures(final)

        def poly(A):
            counts = Counter(bin(t).count("1") for t in A)
            return tuple(counts[k] for k in range(N + 1))

        levels = sorted({F(), F(1), *hist.values()})
        integral = F()
        for lo, hi in zip(levels, levels[1:]):
            A = {s for s, v in hist.items() if v >= hi}
            U, D = closures(A)
            assert A <= U & D and U <= oldU and D <= oldD
            oldU, oldD = U, D
            target = prob(poly(A), a)
            integral += (hi - lo) * target
            assert target <= prob(poly(U), a) * prob(poly(D), a)
            assert target**4 <= prob(poly(U), blo) ** 5 * prob(poly(D), 1 - wlo) ** 8
            sectors += 1
        assert integral == avg and avg + residual == prob(poly(final), a)
    assert (checks, mixed, lost, sectors) == (5728, 3, 8, 4)
    # Relative cost of the earlier windows, squared to work
    # with integers. For k<=j<3k, (1+j)/(1+k)<=3.
    for k in range(1, 140):
        for j in range(k + 1, 3 * k + 2):
            B = 2 ** (3 * k)
            den = 2**j * (1 + k) ** 10
            if B < den:
                continue
            assert j < 3 * k and (1 + j) <= 3 * (1 + k)
            lo, hi = 0, 1 << k
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                if mid**6 * den <= B:
                    lo = mid
                else:
                    hi = mid
            assert lo**6 * den <= B < hi**6 * den
            assert 2 ** (j - k) * lo**6 * (1 + k) ** 4 * (1 + k) ** 6 <= 2 ** (2 * k)
    detail(
        "forward/backward histograms, mixed/zero weights, threshold intervals:",
        checks,
        mixed,
        lost,
        sectors,
    )


def restart_test():
    # A full layer of all 512 states, one further ring at each possible
    # site. Eligibility depends on the previous layer, with fractional
    # admission allowed. Test mass loss before averaging.
    pts, E, nb = graph(3, 2, True)
    N = len(pts)
    cases = 0
    for s in range(1 << N):
        old = set(cut(s, E))
        for z in range(N):
            k = sum((s >> z ^ s >> v) & 1 for v in nb[z])
            if k < 2:
                continue
            new = set(cut(s ^ (1 << z), E))
            gone, born = old - new, new - old
            assert len(gone) == k and len(born) == 4 - k
            weights = {e: F((s + e) % 4, 3) for e in old}
            high = sum(weights[e] for e in gone if k >= 3)
            moved = F()
            for e in old:
                survival = F(4 - k, k) if e in gone else F(1)
                moved += survival
            assert moved == len(new)
            assert len(old) - moved >= F(2, 3) * high
            cases += 1
    for d in range(2, 11):
        r = F(d - 1, d + 1)
        count = 1 if d == 2 else d
        assert r**count <= F(1, 3)
        # Coefficient on B_(j-1) is <= 2^(-d-3)/3.
        assert F(2, 3) * F(10, 7) + F(1, 3) * F(10, 7) ** 2 * F(1, 2 ** (d + 3)) < F(39, 40)
        assert 2 < F(10, 7) ** 2
        assert 2 * F(10002, 10001) ** (2 * d + 3) < F(10, 7) ** 2
        for shift, normal in product(range(5), range(d)):
            at = lambda j, s: (shift + (normal == j) * s) % 5 < 3
            assert sum(at(j, v) == at(0, 0) for j, v in product(range(d), (-1, 1))) >= 2 * d - 1
            assert any(at(j, 1) == at(j, -1) == at(0, 0) for j in range(d))
        assert sum(x < 3 for x in range(5)) == 3
        assert sum((x < 3) != ((x + 1) % 5 < 3) for x in range(5)) == 2
    detail("restart loss for fractional eligibility, contraction and slabs:", cases)


def check_boundaries():
    first_contact()
    shell_tests()
    face_checks()
    history_test()
    restart_test()


# Majority functions, rectangular covers and finite histories
def maj(*bits):
    assert len(bits) % 2
    return int(2 * sum(bits) > len(bits))


def reset(k, coin):
    return int(k > 2 or (k == 2 and coin))


def controls():
    # Every binary local neighbourhood through degree twelve.
    total = 0
    for d in range(1, 7):
        for b in product((0, 1), repeat=2 * d):
            n = sum(maj(*(b[:j] + b[j + 1 :])) for j in range(2 * d))
            assert n == (2 * d if sum(b) > d else d if sum(b) == d else 0)
            total += 1
    detail("neighbourhoods, omission law:", total)
    for p, expected in ((F(1, 2), (F(1, 2), F(41, 64))), (F(3, 4), (F(5, 32), F(241, 1024)))):
        for m, answer in zip((1, 3), expected):
            val = F()
            for b in product((0, 1), repeat=4):
                weight = p ** sum(b) * (1 - p) ** (4 - sum(b))
                for coins in product((0, 1), repeat=m):
                    if any(not reset(sum(b), c) for c in coins):
                        val += weight / 2**m
            terms = [comb(4, k) * p**k * (1 - p) ** (4 - k) for k in range(5)]
            assert val == answer == sum(terms[:2]) + (1 - F(1, 2**m)) * terms[2]
    assert F(41, 64) != 1 - F(1, 2) ** 3
    # Exact biased tensor expansion using the unnormalised (bit-p) basis.
    for shared, expected in (
        (True, (F(459, 512), F(135, 128))),
        (False, (F(1863, 2048), F(513, 512))),
    ):
        n = 6 if shared else 7
        truth = {}
        for b in product((0, 1), repeat=n):
            x, a, b1, c, d, w = b[:6]
            y = x if shared else b[6]
            truth[b] = maj(maj(x, a, b1), maj(y, c, d), w)
        for p in (F(1, 2), F(3, 5), F(3, 4), F(15, 16)):
            v = p * (1 - p)
            mean = deriv = piv = F()
            coeff = defaultdict(F)
            for b, bit in truth.items():
                weight = p ** sum(b) * (1 - p) ** (n - sum(b))
                assert bit + truth[tuple(1 - t for t in b)] == 1
                mean += weight * bit
                deriv += weight * bit * (sum(b) - n * p) / v
                for i in range(n):
                    delta = truth[b[:i] + (1,) + b[i + 1 :]] - truth[b[:i] + (0,) + b[i + 1 :]]
                    assert delta in (0, 1)
                    piv += weight * delta
                if bit:
                    # Each monomial occurs once, in increasing mask order.
                    vals = [weight]
                    for x in b:
                        vals += [a * (x - p) for a in vals]
                    for mask, value in enumerate(vals):
                        coeff[mask] += value
            var = mass = F()
            for mask, c in coeff.items():
                if mask:
                    j = bin(mask).count("1")
                    var += c * c / v**j
                    mass += j * c * c / v**j
            assert mean >= p and var == mean * (1 - mean) >= p * (1 - mean)
            assert deriv == piv and mass == v * piv >= var
            if p == F(3, 4):
                assert (mean, deriv) == expected
        detail("shared" if shared else "split", *expected)
    # Fixed-sign gate, replica calculation and actual-entry distinction.
    probs = []
    for coin in (0, 1):
        tab = [reset(sum(b), coin) for b in product((0, 1), repeat=4)]
        prob = F(sum(tab), 16)
        assert F(sum(x != y for x in tab for y in tab), 512) == prob * (1 - prob)
        probs.append(prob)
    assert probs == [F(5, 16), F(11, 16)]
    assert sum(p * (1 - p) for p in probs) / 2 == F(55, 256)
    for k, old, coin in product(range(5), (0, 1), (0, 1)):
        out = reset(k, coin)
        entry, exit_ = int(old and not out), int(not old and out)
        assert entry - exit_ == (1 - out) - (1 - old)
        assert entry <= 1 - out
    # An annulus with a known site omitted cannot decide a projection.
    assert maj(0) != maj(1)
    # Small all-plus tie sweeps, allowing the worst exterior (zero).
    for side in (2, 3, 4):
        # A contiguous square of stable plus blocks and one block supporting
        # each added strip. Test it from every possible anchoring corner.
        for seed in product(range(side), repeat=2):
            for choice in range(side):
                sx, sy = seed
                active = {(sx, sy)}
                xs, ys = {sx}, {sy}
                while len(xs) < side:
                    ny = min(ys) - 1 if min(ys) > 0 else max(ys) + 1
                    active.add((sorted(xs)[choice % len(xs)], ny))
                    ys.add(ny)
                    nx = min(xs) - 1 if min(xs) > 0 else max(xs) + 1
                    active.add((nx, sorted(ys)[choice % len(ys)]))
                    xs.add(nx)
                grid = {
                    (2 * x + i, 2 * y + j)
                    for x, y in active
                    for i, j in product(range(2), repeat=2)
                }
                for _ in range(4 * side * side + 1):
                    old = set(grid)
                    for z in product(range(2 * side), repeat=2):
                        if sum(w in grid for w in adj(z)) >= 2:
                            grid.add(z)
                        else:
                            grid.discard(z)
                    if old == grid:
                        break
                assert len(grid) == 4 * side * side


def adj(z):
    i, j = z
    return ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1))


def box(rect):
    x, X, y, Y = rect
    return set(product(range(x, X + 1), range(y, Y + 1)))


def hull(a, b):
    return min(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3])


def semi(a):
    return a[1] - a[0] + a[3] - a[2] + 2


def distance(a, b):
    return max(0, b[0] - a[1], a[0] - b[1]) + max(0, b[2] - a[3], a[2] - b[3])


def geometry():
    vertices = list(product(range(4), repeat=2))
    ns = {z: set(adj(z)) for z in vertices}
    for mask in range(1 << 16):
        points = {z for j, z in enumerate(vertices) if (mask >> j) & 1}
        k = len(points)
        rects = [(x, x, y, y) for x, y in sorted(points)]
        while True:
            pair = next(
                ((a, b) for a, b in combinations(rects, 2) if distance(a, b) <= 2), None
            )
            if pair is None:
                break
            a, b = pair
            h = hull(a, b)
            assert semi(h) <= semi(a) + semi(b)
            rects.remove(a)
            rects.remove(b)
            rects.append(h)
        cover = set().union(*(box(a) for a in rects))
        assert points <= cover and len(cover) <= k * k and sum(map(semi, rects)) <= 2 * k
        assert sum(semi(a) + 2 for a in rects) <= 4 * k
        assert all(len(ns[z] & cover) <= 1 for z in set(vertices) - cover)
        # Independent two-neighbour closure, stronger than containment here.
        filled = points.copy()
        while True:
            new = {z for z in vertices if len(ns[z] & filled) >= 2} - filled
            if not new:
                break
            filled.update(new)
        assert filled == cover
    detail("complete 4 by 4 covers and independent closures:", 1 << 16)


def ideals(m):
    # Boundary word with m horizontal and m vertical steps.
    for positions in combinations(range(2 * m), m):
        rows = tuple(m + i - p for i, p in enumerate(positions))
        yield frozenset((i, j) for j, w in enumerate(rows, 1) for i in range(1, w + 1))


def moves(D):
    additions = set()
    removals = set()
    edge = {(1, 1)}
    for i, j in D:
        edge.update(((i + 1, j), (i, j + 1)))
        if (i + 1, j) not in D and (i, j + 1) not in D:
            removals.add((i, j))
    for i, j in edge - D:
        if (i == 1 or (i - 1, j) in D) and (j == 1 or (i, j - 1) in D):
            additions.add((i, j))
    return additions, removals


def corners():
    count = 0
    for m in range(1, 8):
        states = set(ideals(m))
        assert len(states) == comb(2 * m, m)
        for D in states:
            count += 1
            ap, rm = moves(D)
            assert len(ap) == len(rm) + 1 and len(ap) + len(rm) <= 2 * m + 1
            heights = {r: abs(r) + 2 * sum(i - j == r for i, j in D) for r in range(-m, m + 1)}
            delta = defaultdict(int)
            for z in product(range(1, m + 1), repeat=2):
                i, j = z
                k = sum(a == 0 or b == 0 or (a, b) in D for a, b in adj(z))
                assert k <= 2 if z not in D else k >= 2
                assert (k == 2) == (z in ap | rm)
                if k == 2:
                    assert D ^ {z} in states
                    delta[i - j] += 1 if z in ap else -1
            assert heights[-m] == heights[m] == m
            assert (heights[0] >= 2 * ((m + 1) // 2)) == (((m + 1) // 2, (m + 1) // 2) in D)
            for r in range(1 - m, m):
                assert 2 * delta[r] == heights[r - 1] + heights[r + 1] - 2 * heights[r]
            trimmed = {(i - 1, j - 1) for i, j in D if min(i, j) > 1}
            if any(max(z) == m for z in D):
                assert len(D) - len(trimmed) >= m
                assert all(max(z) < m for z in trimmed)
    detail("diagrams, rates, height generators, trims:", count)


SIGNS = tuple(product((-1, 1), repeat=2))


def embed(r, sign, z):
    return (sign[0] * (r + 1 - z[0]), sign[1] * (r + 1 - z[1]))


def masks():
    # Check all possible corners of arm <3 at the minimum allowed radius 2L.
    L = 3
    r = 2 * L
    Q = box((-r, r, -r, r))
    core = box((-L, L, -L, L))
    edge = box((-r - 1, r + 1, -r - 1, r + 1)) - Q
    ns = {z: set(adj(z)) for z in Q}
    trials = 0
    for shapes in product(tuple(ideals(L - 1)), repeat=4):
        inside = set()
        possible = set()
        for sign, D in zip(SIGNS, shapes):
            inside.update(embed(r, sign, z) for z in D)
            ap, rm = moves(D)
            possible.update(embed(r, sign, z) for z in ap | rm)
        E = inside | edge
        assert not E & core
        # Enumerate *both* signs at every site by local majority counts.
        for z in Q:
            k = len(ns[z] & E)
            assert (z in possible) == (k == 2)
            for c in (0, 1):
                after = c if z in possible else int(z in E)  # minus indicator
                assert after == reset(k, c)
        trials += 1
    detail("four simultaneous corner diagrams:", trials)
    # Actual mixed masks, inside islands and large displacements, one corner.
    tested = absorbed = 0
    for D in ideals(3):

        def outside(z, shift=0):
            i, j = z[0] - shift, z[1] - shift
            return i <= 0 or j <= 0 or (i, j) in D

        close = {
            (i, j)
            for i, j in product(range(1, 10), repeat=2)
            if any(
                outside((i + a, j + b))
                for a, b in product(range(-2, 3), repeat=2)
                if abs(a) + abs(b) <= 2
            )
        }
        ap, rm = moves(D)
        for x, y, w, b in product(range(1, 8), range(1, 8), range(1, 4), range(1, 4)):
            B = box((x, x + w - 1, y, y + b - 1))
            if B & close:
                assert all(outside(z, w + b + 2) for z in B)
                absorbed += 1
            else:
                for z in (set().union(*(set(adj(v)) for v in B)) | ap | rm) - B:
                    k = sum(outside(v) or v in B for v in adj(z))
                    assert (k == 2) == (z in ap | rm)
                    if z not in D and not outside(z):
                        assert k <= 2
                tested += 1
    assert tested and absorbed
    detail("separated and absorbed rectangles:", tested, absorbed)
    # Leaving a one-site gap between a frozen minus and a half-plane is unsafe.
    assert sum(i <= 0 or (i, j) == (2, 1) for i, j in adj((1, 1))) == 2


def arithmetic():
    # Normalise h/R^2 <= 1/64. Variance bound 4Lh=Rh, loss L^2-2h.
    assert F(1, 16) - 2 * F(1, 64) == F(1, 32)
    assert 32**2 == 1024
    assert (16 + F(1, 4)) * (2 + F(1, 32)) ** 2 <= 72
    assert 2048 / (1 - F(1, 4)) == F(8192, 3)
    assert 72 * (36 + F(8192, 3 * 32**2)) < 3000
    assert F(1, 4) + F(3, 4) * F(1, 3) == F(1, 2)
    for n in range(1, 129):
        m = 8 * n
        assert 2 * m * m == 128 * n * n and m // 4 == 2 * n
        assert 1 - F(n * n, (n + 2) ** 2) <= F(4, n)
        for x in range(-m + 1, m):
            assert F((x + 1) ** 2 + (x - 1) ** 2, 2) - x * x == 1
    for n in range(1, 13):

        def strip(z):
            return any(k % (n + 2) in (0, 1) for k in z)

        assert all(
            sum(strip(v) for v in adj(z)) >= 3
            for z in product(range(n + 2), repeat=2)
            if strip(z)
        )
    detail("scale, stopping, averaging, walk and grid constants passed")


def fair_test():
    # For n<=6 consider a deterministic query order stopped as soon as
    # the output is decided, and random cyclic rotations of that order.
    gates = [
        (1, lambda v: v[0]),
        (3, lambda v: maj(*v)),
        (5, lambda v: maj(*v)),
        (6, lambda v: maj(maj(*v[:3]), maj(v[0], v[3], v[4]), v[-1])),
    ]
    for n, gate in gates:
        words = list(product((0, 1), repeat=n))
        truth = {b: 2 * gate(b) - 1 for b in words}
        assert sum(truth.values()) == 0
        spectrum = {}
        for k in range(1, n + 1):
            for S in combinations(range(n), k):
                total = 0
                for b in words:
                    term = truth[b]
                    for i in S:
                        term *= 2 * b[i] - 1
                    total += term
                spectrum[S] = F(total, 2**n) ** 2
        assert sum(spectrum.values()) == 1
        asks = [F() for _ in range(n)]
        for v in words:
            for start in range(n):
                low, high = [0] * n, [1] * n
                for j in range(n):
                    if gate(low) == gate(high):
                        break
                    k = (j + start) % n
                    low[k] = high[k] = v[k]
                    asks[k] += F(1, n * 2**n)
                assert gate(low) == gate(high) == gate(v)
        for lam in (F(1, 9), F(1, 3), F(2, 3), F(9, 10)):
            a = lam / (1 + lam)
            q = sum(a ** sum(b) * (1 - a) ** (n - sum(b)) for b in words if truth[b] == 1)
            W = sum(lam ** len(S) * w for S, w in spectrum.items())
            # Two independent checks of the spectral formula via direct
            # product-pair probabilities and the coupled conditional square.
            freq = [0] * (n + 1)
            cond = F()
            for b in words:
                tot = 0
                for c in words:
                    freq[sum(x != y for x, y in zip(b, c))] += truth[b] * truth[c]
                    if all(x <= y for x, y in zip(b, c)):
                        tot += truth[c] * (1 - 2 * a) ** (sum(c) - sum(b))
                cond += (
                    a ** sum(b)
                    * (1 - a) ** (n - sum(b))
                    * (tot / (2 * (1 - a)) ** (n - sum(b))) ** 2
                )
            assert W == cond
            assert (
                W
                == sum(v * (1 + lam) ** (n - k) * (1 - lam) ** k for k, v in enumerate(freq))
                / 4**n
            )
            assert q / (1 - q) <= W
            if n == 1:
                assert q / (1 - q) == W
            for j in range(n + 1):
                delta = max(asks[j:], default=F())
                near = sum(w * lam ** len(S) for S, w in spectrum.items() if min(S) < j)
                for k in range(1, n + 1):
                    assert (
                        sum(w for S, w in spectrum.items() if min(S) >= j and len(S) == k)
                        <= k * delta
                    )
                assert W <= near + lam * delta / (1 - lam) ** 2
    for m in range(1, 129):
        cm = F(comb(2 * m, m), 4**m)
        assert 4 * m * cm**2 >= 1
        assert F(2 * m + 1, 2 * m + 2) ** 2 >= F(m, m + 1)
    detail("fair spectrum, noise, decision costs and majority obstruction passed")


def ln_bounds(x, n=32):
    # atanh series, upper tail by a geometric series.
    x = F(x)
    assert x >= 1
    y = (x - 1) / (x + 1)
    main = 2 * sum(y ** (2 * i + 1) / (2 * i + 1) for i in range(n))
    return main, main + 2 * y ** (2 * n + 1) / ((2 * n + 1) * (1 - y * y))


def dyadic_checks():
    l2, h2 = ln_bounds(2)
    l3, h3 = ln_bounds(3)
    assert l3 > F(1, 2) and F(3, 4) * l2 > F(1, 2)
    assert sum(F(1, factorial(i)) for i in range(6)) + F(7, 6 * 720) < F(11, 4)
    assert F(4, 3) * F(11, 12) ** (4 * 16) < 1
    cap = F(2, 3 * 50177)
    assert 30 * 2 * F(1, 255) / (1 - F(32, 255)) ** 2 <= F(1, 3)
    assert 49 * 4 * 256 == 50176
    for j, k0, K, den in [
        (4, 2, 1, 27),
        (8, 5, 5, 2187),
        (12, 8, 7, 19683),
        (16, 11, 11, 1594323),
    ]:
        t, w = 2**j, 2 ** (j // 2)
        assert k0 < j * l2 < j * h2 < k0 + 1 and w * w == t
        assert K == k0 - (1 - k0 % 2) and K + 2 > j * h2 and 3 ** (K + 2) == den
        assert j * h2 * h3 < (K + 2) * l3
        near_far = sum(F(k, 3**k) for k in range(1, K + 1, 2))
        assert F(1, 3) <= near_far < F(15, 32) < F(3, 4)
        assert F(15, 32) == F(1, 3) * (1 + F(1, 9)) / (1 - F(1, 9)) ** 2
        r = (K + 1) // 2
        R = 4 * r
        vol = 1 + 2 * R * (R + 1)
        s = F(1, 64 * vol * (K + 5))
        tau = s / (1 - s)
        assert s <= F(1, 128) and 32 * tau < 1
        assert vol * (K + 5) * 2 * tau / (1 - 32 * tau) ** 2 <= F(1, 4)
        A = r * (50 * K) ** (2 * r) * factorial(2 * r) * (4 / s) ** (2 * r)
        eps = cap if K == 1 else F(3, 4) / (1 + A)
        assert 0 < eps <= cap
        if K > 1:
            assert 1 - eps == A * eps + F(1, 4)
        n_t = 2 + 8 * t * (4 * t + 1)

        def lower(k):
            # d_k(a) is increasing on [0,1]. Round down by a=0 only
            # for the printed coarse rational bound, not the decomposition.
            c = F((k + 2) ** 2, n_t + 2 * (k + 1) * (k + 2))
            assert 2 * c < 1
            return c

        def floor12(x):
            return str((10**12 * x) // 1) + "e-12"

        assert lower(1) <= lower(K) < 1 - eps
        assert F(1, 3) * lower(1) < min((1 - eps) / 3, F(1, 3) - F(8, 27) * cap)
        # Bound base-10 exponent of w*exp(-t) without evaluating exp(-65536).
        l10, h10 = ln_bounds(10, 80)
        lo = (F(j, 2) * l2 - t) / l10
        hi = (F(j, 2) * h2 - t) / h10
        e = lo // 1
        assert e < lo < hi < e + 1 and e < 0
        assert F(w, 4) in (1, 4, 16, 64)
        detail(
            "j=%d, degrees=%s, weight=%d, tail<=%s, no-ring=%d*exp(-%d) in (10^%d,10^%d)"
            % (j, list(range(1, K + 1, 2)), w, F(w, den), w, t, e, e + 1)
        )
        detail("  weighted L in [%s, %d*(1-eps)], eps=%s" % (floor12(w * lower(K)), w, eps))
        detail(
            "  weighted B in [%s, %s], far multiplier=%s plus near"
            % (
                floor12(w * lower(1) / 3),
                w * min((1 - eps) / 3, F(1, 3) - F(8, 27) * cap),
                near_far,
            )
        )


def compass(x):
    w, e, s, n = adj(x)
    return n, e, s, w


def level_terms(S):
    # (group, multiplier, output support, ordered backwards substitutions)
    def direct(P):
        x = max(P, key=lambda v: (v[1], v[0]))
        n, e, s, w = compass(x)
        T = (n, e, s if s not in P else w)
        assert not set(T) & P, (P, x, T)
        Q = (P - {x}) | frozenset(T)
        yield (0, T[-1] == s), 2, Q, ()
        yield (1, T[-1] == s), -2, Q, ((x, T),)
        for i, a in enumerate(T):
            yield (2 + i, T[-1] == s), 1, (Q - {a}) | {x}, ()

    count = 0
    while True:
        x = max(S, key=lambda v: (v[1], v[0]))
        n, e, s, w = compass(x)
        if s not in S or w not in S:
            for ident, c, P, seq in direct(S):
                yield (count, 0, ident), c, P, seq
            return
        U = (S - {x}) | {n}
        Z = (S - {s}) | {n}
        for label, coef, V, init in [
            (1, 2, U, ((x, (n, e, s)),)),
            (2, -2, U, ()),
            (3, -1, Z, ()),
        ]:
            for ident, c, P, seq in direct(V):
                yield (count, label, ident), coef * c, P, init + seq
        yield (count, 4, None), -1, S | {n, e}, ()
        S = (S - {s}) | {e}
        count += 1
        assert count < len(S)


def reverse_row(P, seq):
    # Sparse row of the operator on arbitrary real spectra. Pull back
    # a monomial through the substitutions, including disjoint supports.
    row = {P: F(1)}
    for x, T in reversed(seq):
        tmp = defaultdict(F)
        for Q, c in row.items():
            if x in Q:
                continue
            tmp[Q] += c
            for i in T:
                tmp[(Q ^ {i}) | {x}] += c / 2
            tmp[(Q ^ frozenset(T)) | {x}] -= c / 2
        row = {a: b for a, b in tmp.items() if b}
    return row


def transfer_checks():
    x = (0, 0)
    T = compass(x)[:3]
    y = (10, 0)
    # Independent sign enumeration of the nonlocal coefficient change.
    val = 0
    for a, b, c, d in product((0, 1), repeat=4):
        val += (2 * a - 1) * (2 * maj(a, maj(b, c, d), b) - 1)
    assert F(val, 16) == F(1, 4)
    row = reverse_row(frozenset([y]), ((x, T),))
    assert F(1, 2) * row[frozenset([y])] - F(1, 2) * row[frozenset([x, T[0], y])] == F(1, 4)
    checks = 0
    sizes = defaultdict(int)
    V = list(product(range(4), range(3)))
    shifts = 0
    for m in range(1, 12, 2):
        seen = set()
        weights = {}
        for points in combinations(V, m):
            S = frozenset(points)
            row = defaultdict(F)
            for group, c, P, seq in level_terms(S):
                assert (P, group) not in seen
                seen.add((P, group))
                assert weights.setdefault(group, abs(c)) == abs(c)
                shifts = max(shifts, group[0])
                assert len(P) == m + 2 and len(seq) <= 2
                B = set(P)
                for v, triple in seq:
                    assert triple and set(triple) < set(adj(v))
                    B.update([v, *adj(v)])
                for a, b in B - S:
                    assert any(abs(a - i) + abs(b - j) <= 4 for i, j in S)
                for Q, z in reverse_row(P, seq).items():
                    row[Q] += c * z
            assert {Q: v for Q, v in row.items() if v} == {S: F(1)}
            checks += 1
            sizes[m] += 1
        assert sum(weights.values()) <= 50 * m
    assert checks == 2048 and shifts >= 2
    detail("transfer, free spectra, group injectivity, distances:", dict(sizes))
    # Check preimage count and norm allowance for two adjacent updates.
    for T1, T2 in product(combinations(adj(x), 3), combinations(adj((1, 0)), 3)):
        sites = sorted({x, (1, 0), *T1, *T2})
        fibers = defaultdict(int)
        for b in product((0, 1), repeat=len(sites)):
            bits = dict(zip(sites, b))
            for center, triple in ((x, T1), ((1, 0), T2)):
                bits[center] = maj(*(bits[v] for v in triple))
            fibers[tuple(bits.values())] += 1
        assert max(fibers.values()) <= 4


def central(k):
    return F(comb(2 * k, k), 4**k)


def triangle_checks():
    # Auxiliary one-dimensional chains, with 0 representing minus.
    walk = {1: 1}
    for h in range(1, 81):
        # Walk started at separation one, killed at zero.
        nxt = defaultdict(int)
        for d, wt in walk.items():
            for delta, c in ((-1, 1), (0, 2), (1, 1)):
                if d + delta > 0:
                    nxt[d + delta] += wt * c
        walk = nxt
        assert F(sum(walk.values()), 4**h) == 2 * central(h + 1)
        assert F(1, 4 * h) <= central(h) ** 2 <= F(1, h + 1)
    for length in range(1, 10):
        for left, right in product((0, 1), repeat=2):
            # Starting at positions 0,...,length-1.
            cells = set(range(length))
            actual = {
                i
                for i in range(-1, length)
                if maj(int(i in cells), int(i + 1 in cells), left if i == -1 else right)
            }
            assert actual == set(range(-left, length - 1 + right))
    for u in (F(3, 5), F(2, 3), F(3, 4), F(9, 10)):
        a = 1 - u
        ratio = (a / u) ** 2
        assert sum(comb(2, i) * u**i * a ** (2 - i) * ratio ** (i - 1) for i in range(3)) == 1
        live = {1: F(1)}
        dead = F()
        for h in range(1, 31):
            nxt = defaultdict(F)
            for width, p in live.items():
                for i in range(3):
                    nxt[width + i - 1] += p * comb(2, i) * u**i * a ** (2 - i)
            hit = nxt.pop(0, F())
            dead += hit
            assert hit <= comb(2 * h, h - 1) * u ** (h - 1) * a ** (h + 1) <= (4 * u * a) ** h
            assert dead <= ratio and dead + sum(nxt.values()) == 1
            assert dead + sum(v * ratio**k for k, v in nxt.items()) == ratio
            live = nxt
    for n in range(1, 5):
        schedule = []
        base = [(1 + i, i - n) for i in range(n + 1)]
        for layer in reversed(range(n)):
            for i in range(layer + 1):
                x = (1 + i, i - layer)
                north, east, south, west = compass(x)
                schedule.append((x, (east, south, north)))
        inputs = base + [args[2] for _, args in schedule]
        labels = set(inputs)
        assert len(labels) == len(inputs) == (n + 1) * (n + 2) // 2
        assert not labels & {(-x, -y) for x, y in labels}
        assert (0, 1) not in labels and 2 * len(schedule) + 1 == n * (n + 1) + 1
        for x, triple in schedule:
            assert len(set(triple)) == 3 and set(triple) < set(adj(x))
        N = len(inputs)
        counts = [0] * (N + 1)
        correlations = [0] * N
        for word in product((0, 1), repeat=N):
            spins = dict(zip(inputs, word))
            line = list(word[: n + 1])
            idx = n + 1
            for x, (a, b, c) in schedule:
                assert spins[c] == word[idx]
                spins[x] = maj(spins[a], spins[b], spins[c])
                idx += 1
            idx = n + 1
            for length in range(n, 0, -1):
                line = [maj(line[i], line[i + 1], word[idx + i]) for i in range(length)]
                idx += length
            bit = spins[(1, 0)]
            assert line == [bit]
            counts[sum(word)] += bit
            for i, w in enumerate(word):
                correlations[i] += 1 if bit == w else -1
        predicted = [F(comb(n, i), 2**n) for i in range(n + 1)]
        for h in range(1, n + 1):
            predicted.extend(
                central(h) * F(comb(n - h, i), 2 ** (n - h)) for i in range(n - h + 1)
            )
        assert predicted == [F(z, 2**N) for z in correlations]
        w1 = sum(c * c for c in predicted)
        assert w1 == central(n) + sum(central(n - h) * central(h) ** 2 for h in range(1, n + 1))
        for k in range(N + 1):
            assert counts[k] + counts[N - k] == comb(N, k)
        for u in (F(1, 2), F(3, 5), F(2, 3), F(3, 4)):
            a = 1 - u
            mean = sum(c * u**k * a ** (N - k) for k, c in enumerate(counts))
            deriv = sum(
                c * u**k * a ** (N - k) * (k - N * u) / (a * u) for k, c in enumerate(counts)
            )
            # Differentiate the root by the three gate influences.
            Froot = mean**2 + 2 * u * mean * (1 - mean)
            z = 1 - Froot
            J = 2 * mean * (1 - mean) + 2 * deriv * (mean * a + (1 - mean) * u)
            D = u * a * J / (z * (1 - z))
            assert z == (1 - mean) ** 2 + 2 * a * mean * (1 - mean)
            assert Froot >= u and D >= 1
            if u == F(1, 2):
                assert mean == F(1, 2) and J == sum(predicted) + F(1, 2)
            else:
                assert z * ln_bounds(1 / z, 80)[1] <= a * ln_bounds(1 / a)[0] * J
                assert (F(1, 4) + w1 / 2) / 3 >= F(1, 12)
            if u == F(3, 4):
                detail(
                    "conditioned depth",
                    n,
                    "triple root level one",
                    F(1, 4) + w1 / 2,
                    "z(3/4)",
                    z,
                    "D(3/4)",
                    D,
                )
    # Compare entropy and replica weights on explicit biased mixtures.
    for u in (F(3, 5), F(2, 3), F(3, 4)):
        a = 1 - u
        for e in (F(1, 5), F(1, 2), F(4, 5)):
            f = a * a * (3 - 2 * a)
            q = e * a + (1 - e) * f
            R = (e * a * a + (1 - e) * f * f) / q
            var = e * a * (1 - a) + (1 - e) * f * (1 - f)
            D = a * u * (e + (1 - e) * 6 * a * u) / var
            assert q < R <= a and var == q * (1 - R)
            assert D * (1 - R) * ln_bounds(1 / a)[0] >= u * ln_bounds(1 / R)[1]
            # Choosing 1-p=a^2 gives an integer power 2 in the mixture bound.
            assert e * a * a + (1 - e) * a**4 * (3 - 2 * a * a) <= q * R
    detail("triangle schedules, killed walks, conditional derivative and mixtures passed")


def scheduled_scales():
    # Interval arithmetic for the weighted first level, at actual depths n=2^j.
    # All ends are integers divided by Q. No simulation or floating point.
    Q = 10**25
    lo = [Q]
    hi = [Q]
    for k in range(1, 65537):
        lo.append(lo[-1] * (2 * k - 1) // (2 * k))
        hi.append((hi[-1] * (2 * k - 1) + 2 * k - 1) // (2 * k))
        assert lo[k] <= hi[k] and hi[k] - lo[k] <= 2 * k
        if k <= 80:
            assert lo[k] <= central(k) * Q <= hi[k]
    u = F(16, 25)
    assert (1 - u) ** 2 >= F(1, 8) and F(16, 15) * 4 * u * (1 - u) < 1
    b = F(16, 15) * 2 * (1 - u)
    assert b == F(96, 125) and b / (1 - b) == F(96, 29)
    assert (1 - u + u * F(3, 4)) ** 100 * F(4, 3) ** 57 < F(99, 100) ** 100
    assert u * F(7, 2) > F(3, 2) * ln_bounds(4)[1]
    for j in (4, 8, 12, 16):
        n = 2**j
        weight = 2 ** (j // 2)

        def convolution(seq):
            return seq[n] * Q**2 + sum(seq[n - h] * seq[h] ** 2 for h in range(1, n + 1))

        low = weight * convolution(lo) * 10**8 // Q**3
        high = (weight * convolution(hi) * 10**8 + Q**3 - 1) // Q**3
        assert high - low <= 2 and low > 0
        # Test the explicit bound, not the unknown true error at small n.
        E = 2 * (F(15, 16) ** (7 * n // 50 - 1) * b / (1 - b) + 2 * (n + 1) * F(99, 100) ** n)
        passed = E * n**3 * weight < 1
        assert passed == (j >= 12)
        detail(
            "conditioned depth",
            n,
            "single triangle weighted level one in",
            (low, high),
            "times 1e-8, band bound:",
            "sufficient" if passed else "inconclusive as expected",
        )


def main():
    global VERBOSE
    parser = ArgumentParser(description="Run the finite checks for planar Glauber clustering.")
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="show the auxiliary calculations"
    )
    VERBOSE = parser.parse_args().verbose
    print("Clustering: wall geometry, exchanges, drift and association")
    check_interfaces()
    entropy_checks()
    print("Checking finite geometries, edge transport, medians and update histories ...")
    controls()
    fair_test()
    dyadic_checks()
    transfer_checks()
    triangle_checks()
    scheduled_scales()
    geometry()
    corners()
    masks()
    arithmetic()
    check_energy()
    check_boundaries()
    print("PASS. All finite checks completed. The limiting arguments are analytic.")


if __name__ == "__main__":
    main()
