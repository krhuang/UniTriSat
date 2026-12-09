#!/usr/bin/env python3
"""
Generate matroid base polytopes as UniTriSat test data.

    python3 Polytopes/matroids/generate_matroid_polytopes.py

writes, next to this script:

  all_matroids_upto6   every matroid on <= 6 elements whose base polytope has
                       dimension >= 3, up to isomorphism and duality
  named_matroids       a curated list of larger classical matroids (7-8 elements)

Why matroid base polytopes: every matroid base polytope has a regular
unimodular triangulation (Backman, Liu - "A Regular Unimodular Triangulation of
the Matroid Base Polytope", see Other/notes). So every polytope in these files
must be reported as triangulatable AND regularly triangulatable. That gives
ground truth for test cases in dimensions 3-8 that are not drawn from
Balletti's database.

Reductions (each preserves the base polytope up to lattice equivalence):
  * loops and coloops only add a constant 0 / 1 coordinate, so we only keep
    loopless, coloopless matroids;
  * the dual matroid's polytope is the image of x -> 1 - x, so we keep one
    representative of each {M, M*} pair;
  * isomorphic matroids give polytopes that differ by a coordinate permutation.

The base polytope of a matroid on n elements with c connected components spans
an (n - c)-dimensional affine lattice {x in Z^n : sum_{i in K} x_i = rank(K) for
each component K}. Forgetting one coordinate per component is a lattice
isomorphism onto Z^(n - c), so the written vertices are full-dimensional and
UniTriSat can use them without check_full_dimensionality.

File format: one polytope per block, each preceded by a '#' comment that
describes it (UniTriSat's reader treats comment lines as block separators).
"""

import itertools
import os
import sys
from fractions import Fraction

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------
# Matroids as sets of bases, each basis a bitmask over the ground set 0..n-1
# ---------------------------------------------------------------------------

def popcount(x):
    return bin(x).count("1")


def elements(mask):
    return [i for i in range(mask.bit_length()) if mask >> i & 1]


def mask_of(S):
    m = 0
    for i in S:
        m |= 1 << i
    return m


def is_matroid(bases):
    """Basis exchange axiom: for B1, B2 and x in B1 - B2 there is
    y in B2 - B1 with B1 - x + y a basis."""
    if not bases:
        return False
    r = popcount(next(iter(bases)))
    if any(popcount(b) != r for b in bases):
        return False
    for b1 in bases:
        for b2 in bases:
            if b1 == b2:
                continue
            only2 = elements(b2 & ~b1)
            for x in elements(b1 & ~b2):
                b1x = b1 & ~(1 << x)
                if not any((b1x | (1 << y)) in bases for y in only2):
                    return False
    return True


def rank_of(bases):
    return popcount(next(iter(bases)))


def loopless(n, bases):
    u = 0
    for b in bases:
        u |= b
    return u == (1 << n) - 1


def coloopless(n, bases):
    i = (1 << n) - 1
    for b in bases:
        i &= b
    return i == 0


def dual(n, bases):
    full = (1 << n) - 1
    return frozenset(full & ~b for b in bases)


def components(n, bases):
    """Connected components of a loopless, coloopless matroid.

    i and j lie on a common circuit iff some basis B has i in B, j not in B
    and B - i + j a basis; components are the transitive closure."""
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for b in bases:
        for i in elements(b):
            for j in range(n):
                if not b >> j & 1 and ((b & ~(1 << i)) | (1 << j)) in bases:
                    parent[find(i)] = find(j)
    comps = {}
    for i in range(n):
        comps.setdefault(find(i), []).append(i)
    return sorted(comps.values())


def canonical_form(n, bases, perm_tables):
    return min(tuple(sorted(t[b] for b in bases)) for t in perm_tables)


def make_perm_tables(n):
    tables = []
    for p in itertools.permutations(range(n)):
        t = [0] * (1 << n)
        for m in range(1 << n):
            img = 0
            for i in range(n):
                if m >> i & 1:
                    img |= 1 << p[i]
            t[m] = img
        tables.append(t)
    return tables


# ---------------------------------------------------------------------------
# Constructions
# ---------------------------------------------------------------------------

def uniform(r, n):
    return n, frozenset(mask_of(S) for S in itertools.combinations(range(n), r))


def graphic(num_vertices, edges):
    """Cycle matroid of a connected graph: bases are spanning trees."""
    n = len(edges)
    r = num_vertices - 1
    bases = set()
    for S in itertools.combinations(range(n), r):
        parent = list(range(num_vertices))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        acyclic = True
        for e in S:
            u, v = find(edges[e][0]), find(edges[e][1])
            if u == v:
                acyclic = False
                break
            parent[u] = v
        if acyclic:
            bases.add(mask_of(S))
    return n, frozenset(bases)


def det_mod_p(rows, p):
    a = [[x % p for x in row] for row in rows]
    k = len(a)
    det = 1
    for c in range(k):
        piv = next((r for r in range(c, k) if a[r][c] != 0), None)
        if piv is None:
            return 0
        if piv != c:
            a[c], a[piv] = a[piv], a[c]
            det = -det
        det = det * a[c][c] % p
        inv = pow(a[c][c], p - 2, p)
        for r in range(c + 1, k):
            f = a[r][c] * inv % p
            for cc in range(c, k):
                a[r][cc] = (a[r][cc] - f * a[c][cc]) % p
    return det % p


def det_rational(rows):
    a = [[Fraction(x) for x in row] for row in rows]
    k = len(a)
    det = Fraction(1)
    for c in range(k):
        piv = next((r for r in range(c, k) if a[r][c] != 0), None)
        if piv is None:
            return Fraction(0)
        if piv != c:
            a[c], a[piv] = a[piv], a[c]
            det = -det
        det *= a[c][c]
        for r in range(c + 1, k):
            f = a[r][c] / a[c][c]
            for cc in range(c, k):
                a[r][cc] -= f * a[c][cc]
    return det


def vector_matroid(columns, p=None):
    """Matroid of a list of column vectors over GF(p), or over Q if p is None."""
    n = len(columns)
    r = len(columns[0])
    bases = set()
    for S in itertools.combinations(range(n), r):
        rows = [[columns[j][i] for j in S] for i in range(r)]
        d = det_mod_p(rows, p) if p else det_rational(rows)
        if d != 0:
            bases.add(mask_of(S))
    return n, frozenset(bases)


def sparse_paving(r, n, circuit_hyperplanes):
    """U(r, n) with the given r-sets declared dependent (pairwise |H1 & H2| <= r - 2)."""
    removed = {mask_of(H) for H in circuit_hyperplanes}
    _, all_r_sets = uniform(r, n)
    return n, frozenset(all_r_sets - removed)


def direct_sum(*matroids):
    n_total = 0
    bases = {0}
    for n, bs in matroids:
        bases = {b | (c << n_total) for b in bases for c in bs}
        n_total += n
    return n_total, frozenset(bases)


# ---------------------------------------------------------------------------
# Polytope output
# ---------------------------------------------------------------------------

def projected_vertices(n, bases):
    """0/1 vertices with the last coordinate of each component dropped."""
    comps = components(n, bases)
    drop = {max(K) for K in comps}
    keep = [i for i in range(n) if i not in drop]
    verts = sorted(tuple(b >> i & 1 for i in keep) for b in bases)
    return verts, len(comps), comps


def affine_rank(points):
    p0 = points[0]
    rows = [[Fraction(a - b) for a, b in zip(p, p0)] for p in points[1:]]
    rank = 0
    ncols = len(p0)
    for c in range(ncols):
        piv = next((r for r in range(rank, len(rows)) if rows[r][c] != 0), None)
        if piv is None:
            continue
        rows[rank], rows[piv] = rows[piv], rows[rank]
        for r in range(len(rows)):
            if r != rank and rows[r][c] != 0:
                f = rows[r][c] / rows[rank][c]
                rows[r] = [x - f * y for x, y in zip(rows[r], rows[rank])]
        rank += 1
    return rank


def format_block(name, n, bases):
    verts, c, comps = projected_vertices(n, bases)
    dim = n - c
    assert affine_rank(verts) == dim == len(verts[0]), name
    comp_str = " + ".join(str(len(K)) for K in comps)
    basis_str = " ".join("".join(str(i) for i in elements(b)) for b in sorted(bases))
    lines = [
        "# %s: n=%d, rank=%d, %d bases, dim=%d, components: %s"
        % (name, n, rank_of(bases), len(bases), dim, comp_str),
        "# bases: %s" % basis_str,
    ]
    lines += [" ".join(str(x) for x in v) for v in verts]
    return "\n".join(lines) + "\n"


def write_file(filename, header, blocks):
    path = os.path.join(OUT_DIR, filename)
    with open(path, "w") as f:
        f.write(header.rstrip() + "\n\n")
        f.write("\n".join(blocks))
    print("wrote %s (%d polytopes)" % (path, len(blocks)))


# ---------------------------------------------------------------------------
# Exhaustive enumeration of small matroids
# ---------------------------------------------------------------------------

# Lattice polygons (and segments) always have a regular unimodular
# triangulation, so polytopes of dimension < 3 are trivial test cases.
MIN_DIM = 3


def all_matroids_up_to(n_max):
    """Loopless, coloopless matroids on <= n_max elements with polytope
    dimension >= MIN_DIM, one per isomorphism-and-duality class."""
    found = []
    for n in range(2, n_max + 1):
        perm_tables = make_perm_tables(n)
        seen = set()
        for r in range(1, n // 2 + 1):  # rank > n/2 is the dual of rank < n/2
            r_sets = [mask_of(S) for S in itertools.combinations(range(n), r)]
            k = len(r_sets)
            for choice in range(1, 1 << k):
                bases = frozenset(r_sets[i] for i in range(k) if choice >> i & 1)
                if not (loopless(n, bases) and coloopless(n, bases)):
                    continue
                if not is_matroid(bases):
                    continue
                key = canonical_form(n, bases, perm_tables)
                if key in seen:
                    continue
                dkey = canonical_form(n, dual(n, bases), perm_tables)
                seen.add(key)
                seen.add(dkey)
                canon = frozenset(min(key, dkey))
                if n - len(components(n, canon)) >= MIN_DIM:
                    found.append((n, canon))
    return found


def describe(n, bases):
    r = rank_of(bases)
    if len(bases) == len(list(itertools.combinations(range(n), r))):
        return "U(%d,%d)" % (r, n)
    comps = components(n, bases)
    if len(comps) > 1:
        return "direct sum of %d components" % len(comps)
    return "connected"


# ---------------------------------------------------------------------------
# Named matroids
# ---------------------------------------------------------------------------

def named_matroids():
    fano_cols = [v for v in itertools.product([0, 1], repeat=3) if any(v)]
    # Non-Fano: the same seven vectors over Q, where e1+e2, e1+e3, e2+e3 are
    # not collinear.
    affine_cube = [(1,) + v for v in itertools.product([0, 1], repeat=3)]
    pairs = [(0, 1), (2, 3), (4, 5), (6, 7)]
    vamos_dependent = [pairs[i] + pairs[j] for i, j in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3)]]
    wheel4 = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1)]
    k33 = [(a, b) for a in range(3) for b in range(3, 6)]
    prism = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5)]

    return [
        ("U(2,7) hypersimplex", uniform(2, 7)),
        ("U(3,7) hypersimplex", uniform(3, 7)),
        ("U(2,8) hypersimplex", uniform(2, 8)),
        ("F7 Fano matroid", vector_matroid(fano_cols, p=2)),
        ("F7- non-Fano matroid", vector_matroid(fano_cols)),
        ("M(W4) wheel with 4 spokes", graphic(5, wheel4)),
        ("AG(3,2) binary affine cube", vector_matroid(affine_cube, p=2)),
        ("V8 Vamos matroid (not representable)", sparse_paving(4, 8, vamos_dependent)),
        ("M(K4) + U(1,2)", direct_sum(graphic(4, [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]), uniform(1, 2))),
        ("U(2,4) + U(1,3)", direct_sum(uniform(2, 4), uniform(1, 3))),
        ("U(1,3) + U(1,3) + U(1,2)", direct_sum(uniform(1, 3), uniform(1, 3), uniform(1, 2))),
        ("U(2,4) + U(2,4)", direct_sum(uniform(2, 4), uniform(2, 4))),
        ("M(K33)", graphic(6, k33)),
        ("M(prism)", graphic(6, prism)),
    ]


def main():
    which = set(sys.argv[1:]) or {"all", "named"}

    if "all" in which:
        blocks = []
        for i, (n, bases) in enumerate(all_matroids_up_to(6), 1):
            blocks.append(format_block("#%d %s" % (i, describe(n, bases)), n, bases))
        write_file(
            "all_matroids_upto6",
            "# Base polytopes of all matroids on at most 6 elements, up to isomorphism\n"
            "# and duality, without loops or coloops, of dimension >= %d.\n"
            "# Every one has a regular unimodular triangulation (Backman-Liu).\n"
            "# Generated by generate_matroid_polytopes.py; do not edit by hand." % MIN_DIM,
            blocks,
        )

    if "named" in which:
        blocks = []
        for name, (n, bases) in named_matroids():
            assert is_matroid(bases), name
            blocks.append(format_block(name, n, bases))
        write_file(
            "named_matroids",
            "# Base polytopes of classical matroids on 7-9 elements.\n"
            "# Every one has a regular unimodular triangulation (Backman-Liu).\n"
            "# Generated by generate_matroid_polytopes.py; do not edit by hand.",
            blocks,
        )


if __name__ == "__main__":
    main()
