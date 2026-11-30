"""Audit the finite computation in check_polynomial_triples.py.

Enumerate columns first, reconstruct fixed curves from rows first in SymPy,
and certify the rational-root list for each exceptional polynomial by reduction
modulo primes. The generic discriminant and its odd part still use FLINT.
"""

import os
from fractions import Fraction
from functools import cache, reduce
from itertools import combinations, combinations_with_replacement, product
from math import gcd, isqrt, lcm, prod

# Make the second system use its Python arithmetic even when FLINT is installed.
os.environ["SYMPY_GROUND_TYPES"] = "python"
import sympy as sp
from sympy.external.gmpy import GROUND_TYPES
import check_polynomial_triples as primary


MARKS = (-1, 0, 1)
INDEX = range(3)
U, V = sp.symbols("u v")


@cache
def columns(degree, total, exceptional):
    values = []
    multiplicities = range(1, degree + 1) if exceptional else (0,)
    for h in multiplicities:
        for marks in combinations_with_replacement(MARKS, degree - h):
            if h:
                outside = Fraction(total - sum(marks), h)
                if outside not in MARKS:
                    values.append(tuple(sorted(marks + (outside,) * h)))
            elif sum(marks) == total:
                values.append(marks)
    return values


@cache
def ordinary_rows(degree, support):
    return tuple(row for row in combinations_with_replacement(MARKS, degree)
                 if tuple(sorted(set(row))) == support)


@cache
def second_symmetric(roots):
    return sum(a * b for a, b in combinations(roots, 2))


def possible_rows(m, supports, column_exception):
    choices = [ordinary_rows(m, support) for support in supports]
    for rows in product(*choices):
        if sum(rows[0]) + sum(rows[2]) == 2 * sum(rows[1]):
            yield rows, False
    if column_exception:
        return
    weights = (1, -2, 1)
    for unmatched in INDEX:
        i, j = (k for k in INDEX if k != unmatched)
        for first, second in product(choices[i], choices[j]):
            total = Fraction(-weights[i] * sum(first) - weights[j] * sum(second), weights[unmatched])
            # Try the entire multiplicity range, including cases omitted by the primary bound.
            for h in range(1, m + 1):
                for marks in ordinary_rows(m - h, supports[unmatched]):
                    outside = Fraction(total - sum(marks), h)
                    if outside not in MARKS:
                        rows = [None] * 3
                        rows[i], rows[j] = first, second
                        rows[unmatched] = tuple(sorted(marks + (outside,) * h))
                        yield tuple(rows), True


@cache
def grid_values(roots):
    return tuple(prod(s - value for value in roots) for s in MARKS)


def column_first(m, n):
    for total in range(-n, n + 1):
        for exceptional in (None, *INDEX):
            for cols in product(*(columns(n, total, j == exceptional) for j in INDEX)):
                left, middle, right = map(second_symmetric, cols)
                if left + right != 2 * middle:
                    continue
                supports = tuple(tuple(s for s, col in zip(MARKS, cols) if r in col) for r in MARKS)
                for rows, row_exception in possible_rows(m, supports, exceptional is not None):
                    shared = sum(min(rows[i].count(s), cols[j].count(r))
                                 for i, r in enumerate(MARKS) for j, s in enumerate(MARKS))
                    if shared + row_exception < 2 * m + 1 or shared + (exceptional is not None) < 2 * n + 1:
                        continue
                    ratios = set()
                    for i, j in product(INDEX, repeat=2):
                        row_value, col_value = grid_values(rows[i])[j], grid_values(cols[j])[i]
                        if row_value:
                            ratios.add(Fraction(col_value, row_value))
                        else:
                            assert col_value == 0
                    if not ratios:
                        yield rows, cols, None
                    elif len(ratios) == 1 and min(ratios) < 0:
                        yield rows, cols, ratios.pop()


@cache
def monic(roots, variable):
    return sp.prod(variable - sp.Rational(root) for root in roots).expand()


def lagrange(variable):
    return (variable * (variable - 1) / 2, 1 - variable**2, variable * (variable + 1) / 2)


def check_specialization(rows, cols, a, m):
    a = sp.Rational(str(a))
    # Interpolate rows first. The primary program interpolates columns first.
    row_part = sum(weight * a * monic(row, V) for weight, row in zip(lagrange(U), rows))
    curve = row_part + sum(weight * (monic(col, U) - row_part.subs(V, s))
                           for weight, col, s in zip(lagrange(V), cols, MARKS))
    discriminant = sp.Poly(sp.discriminant(curve.expand(), V), U)
    if discriminant.is_zero:
        return
    degree = sum(f.degree() for f, e in discriminant.sqf_list()[1] if e % 2)
    assert degree > m - 1, (rows, cols, a, degree)


def primitive_integer_coefficients(poly):
    """Leading coefficient first. Multiplication by a nonzero scalar preserves roots."""
    coefficients = [Fraction(str(poly[(0, 0, i)])) for i in reversed(range(int(poly.degrees()[2]) + 1))]
    denominator = lcm(*(v.denominator for v in coefficients))
    integers = [int(v * denominator) for v in coefficients]
    common = reduce(gcd, integers)
    return tuple(i // common for i in integers)


@cache
def modulus_without_roots(coefficients):
    # This finite range suffices for every nonlinear factor in the four degree pairs.
    for p in range(2, 38):
        if any(p % d == 0 for d in range(2, isqrt(p) + 1)) or coefficients[0] % p == 0:
            continue
        reduced = tuple(c % p for c in coefficients)
        for r in range(p):
            value = 0
            for c in reduced:
                value = (value * r + c) % p
            if value == 0:
                break
        else:
            return p
    raise ArithmeticError("No prime through 37 certifies this factor")


def exceptional_roots(curve, m):
    d = curve.discriminant("Y")
    if not d:
        return [], []
    g = primary.odd_part(d)
    degree = g.degrees()[0]
    assert degree > m - 1
    leading = primary.RING.from_dict({(0, 0, k): c for (i, _, k), c in g.terms() if i == degree})
    exceptional = leading * g.discriminant("X")
    assert exceptional and exceptional.degrees()[:2] == (0, 0)
    unit, factors = exceptional.factor()
    assert unit * prod((f**e for f, e in factors), start=primary.ONE) == exceptional
    roots, moduli = [], []
    for f, _ in factors:
        coefficients = primitive_integer_coefficients(f)
        if len(coefficients) == 2:
            root = Fraction(-coefficients[1], coefficients[0])
            if root < 0:
                roots.append(root)
        else:
            # Good leading coefficient implies any rational root would reduce to a root mod p.
            moduli.append(modulus_without_roots(coefficients))
    return roots, moduli


def main():
    assert GROUND_TYPES == "python"
    for m, n in ((2, 3), (3, 4), (5, 6), (5, 7)):
        reference = set(primary.candidates(m, n))
        seen = set()
        fixed = specialized = nonlinear_factors = largest_prime = 0
        for rows, cols, a in column_first(m, n):
            profile = rows, cols, a
            assert profile in reference and profile not in seen
            seen.add(profile)
            if a is not None:
                check_specialization(rows, cols, a, m)
                fixed += 1
                continue
            curve = primary.equation(rows, cols, None, m, n)
            roots, moduli = exceptional_roots(curve, m)
            for root in roots:
                check_specialization(rows, cols, root, m)
            specialized += len(roots)
            nonlinear_factors += len(moduli)
            largest_prime = max([largest_prime, *moduli])
        assert seen == reference
        print(f"({m},{n}) {len(seen)} profiles, {fixed} fixed, {specialized} exceptional, "
              f"{nonlinear_factors} nonlinear factors certified, largest prime {largest_prime}",
              flush=True)


if __name__ == "__main__":
    main()
