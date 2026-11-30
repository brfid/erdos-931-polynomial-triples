"""Finite algebraic check for two triples in projection degrees (2,3), (3,4), (5,6), (5,7).

Run with Python 3.10+ and python-flint. The accompanying note explains why
the enumerated fibre data and negative rational coefficients exhaust these cases.
"""

from collections import Counter
from fractions import Fraction
from functools import cache
from itertools import combinations_with_replacement, product
from math import prod
from typing import NamedTuple

from flint import fmpq, fmpq_mpoly_ctx


MARKS = (-1, 0, 1)
INDICES = range(3)
WEIGHTS = (1, -2, 1)
RING = fmpq_mpoly_ctx.get(("X", "Y", "a"))
X, Y, A = RING.gens()
ONE = RING.constant(1)


@cache
def ordinary(degree):
    return tuple(combinations_with_replacement(MARKS, degree))


@cache
def fibres(degree, total, max_exception=0):
    """Multisets with the given sum. A positive cap requires one unmarked value."""
    if max_exception == 0:
        return tuple(row for row in ordinary(degree) if sum(row) == total)
    results = []
    for multiplicity in range(1, max_exception + 1):
        for marked in ordinary(degree - multiplicity):
            value = Fraction(total - sum(marked), multiplicity)
            if value not in MARKS:
                results.append(tuple(sorted(marked + (value,) * multiplicity)))
    return tuple(results)


def row_profiles(m, n):
    # If the exception is in a row, the other 3m-h entries cover at least 2n+1 points.
    for missing in (None, *INDICES):
        cap = 0 if missing is None else 3 * m - (2 * n + 1)
        if missing is not None and cap <= 0:
            continue
        unknown = 1 if missing is None else missing
        left, right = (i for i in INDICES if i != unknown)
        for first, last in product(ordinary(m), repeat=2):
            total = Fraction(-WEIGHTS[left] * sum(first) - WEIGHTS[right] * sum(last),
                             WEIGHTS[unknown])
            for middle in fibres(m, total, cap):
                rows = [None] * 3
                rows[left], rows[unknown], rows[right] = first, middle, last
                yield tuple(rows), missing is not None


class FibreData(NamedTuple):
    counts: tuple
    grid_values: tuple
    square_sum: Fraction


@cache
def fibre_data(roots):
    return FibreData(tuple(roots.count(value) for value in MARKS),
                     tuple(prod(value - root for root in roots) for value in MARKS),
                     sum(root * root for root in roots))


@cache
def column_choices(n, total, exceptional, support):
    return tuple(col for col in fibres(n, total, n if exceptional else 0)
                 if tuple(mark for mark in MARKS if mark in col) == support)


def candidates(m, n):
    for rows, row_exception in row_profiles(m, n):
        row_data = [fibre_data(row) for row in rows]
        supports = [tuple(r for r, row in zip(MARKS, rows) if s in row) for s in MARKS]
        for total in range(-n, n + 1):
            for missing in ((None,) if row_exception else (None, *INDICES)):
                choices = [column_choices(n, total, missing == j, supports[j]) for j in INDICES]
                for cols in product(*choices):
                    col_data = [fibre_data(col) for col in cols]
                    if col_data[0].square_sum + col_data[2].square_sum != 2 * col_data[1].square_sum:
                        continue
                    shared = sum(min(row_data[i].counts[j], col_data[j].counts[i])
                                 for i, j in product(INDICES, repeat=2))
                    if shared + row_exception < 2 * m + 1 or shared + (missing is not None) < 2 * n + 1:
                        continue
                    ratios = {Fraction(col_data[j].grid_values[i], row_data[i].grid_values[j])
                              for i, j in product(INDICES, repeat=2) if row_data[i].grid_values[j]}
                    if len(ratios) > 1:
                        continue
                    coefficient = next(iter(ratios), None)
                    if coefficient is None or coefficient < 0:
                        yield rows, cols, coefficient


def interpolate(variable, values):
    left, center, right = values
    return (center + variable * (right - left) / 2
            + variable**2 * ((left + right) / 2 - center))


@cache
def monic(axis, roots):
    variable = X if axis == "X" else Y
    return prod((variable - fmpq(str(root)) for root in roots), start=ONE)


def equation(rows, cols, coefficient, m, n):
    a = A if coefficient is None else fmpq(str(coefficient))
    row_polys = [a * monic("Y", row) for row in rows]
    col_polys = [monic("X", col) for col in cols]
    base = interpolate(Y, col_polys)
    curve = base + interpolate(X, [p - base.subs({"X": r}) for r, p in zip(MARKS, row_polys)])
    assert all(curve.subs({"X": r}) == p for r, p in zip(MARKS, row_polys))
    assert all(curve.subs({"Y": s}) == p for s, p in zip(MARKS, col_polys))
    assert all(m * i + n * j <= m * n for (i, j, _), _ in curve.terms())
    return curve


def odd_part(discriminant):
    factors = discriminant.factor_squarefree()[1]
    return prod((f for f, e in factors if e % 2 and f.degrees()[0] > 0), start=ONE)


def exclude_fixed(curve, m):
    discriminant = curve.discriminant("Y")
    if discriminant:
        degree = odd_part(discriminant).degrees()[0]
        if degree <= m - 1:
            raise ArithmeticError(f"Unexcluded curve with odd degree {degree}: {curve}")
        return int(degree)
    # An irreducible characteristic-zero implicit equation has nonzero discriminant.
    return None


def exclude_pencil(curve, m):
    discriminant = curve.discriminant("Y")
    if not discriminant:
        return 0
    generic = odd_part(discriminant)
    degree = generic.degrees()[0]
    if degree <= m - 1:
        raise ArithmeticError(f"Unexcluded generic pencil: {curve}")
    leading = RING.from_dict({(0, 0, k): c for (i, _, k), c in generic.terms() if i == degree})
    exceptional = leading * generic.discriminant("X")
    assert exceptional and exceptional.degrees()[:2] == (0, 0)
    checks = 0
    for factor, _ in exceptional.factor()[1]:
        if factor.degrees()[2] == 1:
            root = -factor[(0, 0, 0)] / factor[(0, 0, 1)]
            if root < 0:
                exclude_fixed(curve.subs({"a": root}), m)
                checks += 1
    return checks


def main():
    # Fixed profiles, one-parameter profiles, negative exceptional specializations.
    expected = {(2, 3): (2, 0, 0), (3, 4): (4, 3, 0),
                (5, 6): (243, 611, 82), (5, 7): (24, 130, 48)}
    for (m, n), counts in expected.items():
        fixed_degrees = Counter()
        pencils = specializations = 0
        for rows, cols, coefficient in candidates(m, n):
            curve = equation(rows, cols, coefficient, m, n)
            if coefficient is None:
                pencils += 1
                specializations += exclude_pencil(curve, m)
            else:
                fixed_degrees[exclude_fixed(curve, m)] += 1
        observed = sum(fixed_degrees.values()), pencils, specializations
        assert observed == counts, (observed, counts)
        print(f"({m}, {n}): {observed[0]} fixed, {pencils} pencils, "
              f"{specializations} negative exceptional specializations, zero survivors")
        print("  Odd degrees of fixed discriminants:", dict(sorted(fixed_degrees.items())))


if __name__ == "__main__":
    main()
