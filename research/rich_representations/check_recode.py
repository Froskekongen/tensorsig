"""Exact post-hoc temporal coding. Run python3 -B research/rich_representations/check_recode.py.

Pool positive levels over all zero-extended translates, dividing sums by
n+2 for every support as in the pilot. A table has one rational row per site.
"""

from collections import Counter
from fractions import Fraction
from itertools import combinations_with_replacement, product
from math import factorial, prod


def anchor(sites):
    return tuple(i - sites[0] for i in sites)


def archive(u, supports, depth):
    """Store each translated product once, before choosing any temporal table."""
    keys = {
        anchor(sites)
        for support in supports
        for m in range(1, depth + 1)
        for sites in combinations_with_replacement(support, m)
    }
    return {
        k: Fraction(
            sum(prod(u[i + j] for j in k) for i in range(len(u) - k[-1])), len(u) + 2
        )
        for k in keys
    }


def words(width, depth):
    for m in range(1, depth + 1):
        yield from product(range(width), repeat=m)


def decode(bank, support, table, depth):
    """Use only stored moments. A missing key matters only after collecting terms."""
    assert len(support) == len(table)
    out = {}
    for word in words(len(table[0]), depth):
        coeff = Counter()
        for rows in combinations_with_replacement(range(len(table)), len(word)):
            key = anchor(tuple(support[j] for j in rows))
            weight = prod(table[j][letter] for j, letter in zip(rows, word))
            coeff[key] += Fraction(
                weight, prod(factorial(v) for v in Counter(rows).values())
            )
        out[word] = sum(c * bank[k] for k, c in coeff.items() if c)
    return out


def direct(u, support, table, depth):
    """Reference using ordered products of truncated tensor exponentials."""
    total = dict.fromkeys(words(len(table[0]), depth), 0)
    for i in range(-support[-1], len(u)):
        sig = {(): 1}
        for j, row in zip(support, table, strict=True):
            sample = u[i + j] if 0 <= i + j < len(u) else 0
            segment = {(): 1}
            for w in total:
                segment[w] = segment[w[:-1]] * Fraction(sample * row[w[-1]], len(w))
            sig = {
                w: sum(
                    sig.get(w[:cut], 0) * segment[w[cut:]] for cut in range(len(w) + 1)
                )
                for w in segment
            }
        for w in total:
            total[w] += sig[w]
    return {w: Fraction(value, len(u) + 2) for w, value in total.items()}


def clock(t):
    return ((1, 0), (1, t), (1, 1))


def signed_archive(u, keys):
    """Separate positive and negative parts once per occupied site."""
    result = {}
    for k in keys:
        for signs in product((1, -1), repeat=len(set(k))):
            assignment = dict(zip(sorted(set(k)), signs, strict=True))
            pattern = tuple(assignment[j] for j in k)
            result[k, pattern] = Fraction(
                sum(
                    prod(max(0, s * u[i + j]) for j, s in zip(k, pattern, strict=True))
                    for i in range(len(u) - k[-1])
                ),
                len(u) + 2,
            )
    return result


def reweight(signed, gains):
    """Moments of a new site observable with common gains across the record."""
    out = Counter()
    for (k, pattern), value in signed.items():
        out[k] += value * prod(gains[s] for s in pattern)
    return out


def main():
    u = (2, -1, 3, 0, -2, 5, -4, 1, 2)
    supports = [(0, d, 2 * d) for d in (1, 2, 3)]
    bank = archive(u, supports, 4)
    assert len(bank) == 46
    signed = signed_archive(u, bank.keys())
    assert len(signed) == 224
    assert reweight(signed, {1: 1, -1: -1}) == bank
    gains = {1: Fraction(3, 2), -1: Fraction(-2, 3)}
    new_bank = reweight(signed, gains)
    reference = tuple(gains[1] * max(x, 0) + gains[-1] * max(-x, 0) for x in u)
    assert new_bank == archive(reference, supports, 4)
    print("224 signed moments reproduced all 46 moments with two choices of gains")

    # Only the reference needs the original record from this point.
    count = 0
    for sites in supports:
        tables = [
            clock(Fraction(1, 2)),
            clock(Fraction(sites[1], 5)),
            ((2, -1, 3), (Fraction(-2, 3), 1, 0), (1, 2, Fraction(1, 7))),
        ]
        for table in tables:
            got = decode(bank, sites, table, 4)
            assert got == direct(u, sites, table, 4)
            count += len(got)
    print(
        f"{len(bank)} moments, {count} ordered coordinates matched through degree four"
    )

    # New sites have pair lags 1, 2, 3, which are all covered.
    new = (0, 1, 3)
    table = clock(Fraction(1, 3))
    assert decode(bank, new, table, 2) == direct(u, new, table, 2)
    endpoints = ((1, 0), (0, 0), (0, 1))
    assert decode(bank, new, endpoints, 4) == direct(u, new, endpoints, 4)
    try:
        decode(bank, new, table, 3)
    except KeyError as error:
        assert error.args == (new,)
    else:
        raise AssertionError("Expected a missing cubic")
    print("New support (0,1,3) recovered through degree two, endpoints through four")

    # Prove failure for any decoder, including nonlinear ones, on these two inputs.
    early = (1, 1, 0, 1, 0, 0, 0, 0, 0)
    late = (1, 0, 1, 1, 0, 0, 0, 0, 0)
    assert archive(early, supports, 4) == archive(late, supports, 4)
    word = (0, 0, 0)
    difference = direct(early, new, table, 3)[word] - direct(late, new, table, 3)[word]
    assert difference == Fraction(1, 11)
    print(f"Identical archives, new cubic word 000 differs by {difference}")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for these checks")
    main()
