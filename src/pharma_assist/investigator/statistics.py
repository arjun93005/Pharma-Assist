"""Disproportionality statistics: is a reaction reported unusually often with a drug?

These are the standard screening measures in drug safety. They compare reports in a 2x2 table:

                      with the reaction    without it
    with the drug             a                b
    all other drugs           c                d
"""

import math

from pydantic import BaseModel


class Disproportionality(BaseModel):
    reports: int  # a: reports naming both the drug and the reaction
    expected: float  # how many there would be if the two were unrelated
    prr: float | None  # proportional reporting ratio
    ror: float | None  # reporting odds ratio
    ror_low: float | None  # 95% confidence interval
    ror_high: float | None
    chi_squared: float  # with Yates' correction


def disproportionality(both: int, drug: int, reaction: int, total: int) -> Disproportionality:
    """Compute the measures from report counts: both, any with drug, any with reaction, and all."""
    a, b = both, drug - both
    c, d = reaction - both, total - drug - reaction + both
    if min(a, b, c, d) < 0:
        raise ValueError("The report counts contradict each other.")

    expected = drug * reaction / total if total else 0.0
    margins = (a + b) * (c + d) * (a + c) * (b + d)
    deviation = max(abs(a * d - b * c) - total / 2, 0)
    chi_squared = total * deviation**2 / margins if margins else 0.0

    prr = ror = low = high = None
    if a and c and a + b and c + d:
        prr = (a / (a + b)) / (c / (c + d))
    if a and b and c and d:
        ror = (a * d) / (b * c)
        spread = 1.96 * math.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
        low, high = ror * math.exp(-spread), ror * math.exp(spread)

    def rounded(value: float | None) -> float | None:
        return None if value is None else round(value, 2)

    return Disproportionality(
        reports=a,
        expected=round(expected, 1),
        prr=rounded(prr),
        ror=rounded(ror),
        ror_low=rounded(low),
        ror_high=rounded(high),
        chi_squared=round(chi_squared, 1),
    )
