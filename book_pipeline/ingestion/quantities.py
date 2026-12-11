"""Exact Chinese rendering of explicit English decimal scale quantities.

Treat the coefficient and scale as one protected value. Translating just the
scale while freezing its coefficient changes values such as 2.7 billion to
2.7 亿. Math, URLs and HTML are protected before this pattern is considered.
"""
from decimal import Decimal, localcontext
import re


_NUMBER = r'(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?'
QUANTITY_PATTERN = (r'(?<![\w.,])(?P<lower>[+-]?' + _NUMBER + r')'
    r'(?:\s*[–−-]\s*(?P<upper>' + _NUMBER + r'))?'
    r'(?:\s+|\s*-\s*)(?P<scale>thousand|million|billion|trillion)\b')
_QUANTITY = re.compile(QUANTITY_PATTERN, re.I)
_EXPONENTS = dict(thousand=3, million=6, billion=9, trillion=12)


def chinese_quantity(value):
    """Return an exact decimal quantity, or None for any other protected value."""
    match = _QUANTITY.fullmatch(value)
    if not match:
        return None
    with localcontext() as ctx:
        ctx.prec = len(value) + 20
        values = [Decimal(match[key].replace(',', ''))
                  for key in ('lower', 'upper') if match[key] is not None]
        values = [n * (Decimal(10) ** _EXPONENTS[match['scale'].lower()]) for n in values]
        largest = max(abs(n) for n in values)
        exponent, unit = next(((e, u) for e, u in [(12, '万亿'), (8, '亿'), (4, '万')]
                               if largest >= Decimal(10) ** e), (0, ''))
        def decimal(n):
            text = format(n / (Decimal(10) ** exponent), 'f')
            return text.rstrip('0').rstrip('.') if '.' in text else text
        return '–'.join(decimal(n) for n in values) + unit


def validate_quantity_tokens(template, values):
    """A protected quantity already includes its scale, so reject added scales."""
    for i, value in enumerate(values):
        if chinese_quantity(value) is not None:
            for match in re.finditer(re.escape(f'⟪KEEP_{i}⟫'), template):
                if re.match(r'\s*(?:万亿|十亿|百万|亿|万|千|百|兆)', template[match.end():]):
                    raise ValueError('Protected quantity already includes its scale; do not append a Chinese scale')
