"""Conservative Greek math weight evidence shared by ingestion and review."""
from collections import Counter
import re

GREEK = dict(zip(
    ('alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa '
     'lambda mu nu xi pi varpi rho varrho sigma varsigma tau upsilon phi varphi '
     'chi psi omega Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega').split(),
    'αβγδϵεζηθϑικλμνξπϖρϱσςτυϕφχψωΓΔΘΛΞΠΣΥΦΨΩ'))
_GREEK_ALIASES = str.maketrans({'µ': 'μ', 'Ω': 'Ω'})


def canonical_greek(text):
    """Unify encoded micro/ohm aliases without merging distinct math glyphs."""
    return text.translate(_GREEK_ALIASES)


def tex_greek_weight(formula):
    """Count a small, explicit TeX subset; unknown weight switches abstain."""
    tokens = re.findall(r'%[^\n]*|\\[A-Za-z]+|\\.|[{}*]|[^\\{}%*]+', formula)
    total, bold = Counter(), Counter()

    def group(pos, weight=False, skip=False, nested=False):
        while pos < len(tokens):
            token = tokens[pos]; pos += 1
            if token.startswith('%'):
                continue
            if token == '}':
                if not nested: raise ValueError('unmatched group')
                return pos
            if token == '{':
                pos = group(pos, weight, skip, True)
                continue
            if token in {r'\boldsymbol', r'\bm', r'\mathbf', r'\mathit', r'\mathrm',
                         r'\mathnormal', r'\text', r'\operatorname', r'\tag'}:
                while pos < len(tokens) and tokens[pos].isspace(): pos += 1
                # The amsmath star controls operator limits, not the weight
                # of the surrounding Greek variables. Keep its label hidden
                # just as for the unstarred operator, including spaced stars.
                if token == r'\operatorname' and pos < len(tokens) and tokens[pos] == '*':
                    pos += 1
                    while pos < len(tokens) and tokens[pos].isspace(): pos += 1
                if pos == len(tokens) or tokens[pos] != '{':
                    raise ValueError('unsupported unbraced command')
                hidden = token in {r'\text', r'\operatorname', r'\tag'}
                style = ('all' if token in {r'\boldsymbol', r'\bm'} or weight == 'all' else
                         'capital' if token == r'\mathbf' else weight)
                pos = group(pos+1, style, skip or hidden, True)
                continue
            if token in {r'\bf', r'\boldmath', r'\mathversion', r'\symbf',
                         r'\symbfit', r'\mathbfit', r'\newcommand', r'\def',
                         r'\pmb', r'\unboldmath', r'\textbf'}:
                raise ValueError('unsupported font or macro')
            symbols = ([GREEK[token[1:]]] if token.startswith('\\') and token[1:] in GREEK
                       else [c for c in canonical_greek(token) if c in GREEK.values()]
                       if not token.startswith('\\') else [])
            if not skip:
                for symbol in symbols:
                    total[symbol] += 1
                    if weight == 'all' or weight == 'capital' and symbol.isupper():
                        bold[symbol] += 1
        if nested: raise ValueError('unclosed group')
        return pos

    try:
        group(0)
    except ValueError:
        return None
    return total, bold



def native_greek_weight_mismatches(formula, spans):
    """Compare only complete Greek counts in recognized native math fonts.

    Unknown font evidence or TeX style syntax abstains. This validates a
    transcription; it never guesses a replacement or changes source spans.
    """
    counts = tex_greek_weight(formula)
    if counts is None:
        return []
    total, bold = counts
    native, native_bold, unknown = Counter(), Counter(), set()
    for span in spans:
        font = re.sub(r"^[A-Z]{6}\+", "", span.get("font", ""))
        symbols = [c for c in canonical_greek(span.get("text", ""))
                   if c in GREEK.values()]
        if not re.fullmatch(r"CM(?:MI(?:B)?|BX|R)\d+", font):
            unknown.update(symbols)
            continue
        native.update(symbols)
        if re.fullmatch(r"CM(?:MIB|BX)\d+", font):
            native_bold.update(symbols)
    return [dict(symbol=symbol, native_count=native[symbol], tex_count=total[symbol],
                 native_bold_count=native_bold[symbol], tex_bold_count=bold[symbol])
            for symbol in sorted(native) if symbol not in unknown
            and native[symbol] == total[symbol]
            and native_bold[symbol] != bold[symbol]]


def native_greek_weight_issues(formula, spans):
    return [row['symbol'] for row in native_greek_weight_mismatches(formula, spans)]
