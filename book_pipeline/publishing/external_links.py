"""Source-owned external destinations; no network access or inferred URLs."""
import re
from urllib.parse import quote, urlsplit


def external_url(value):
    if not isinstance(value, str) or re.search(r'[\s\x00-\x1f\x7f]', value):
        return None
    try:
        parsed = urlsplit(value)
        if parsed.scheme.lower() not in {'http', 'https'} or not parsed.hostname:
            return None
        parsed.port  # Reject malformed authority/port syntax as well.
    except ValueError:
        return None
    # Keep URI separators and existing percent escapes. Encode characters
    # that cannot safely be literal TeX, including braces and backslashes.
    return quote(value, safe=":/?#[]@!$&'()*+,;=%-._~")


def external_link_tex(url, label):
    # hyperref decodes these escapes in a destination rather than typesetting
    # them. Keep identifiers, query strings, percent escapes and fragments.
    target = re.sub(r'([%#&_])', r'\\\1', url)
    return r'\BookExternalLink{' + target + '}{' + label + '}'
