from __future__ import annotations

import ipaddress
import re
from urllib.parse import urlsplit

URL_RE = re.compile(r"(?i)\b(?:https?://|www\.)[^\s<>\"'`]+")
SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly",
              "cutt.ly", "rb.gy", "shorturl.at", "lnkd.in", "rebrand.ly", "s.id"}


def extract_urls(text: str) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for match in URL_RE.findall(text or ""):
        candidate = match.rstrip(".,;:!?)]}")
        if candidate.lower().startswith("www."):
            candidate = "http://" + candidate
        if candidate not in seen:
            found.append(candidate)
            seen.add(candidate)
    return found


def inspect_url(value: str) -> dict:
    try:
        parsed = urlsplit(value if "://" in value else f"https://{value}")
        host = (parsed.hostname or "").rstrip(".").lower()
        if not host:
            return {"url": value, "host": "", "risk": "invalid", "score": 0.0,
                    "indicators": ["URL has no hostname"], "valid": False}
        try:
            ipaddress.ip_address(host)
            is_ip = True
        except ValueError:
            is_ip = False
        unicode_host = any(ord(char) > 127 for char in host)
        labels = host.split(".")
        checks = []
        if is_ip:
            checks.append("Hostname is an IP address")
        if host in SHORTENERS:
            checks.append("Host matches a commonly used URL shortener")
        if len(labels) >= 5:
            checks.append("Hostname has an unusually deep subdomain structure")
        if unicode_host or "xn--" in host:
            checks.append("Hostname contains Unicode or punycode characters")
        if parsed.scheme.lower() not in {"https"}:
            checks.append("URL does not use HTTPS (certificate was not checked)")
        score = min(1.0, len(checks) / 5)
        risk = "high" if len(checks) >= 3 else "medium" if len(checks) == 2 else "low" if checks else "no listed structural flags"
        try:
            display_host = host.encode("idna").decode("ascii") if unicode_host else host
        except UnicodeError:
            display_host = host
        return {"url": value, "host": display_host, "risk": risk, "score": score,
                "indicators": checks, "valid": True, "https": parsed.scheme.lower() == "https",
                "is_ip_address": is_ip, "is_shortener": host in SHORTENERS,
                "deep_subdomain": len(labels) >= 5, "unicode_or_punycode": unicode_host or "xn--" in host}
    except ValueError:
        return {"url": value, "host": "", "risk": "invalid", "score": 0.0,
                "indicators": ["URL could not be parsed"], "valid": False}
