"""Feature extraction functions for URLs and email text.

Each function focuses on a single security signal and is kept concise and readable.
"""

from __future__ import annotations
import re
from urllib.parse import urlparse

# Keywords frequently seen in credential harvesting and social engineering attacks
SUSPICIOUS_KEYWORDS = (
    "login",
    "verify",
    "secure",
    "account",
    "update",
    "banking",
    "bank",
    "password",
    "billing",
    "signin",
    "confirm",
)

# High-urgency terms designed to induce panic and hasty clicks
URGENCY_WORDS = (
    "urgent",
    "immediately",
    "suspended",
    "terminated",
    "unauthorized",
    "action required",
    "24 hours",
    "locked",
    "alert",
    "expire",
)

# Popular URL shorteners that attackers leverage to hide true destinations
SHORTENERS = (
    "bit.ly",
    "tinyurl.com",
    "t.co",
    "goo.gl",
    "ow.ly",
    "is.gd",
    "buff.ly",
    "cutt.ly",
    "rb.gy",
)

# Common enterprise and consumer brands spoofed in phishing subdomains
TARGET_BRANDS = (
    "paypal",
    "google",
    "apple",
    "microsoft",
    "netflix",
    "amazon",
    "facebook",
    "chase",
    "wellsfargo",
)

# Regex to match IPv4 addresses in hostname or plain text
IP_REGEX = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")

# Regex to find web links inside message bodies
URL_REGEX = re.compile(r"https?://[^\s<>\"']+|www\.[^\s<>\"']+", re.IGNORECASE)


def extract_urls(text: str) -> list[str]:
    """Find all HTTP/HTTPS and www URLs inside a given string.

    Why: Phishing detection starts by isolating all actionable hyperlinks in the message.
    """
    matches = URL_REGEX.findall(text)
    # Standardize links missing scheme so urllib parses hostnames accurately
    return [f"http://{m}" if m.startswith("www.") else m for m in matches]


def normalize_url(url: str) -> str:
    """Ensure a URL has a scheme before parsing.

    Why: Bare domains like 'evil.com' fail urlparse netloc resolution without a scheme.
    """
    url = url.strip()
    if not url.startswith(("http://", "https://")):
        return f"http://{url}"
    return url


def has_ip_host(url: str) -> int:
    """Check if the hostname is a raw IP address instead of a domain name.

    Why: Legitimate businesses use branded domains; attackers use raw IPs to bypass DNS reputation.
    """
    parsed = urlparse(normalize_url(url))
    host = parsed.hostname or ""
    return 1 if IP_REGEX.fullmatch(host) else 0


def is_shortener(url: str) -> int:
    """Check if the URL belongs to a known link shortening service.

    Why: Shorteners obscure the malicious payload destination from casual inspection.
    """
    parsed = urlparse(normalize_url(url))
    host = (parsed.hostname or "").lower()
    return 1 if any(host == s or host.endswith(f".{s}") for s in SHORTENERS) else 0


def count_subdomains(url: str) -> int:
    """Count subdomains preceding the main domain.

    Why: Deep subdomain nesting (e.g. secure.login.paypal.attacker.com) is used to mislead victims.
    """
    parsed = urlparse(normalize_url(url))
    host = parsed.hostname or ""
    parts = [p for p in host.split(".") if p]
    # Subtract 2 for domain + TLD (e.g., example.com has 0 subdomains)
    return max(0, len(parts) - 2)


def has_brand_in_subdomain(url: str) -> int:
    """Detect brand names embedded inside subdomains of an unrelated domain.

    Why: Scammers craft names like paypal.com.attacker-domain.org to mimic trusted services.
    """
    parsed = urlparse(normalize_url(url))
    host = (parsed.hostname or "").lower()
    parts = [p for p in host.split(".") if p]
    if len(parts) <= 2:
        return 0
    # Inspect subdomains excluding registered domain and top-level domain
    subdomain_str = ".".join(parts[:-2])
    return 1 if any(brand in subdomain_str for brand in TARGET_BRANDS) else 0


def count_suspicious_url_keywords(url: str) -> int:
    """Count security and credential keywords present in the URL string.

    Why: Phishing lures frequently repeat words like 'login', 'verify', or 'secure' in query paths.
    """
    lowered = url.lower()
    return sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in lowered)


def count_urgency_words(text: str) -> int:
    """Count panic-inducing phrases inside an email body.

    Why: Social engineering exploits human stress by demanding fast action to avoid penalties.
    """
    lowered = text.lower()
    return sum(1 for word in URGENCY_WORDS if word in lowered)


def count_links(text: str) -> int:
    """Count how many hyperlinks are present in the text.

    Why: Phishing emails often bombard readers with multiple duplicate click targets.
    """
    return len(extract_urls(text))


def extract_url_features(url: str) -> dict[str, float]:
    """Extract standard numerical features from a single URL.

    Why: Tabular features give tree models clear, explainable decision boundaries.
    """
    norm = normalize_url(url)
    parsed = urlparse(norm)
    host = parsed.hostname or ""

    return {
        "url_length": float(len(url)),
        "num_dots": float(url.count(".")),
        "num_hyphens": float(url.count("-")),
        "has_at": float(1 if "@" in url else 0),
        "is_ip": float(has_ip_host(norm)),
        "is_https": float(1 if norm.startswith("https://") else 0),
        "num_subdomains": float(count_subdomains(norm)),
        "num_digits": float(sum(c.isdigit() for c in url)),
        "suspicious_url_keywords": float(count_suspicious_url_keywords(url)),
        "is_shortener": float(is_shortener(norm)),
        "brand_in_subdomain": float(has_brand_in_subdomain(norm)),
    }


def extract_text_features(text: str) -> dict[str, float]:
    """Extract heuristic text signals from an email or message body.

    Why: High urgency combined with credential keywords strongly correlates with phishing.
    """
    return {
        "urgency_word_count": float(count_urgency_words(text)),
        "link_count": float(count_links(text)),
        "text_length": float(len(text)),
    }


def extract_features_dict(text_or_url: str) -> dict[str, float]:
    """Extract a combined feature vector for any input (URL, email, or mixed).

    Why: Provides a unified representation regardless of whether the user pasted a link or an email.
    """
    urls = extract_urls(text_or_url)
    # If the user pasted a bare domain/URL without scheme, treat the whole input as a candidate URL
    if not urls and ("." in text_or_url and not text_or_url.strip().count(" ") > 1):
        urls = [text_or_url.strip()]

    # Extract URL features from the primary URL (or zeros if no URL exists)
    if urls:
        url_feats = extract_url_features(urls[0])
    else:
        url_feats = {
            "url_length": 0.0,
            "num_dots": 0.0,
            "num_hyphens": 0.0,
            "has_at": 0.0,
            "is_ip": 0.0,
            "is_https": 0.0,
            "num_subdomains": 0.0,
            "num_digits": 0.0,
            "suspicious_url_keywords": 0.0,
            "is_shortener": 0.0,
            "brand_in_subdomain": 0.0,
        }

    text_feats = extract_text_features(text_or_url)
    combined = {**url_feats, **text_feats}
    return combined


def find_suspicious_parts(text: str) -> list[str]:
    """Identify exact suspicious substrings (IPs, shorteners, keywords, brands) for UI highlighting.

    Why: Highlighting specific triggers helps users understand why an item was flagged.
    """
    found: list[str] = []
    lowered = text.lower()

    # Detect raw IP addresses
    for ip in IP_REGEX.findall(text):
        if ip not in found:
            found.append(ip)

    # Detect shortener domains
    for short in SHORTENERS:
        if short in lowered and short not in found:
            found.append(short)

    # Detect brand names in subdomains
    for url in extract_urls(text):
        norm = normalize_url(url)
        if has_brand_in_subdomain(norm):
            parsed = urlparse(norm)
            host = parsed.hostname or ""
            for brand in TARGET_BRANDS:
                if brand in host and brand not in found:
                    found.append(brand)

    # Detect urgency phrases and suspicious keywords
    all_terms = list(SUSPICIOUS_KEYWORDS) + list(URGENCY_WORDS)
    for term in all_terms:
        # Use regex boundary where possible for clean substring matching
        pattern = re.compile(rf"\b{re.escape(term)}\b", re.IGNORECASE)
        for match in pattern.finditer(text):
            word = match.group()
            if word not in found and word.lower() not in [f.lower() for f in found]:
                found.append(word)

    return found
