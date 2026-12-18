import re


def normalize_text(text: str) -> list[str]:
    cleaned = re.sub(r"[^\w\s]", " ", (text or "").lower())
    return [w for w in cleaned.split() if w]


def compute_wer(reference: str, hypothesis: str) -> float:
    """Tính Word Error Rate (WER) theo khoảng cách Levenshtein chuẩn hóa (thuần Python)."""
    ref = normalize_text(reference)
    hyp = normalize_text(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0

    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,      # deletion
                dp[i][j - 1] + 1,      # insertion
                dp[i - 1][j - 1] + cost,  # substitution
            )
    return round(dp[n][m] / n, 4)


def compute_keyword_recall(it_terms: list[str], hypothesis: str) -> float:
    if not it_terms:
        return 1.0
    hyp_lower = (hypothesis or "").lower()
    hits = sum(1 for term in it_terms if term.lower() in hyp_lower)
    return round(hits / len(it_terms), 4)
