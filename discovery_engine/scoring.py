DEFAULT_WEIGHTS = {
    "reach": 25,
    "evidence_strength": 20,
    "breadth": 15,
    "business_metric_link": 20,
    "confidence_after_validation": 20,
}


def calculate_reach_share(reach_count: int, eligible_denominator: int) -> float:
    if eligible_denominator <= 0:
        raise ValueError("eligible denominator must be positive")
    if reach_count < 0 or reach_count > eligible_denominator:
        raise ValueError("reach count must be between zero and the denominator")
    return reach_count / eligible_denominator * 100


def calculate_weighted_score(
    scores: dict,
    weights: dict,
    owner: str,
    rationales: dict,
) -> float:
    if not owner or not str(owner).strip():
        raise ValueError("owner is required")
    if sum(weights.values()) != 100:
        raise ValueError("weights must total 100")
    for factor in ("business_metric_link", "confidence_after_validation"):
        if not rationales.get(factor) or not str(rationales[factor]).strip():
            raise ValueError("rationale is required")
    total = 0.0
    for factor, weight in weights.items():
        score = scores.get(factor)
        if not isinstance(score, (int, float)) or score < 0 or score > 5:
            raise ValueError("scores must be between 0 and 5")
        total += float(score) * float(weight) / 100
    return total * 20
