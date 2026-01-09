from typing import List, Dict, Tuple


def aggregate_evidence(claim_scores: List[List[Dict[str, float]]]) -> Tuple[int, str]:
    """
    Aggregate NLI scores across claims and their retrieved evidences.

    Strategy:
    - For each claim, take the max entailment and max contradiction among its evidences.
    - Compute averages across claims: mean_max_entail, mean_max_contra.
    - If mean_max_contra > mean_max_entail by margin OR contradiction ratio high, label 0.
      Else label 1.
    Returns (prediction, rationale).
    """
    if not claim_scores:
        return 0, "No evaluable claims/evidence."

    max_entails = []
    max_contras = []
    contra_wins = 0
    total = 0

    for ev_list in claim_scores:
        if not ev_list:
            continue
        total += 1
        me = max(x.get("entailment", 0.0) for x in ev_list)
        mc = max(x.get("contradiction", 0.0) for x in ev_list)
        max_entails.append(me)
        max_contras.append(mc)
        if mc > me:
            contra_wins += 1

    if total == 0:
        return 0, "No evaluable claims/evidence."

    mean_e = sum(max_entails) / len(max_entails)
    mean_c = sum(max_contras) / len(max_contras)
    ratio_contra_wins = contra_wins / total

    # Decision rule with conservative thresholds
    margin = mean_c - mean_e
    if (ratio_contra_wins >= 0.4 and margin > 0.05) or (mean_c > 0.5 and margin > 0.0):
        return 0, f"Contradictions dominate: mean_c={mean_c:.2f} > mean_e={mean_e:.2f}, contra_win_ratio={ratio_contra_wins:.2f}."
    else:
        return 1, f"Evidence tends to support backstory: mean_e={mean_e:.2f} >= mean_c={mean_c:.2f}."
