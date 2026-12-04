"""Betting-only feature definitions: the baseline every behavioral claim must beat.

Leakage policy, non-negotiable: behavioral feature columns must never encode
betting information. Bet size correlates with hand strength, so a "behavioral"
model that can see chip-stack pixels or bet-timing-derived amount proxies will
look brilliant and mean nothing. The two column groups are disjoint by
construction and asserted disjoint in the training entrypoint.
"""

import math

# One row per Decision. These columns come from the game-state stage only.
BETTING_FEATURES = [
    "street_idx",        # 0..3 for preflop..river
    "bet_to_pot",        # committed amount / pot before action (0 for passive)
    "pot_odds",          # to_call / (pot_before + to_call)
    "is_aggressive",     # bet/raise/all-in vs check/call/fold
    "n_prior_raises",    # aggressive actions earlier in the hand
    "spr",               # stack-to-pot ratio at decision time
    "position_idx",      # rough preflop action order
    "players_in_hand",   # not yet folded at window start
]

TIMING_FEATURES = [
    # Time-to-act sits in a gray zone: it is behavioral, but it is also
    # visible in any hand history. It gets its own ablation group, never
    # mixed into the betting baseline.
    "time_to_act_s",
]

STREET_IDX = {"preflop": 0, "flop": 1, "turn": 2, "river": 3}
AGGRESSIVE = {"bet", "raise", "all_in"}
POSITION_IDX = {
    "SB": 0, "BB": 1, "3B": 2, "ST": 2, "STRADDLE": 2, "4B": 3,
    "UTG": 4, "UTG+1": 4, "MP": 5, "MP1": 5, "MP2": 5,
    "LJ": 6, "HJ": 7, "CO": 8, "BTN": 9,
}


def betting_features(decision: dict, hand: dict) -> dict:
    """BETTING_FEATURES for one Decision, using its Hand for context."""
    pot = decision.get("pot_before")
    amount = decision.get("amount")
    to_call = decision.get("to_call")
    stack = decision.get("stack_before")
    aggressive = decision.get("action") in AGGRESSIVE

    n_prior_raises = sum(
        1
        for a in hand.get("actions", [])
        if a["action"] in AGGRESSIVE and a["t"] < decision["t_end"]
    )
    folded_before = {
        a["player"]
        for a in hand.get("actions", [])
        if a["action"] == "fold" and a["t"] <= decision["t_start"]
    }
    players_in = len([p for p in hand.get("players", []) if p not in folded_before])

    def ratio(a, b):
        if a is None or not b:
            return math.nan
        return a / b

    def log_ratio(a, b):
        # bet_to_pot and spr are legitimately heavy-tailed (an all-in over
        # a limped pot runs into the hundreds); log1p keeps LOSO scalers
        # sane when the tail mass differs across sessions.
        r = ratio(a, b)
        return math.log1p(r) if not math.isnan(r) and r >= 0 else math.nan

    return {
        "street_idx": STREET_IDX.get(decision.get("street"), math.nan),
        "bet_to_pot": log_ratio(amount, pot) if aggressive else 0.0,
        "pot_odds": (
            to_call / (pot + to_call) if to_call is not None and pot else math.nan
        ),
        "is_aggressive": float(aggressive),
        "n_prior_raises": n_prior_raises,
        "spr": log_ratio(stack, pot),
        "position_idx": POSITION_IDX.get(decision.get("position") or "", math.nan),
        "players_in_hand": players_in,
        "time_to_act_s": max(0.0, decision["t_end"] - decision["t_start"]),
    }
