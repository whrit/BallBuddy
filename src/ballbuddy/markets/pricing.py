"""Read-only venue comparisons; paper settlement with explicit pushes."""

import math


def odds_break_even(decimal):
    if not math.isfinite(decimal) or decimal <= 1:
        raise ValueError("invalid decimal odds")
    return 1 / decimal


def no_vig(decimals):
    p = [odds_break_even(d) for d in decimals]
    return [x / sum(p) for x in p]


def fee(price, quantity=100, multiplier=1):
    if not 0 < price < 1 or quantity <= 0:
        raise ValueError("invalid price or quantity")
    return (
        math.ceil(100 * multiplier * 0.07 * quantity * price * (1 - price) - 1e-10)
        / 100
    )


def quote_compare(p_yes, p_no, p_push, decimal=None, ask=None, quantity=100):
    if min(p_yes, p_no, p_push) < 0 or abs(p_yes + p_no + p_push - 1) > 1e-6:
        raise ValueError("invalid distribution")
    result = {}
    if decimal is not None:
        odds_break_even(decimal)
        result["sportsbook"] = {
            "break_even_conditional": 1 / decimal,
            "expected_return": p_yes * (decimal - 1) - p_no,
        }
    if ask is not None:
        if p_push > 0:
            raise ValueError("verify contract push/settlement equivalence first")
        cost = ask + fee(ask, quantity) / quantity
        result["kalshi"] = {"all_in_cost": cost, "expected_return": p_yes / cost - 1}
    return result


def paper_fill(ask, depth, quantity):
    if quantity <= 0 or depth < 0 or not 0 < ask < 1:
        raise ValueError("bad quote")
    filled = min(depth, quantity)
    return {
        "filled": filled,
        "unfilled": quantity - filled,
        "cost": filled * ask + (fee(ask, filled) if filled else 0),
        "price": ask,
    }
