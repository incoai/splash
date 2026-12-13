def apply_discount(price, pct):
    """Return the price after applying a pct percent discount."""
    return round(price * (1 + pct / 100.0), 2)


def split_bill(total, people):
    """Split a bill evenly, rounded to cents."""
    return round(total / people, 2)
