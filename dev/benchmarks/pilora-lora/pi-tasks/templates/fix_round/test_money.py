from money import apply_discount, split_bill


def test_discount_basic():
    assert apply_discount(100, 10) == 90.0


def test_discount_rounding():
    assert apply_discount(19.99, 25) == 14.99


def test_split():
    assert split_bill(100, 3) == 33.33


def test_split_zero():
    assert split_bill(0, 4) == 0.0
