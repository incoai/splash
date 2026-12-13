from report import summarize


def test_sum():
    assert summarize({"total": 100, "tax": 13}) == 113


def test_defaults():
    assert summarize({"total": 5}) == 5


def test_missing_key_is_none():
    assert summarize({"tax": 7}) == 7
