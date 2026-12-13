from etl import load, summarize, success_rate, top_user


def test_load_rows():
    rows = load("data.csv")
    assert len(rows) == 4
    assert rows[0] == ("amy", 100, "ok")


def test_summarize_total():
    stats = summarize(load("data.csv"))
    assert stats["amy"]["total"] == 125
    assert stats["bob"]["ok"] == 0


def test_success_rate():
    rate = success_rate(load("data.csv"))
    assert rate["amy"] == 1.0
    assert rate["bob"] == 0.0
    assert abs(rate["cid"] - 1.0) < 1e-9


def test_top_user():
    assert top_user(load("data.csv")) == "amy"


def test_top_user_tie():
    rows = [("bob", 100, "ok"), ("amy", 100, "ok")]
    assert top_user(rows) == "amy"
