from store import Store


def summarize(entries):
    s = Store()
    for key, value in entries.items():
        s.set(key, value)
    return s.get("total", 0) + s.get("tax", 0)
