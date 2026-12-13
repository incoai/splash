def parse_line(line):
    user, amount, status = line.strip().split(",")
    return user, int(amount), status


def load(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            rows.append(parse_line(line))
    return rows


def summarize(rows):
    stats = {}
    for user, amount, status in rows:
        s = stats.setdefault(user, {"total": 0, "ok": 0, "n": 0})
        s["total"] += amount
        s["n"] += 1
        if status == "ok":
            s["ok"] += 1
    return stats


def success_rate(rows):
    return {u: s["ok"] / s["n"] for u, s in summarize(rows).items()}


def top_user(rows):
    stats = summarize(rows)
    ranked = sorted(stats.items(), key=lambda kv: kv[1]["total"], reverse=True)
    return ranked[0][0]
