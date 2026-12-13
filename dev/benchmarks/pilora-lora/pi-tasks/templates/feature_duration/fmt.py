def format_bytes(n):
    """Human readable byte size, e.g. 1536 -> '1.5 KB'."""
    units = ["B", "KB", "MB", "GB", "TB"]
    value = float(n)
    for unit in units:
        if value < 1024 or unit == units[-1]:
            return f"{value:.1f} {unit}"
        value /= 1024.0
