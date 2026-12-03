"""Player-name resolution shared by the CLI (--lock/--ban) and ask.py."""


def resolve_players(season, names):
    out = []
    p = season.players
    for n in names or []:
        if str(n).isdigit():
            out.append(int(n))
            continue
        hit = p[p["web_name"].str.lower() == n.lower()]
        if hit.empty:
            hit = p[p["web_name"].str.lower().str.contains(n.lower(), regex=False)]
        if len(hit) != 1:
            raise SystemExit(f"Couldn't pin down player '{n}' ({len(hit)} matches). Use the FPL id instead.")
        out.append(int(hit.index[0]))
    return tuple(out)


def resolve_player(season, name):
    """Single-name convenience wrapper for ask.py's intent matching."""
    return resolve_players(season, [name])[0]
