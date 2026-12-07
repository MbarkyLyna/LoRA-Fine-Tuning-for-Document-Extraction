"""Token-level OCR noise. Operates per token so gold labels stay aligned."""
from __future__ import annotations

import random

CONFUSE = {
    "0": "O", "O": "0", "1": "l", "l": "1", "I": "1", "5": "S", "S": "5", "8": "B", "B": "8",
    "2": "Z", "Z": "2", "6": "b", "9": "g", "e": "c", "c": "e", "a": "o", "o": "a",
    ",": ".", ".": ",", "m": "rn",
}


def corrupt_token(tok: str, p: float, rng: random.Random) -> list[str]:
    """Return 1 piece (possibly corrupted) or 2 pieces (spurious space inserted)."""
    if p <= 0:
        return [tok]
    out = []
    for c in tok:
        if rng.random() < p:
            op = rng.choice(["sub", "sub", "sub", "del", "dup"])
            if op == "sub":
                out.append(CONFUSE.get(c, c))
            elif op == "dup":
                out.append(c + c)
            elif len(tok) > 1:
                continue  # delete
            else:
                out.append(c)
        else:
            out.append(c)
    s = "".join(out) or tok
    if len(s) >= 3 and rng.random() < p * 0.5:
        k = rng.randint(1, len(s) - 1)
        return [s[:k], s[k:]]
    return [s]


def apply_noise(lines: list[list[tuple[str, str]]], p: float, rng: random.Random):
    if p <= 0:
        return lines
    new = []
    for line in lines:
        nl = []
        for tok, lab in line:
            for piece in corrupt_token(tok, p, rng):
                nl.append((piece, lab))
        new.append(nl)
    return new


def apply_structural(lines, rng: random.Random, p_merge=0.08, p_drop=0.04, p_swap=0.04):
    """Layout-level OCR failures that per-character noise cannot produce: two lines merged into one, a line
    dropped entirely (its gold value then becomes unrecoverable, as on a real missed line), and adjacent lines
    swapped (column/reading-order errors). Token labels travel with their tokens so CRF supervision stays aligned."""
    out, i = [], 0
    while i < len(lines):
        r = rng.random()
        if r < p_drop:
            i += 1
        elif r < p_drop + p_merge and i + 1 < len(lines):
            out.append(lines[i] + lines[i + 1]); i += 2
        elif r < p_drop + p_merge + p_swap and i + 1 < len(lines):
            out += [lines[i + 1], lines[i]]; i += 2
        else:
            out.append(lines[i]); i += 1
    return out
