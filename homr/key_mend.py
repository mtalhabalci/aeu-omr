"""The staffs of a score agree on their key signature where a staff's own reading was in doubt.

Every staff is read on its own. A signature printed alike on each staff is therefore read anew each time, and
nothing tells one reading of the others: on TRT's folk-music pages the flat with a small 2 beside it (the B two
commas flat) comes out as that on most staffs, and on some as a plain flat, or as a flat on B and another on E
where the 2 stands. The notes of such a staff then sound by a signature its page does not print.

What the staffs share is put to use here. For every signature read at the opening of some staff, the decoder is
asked how likely it finds it at the opening of each staff (ScoreDecoder.score_signatures: the signs fed as if
read). A staff then takes the signature its neighbours read when its own reading was a near thing:

- each staff votes for every signature by the log-probability it gives it, but against none by more than
  MAX_GIVEN_UP below its best -- one staff sure of its own reading does not outvote the rest;
- a signature that is another signature read in the work without the small digit of a sign (the flat on B where
  others read the flat with a 2) counts DIGIT_DROPPED_COST less likely on every staff: the reader drops the
  digit and is sure of it, and does not make one up (of 737 staffs printed with a digit it dropped 300; of 1,241
  printed without, it read a digit on one);
- a change of signature from one staff to the next costs CHANGE_COST, so a signature that holds for several
  staffs is a section in another makam and stays (a signature restated inside a staff announces a change: after
  that staff a change is free);
- a staff is given the other signature only if the decoder found it at most MAX_GIVEN_UP less likely than the one
  it read. A staff sure of its reading keeps it whatever the others say, and is reported as differing.

A staff that opens without a signature is left without one: old prints give the signature once, and the notes
take the signature before them anyway (homr.makam_key).

Measured on 165 works read with more than one signature (1,978 staffs labelled by eye; servis/OKU_BENI.md): the
staffs with the right signature went from 68.0 % to 82.7 % (311 mended, 21 spoilt), and of 172 staffs where the
signature truly changes none was spoilt. Without the cost of a dropped digit it was 77.8 %: where most staffs
were read without the digit, the staffs read rightly were given the plain flat too. What is left: a sign lost on
most staffs of a poor scan is still taken from the staffs that have it; the works printed with digits had only
two staffs where the signature truly changes, so a section that goes from the flat with a digit to the plain
flat is hardly tried; and a signature read on no staff of the work cannot be given to any.
"""

import math
from collections.abc import Callable
from copy import copy

from homr.transformer.vocabulary import EncodedSymbol, key_accidental

# the signs of a key signature in the order they are drawn: (pitch, accidental)
Signature = tuple[tuple[str, str], ...]

# log-probability: a staff's own reading gives way to one at most this much less likely on that staff, and a
# staff counts against a signature by at most this much
MAX_GIVEN_UP = 3.0
# log-probability a change of signature between two staffs costs
CHANGE_COST = 4.0

# log-probability every staff counts against a signature that is another one read in the work with a digit dropped
DIGIT_DROPPED_COST = 2.0
# the signs drawn with a small digit beside them: the flats and sharps of 2 and of 3 commas
DIGIT_LIFTS = frozenset({"flat2", "flat3", "sharp2", "sharp3"})

MENDED = "duzeltildi"  # the staff was given the signature of its neighbours
DIFFERS = "uyusmuyor"  # the staff keeps a signature other than the one before it, unannounced


def opening_signature(symbols: list[EncodedSymbol]) -> tuple[int, int]:
    """Where a staff's opening signature stands in its reading, [first, last): the signs that follow its clef.
    first == last for a staff that opens without one."""
    first = 0
    while first < len(symbols) and symbols[first].rhythm.startswith("clef"):
        first += 1
    last = first
    while last < len(symbols) and symbols[last].rhythm == key_accidental:
        last += 1
    return first, last


def signature_of(symbols: list[EncodedSymbol]) -> Signature:
    first, last = opening_signature(symbols)
    return tuple((s.pitch, s.lift) for s in symbols[first:last])


def _restated_inside(symbols: list[EncodedSymbol]) -> bool:
    _, last = opening_signature(symbols)
    return any(s.rhythm == key_accidental for s in symbols[last:])


def digits_dropped(reduced: Signature, rich: Signature) -> bool:
    """Whether reduced is rich read without the digit of one or more of its signs: as many signs, on the same
    notes, a flat with a digit become a flat without one (a sharp a sharp), every other sign the same. The B
    flat2 read as B flat5, "B flat2, E flat5" as "B flat5, E flat5"; not the B flat2 read as "B flat5, E flat5"
    (the digit taken for a sign: one sign more), nor a signature that lost a sign."""
    if len(reduced) != len(rich):
        return False
    of_reduced = {pitch[0]: lift for pitch, lift in reduced}
    of_rich = {pitch[0]: lift for pitch, lift in rich}
    if len(of_reduced) != len(reduced) or len(of_rich) != len(rich) or of_reduced.keys() != of_rich.keys():
        return False
    dropped = False
    for note, lift in of_rich.items():
        other = of_reduced[note]
        if other == lift:
            continue
        if lift not in DIGIT_LIFTS or other in DIGIT_LIFTS or other.rstrip("0123456789") != lift.rstrip("0123456789"):
            return False
        dropped = True
    return dropped


def _cheapest_path(costs: list[list[float]], change_cost: float, free: set[int]) -> list[int]:
    """One state per row at the least total cost: costs[i][k] for state k in row i, change_cost for every change
    of state from a row to the next, nothing after the rows in free."""
    states = range(len(costs[0]))
    best = list(costs[0])
    back: list[list[int]] = []
    for i in range(1, len(costs)):
        step = 0.0 if (i - 1) in free else change_cost
        cheapest = min(states, key=lambda k: best[k])
        came_from = [k if best[k] <= best[cheapest] + step else cheapest for k in states]
        best = [min(best[k], best[cheapest] + step) + costs[i][k] for k in states]
        back.append(came_from)
    state = min(states, key=lambda k: best[k])
    path = [state]
    for came_from in reversed(back):
        state = came_from[state]
        path.append(state)
    return path[::-1]


def choose_signatures(
    read: list[Signature],
    scores: list[list[float] | None],
    candidates: list[Signature],
    free: set[int] | None = None,
    change_cost: float = CHANGE_COST,
    max_given_up: float = MAX_GIVEN_UP,
    digit_dropped_cost: float = DIGIT_DROPPED_COST,
) -> list[Signature]:
    """The signature each staff is to have. read[i] is the signature staff i was read with (empty: none),
    scores[i][k] the log-probability the decoder gives candidates[k] at its opening (None for a staff that was
    not scored: it keeps its reading and says nothing of the others), free the staffs after which a change of
    signature costs nothing. A candidate that is another candidate with a digit dropped costs digit_dropped_cost
    more on every staff; whether a staff gives up its own reading is decided by its scores alone, as before."""
    voting = [i for i, (signature, row) in enumerate(zip(read, scores, strict=True)) if signature and row is not None]
    if not voting:
        return list(read)
    reduced = [any(digits_dropped(candidate, other) for other in candidates) for candidate in candidates]
    costs = []
    for i in voting:
        row = scores[i]
        best = max(row)
        costs.append([min(best - value, max_given_up) + (digit_dropped_cost if reduced[k] else 0.0)
                      for k, value in enumerate(row)])
    place = {staff: n for n, staff in enumerate(voting)}
    # a change is free after a staff that restates the signature inside, also over staffs that do not vote
    free_rows = set()
    for staff in free or ():
        later = [n for n, voter in enumerate(voting) if voter > staff]
        if later and later[0] > 0:
            free_rows.add(later[0] - 1)
    path = _cheapest_path(costs, change_cost, free_rows)
    chosen = list(read)
    for i in voting:
        row = scores[i]
        wanted = path[place[i]]
        own = row[candidates.index(read[i])]
        if candidates[wanted] != read[i] and own - row[wanted] <= max_given_up:
            chosen[i] = candidates[wanted]
    return chosen


def mend_signatures(
    staffs: list[list[EncodedSymbol]],
    score: Callable[[int, list[EncodedSymbol], list[Signature]], list[float] | None],
    change_cost: float = CHANGE_COST,
    max_given_up: float = MAX_GIVEN_UP,
    digit_dropped_cost: float = DIGIT_DROPPED_COST,
) -> tuple[list[list[EncodedSymbol]], list[tuple[int, str]]]:
    """The staffs' symbols with their opening signatures made to agree, and what was found: (staff number from
    1, MENDED or DIFFERS). score(i, before, candidates) gives the decoder's log-probability of each candidate
    signature at the opening of staff i (from 0) after the symbols before it, or None for a staff that cannot be
    scored. It is called only when the staffs were read with more than one signature."""
    read = [signature_of(symbols) for symbols in staffs]
    candidates = sorted({signature for signature in read if signature},
                        key=lambda signature: (-read.count(signature), signature))
    if len(candidates) < 2:
        return staffs, []
    scores: list[list[float] | None] = []
    for i, symbols in enumerate(staffs):
        first, _ = opening_signature(symbols)
        scores.append(score(i, symbols[:first], candidates) if read[i] else None)
    free = {i for i, symbols in enumerate(staffs) if _restated_inside(symbols)}
    chosen = choose_signatures(read, scores, candidates, free, change_cost, max_given_up, digit_dropped_cost)

    mended: list[list[EncodedSymbol]] = []
    found: list[tuple[int, str]] = []
    before: Signature = ()
    announced = False
    for i, symbols in enumerate(staffs):
        if chosen[i] != read[i]:
            first, last = opening_signature(symbols)
            row = scores[i]
            # how sure the decoder is of the signature the staff now has, on this staff
            sureness = math.exp(row[candidates.index(chosen[i])]) if row is not None else None
            signs = []
            for pitch, lift in chosen[i]:
                sign = copy(symbols[first])
                sign.pitch, sign.lift, sign.confidence, sign.sounding = pitch, lift, sureness, None
                signs.append(sign)
            symbols = symbols[:first] + signs + symbols[last:]
            found.append((i + 1, MENDED))
        elif chosen[i] and before and chosen[i] != before and not announced:
            found.append((i + 1, DIFFERS))
        mended.append(symbols)
        if chosen[i]:
            before = chosen[i]
        announced = i in free
    return mended, found
