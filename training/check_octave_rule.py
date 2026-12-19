"""Does a sign in the measure hold for the same note in another octave? Counted on the real-page labels.

homr.makam_key keeps the measure's accidentals per letter and octave. On the Mus2 pages of SymbTr a sign holds in
every octave (the two rules differ on 41 notes of the 1,345 audited works, and the .mu2 file agrees with "every
octave" on 39). The labels of the real pages (datasets/*-real: readings of handwriting and of older prints,
checked note by note against SymbTr when they were built) say the opposite, and this counts it.

For every note that sounds differently by the two rules, the label tells what SymbTr said of the sounding the
rule per octave gives:
- pitch and accidental stated: it agreed with SymbTr, so the rule per octave is right there;
- accidental '?' and pitch stated: it disagreed with SymbTr (whether "every octave" would agree is not known);
- pitch '?': the note was not lined up with SymbTr, nothing is known.

    python -m training.check_octave_rule            (19.12.2026: 207 agree, 33 disagree, 20 not lined up)
"""

import collections
import sys
from pathlib import Path

from homr.makam_key import MEASURE_ENDS, commas_for_lift, lift_for_commas
from homr.transformer.vocabulary import EncodedSymbol, key_accidental

DATASETS = ("atkosar-real", "erdincbal-real", "omarsiv-real", "trt-real")
AGREES = "agrees with SymbTr"
DISAGREES = "disagrees with SymbTr"
UNKNOWN = "not lined up"


def soundings(symbols: list[EncodedSymbol], per_octave: bool) -> list[str | None]:
    """What each note sounds (None: not a note), the measure's signs kept per octave or per letter. Ties as
    homr.makam_key.resolve_sounding has them."""
    signature: dict[str, int] = {}
    measure: dict[str, int] = {}
    tied: dict[str, int] = {}
    result: list[str | None] = []
    previous = ""
    for symbol in symbols:
        value = None
        if symbol.rhythm == key_accidental:
            if previous != key_accidental:
                signature.clear()
            commas = commas_for_lift(symbol.lift)
            if commas is not None:
                signature[symbol.pitch[0]] = commas
        elif any(symbol.rhythm.startswith(mark) for mark in MEASURE_ENDS):
            measure.clear()
        elif symbol.rhythm.startswith("note") and symbol.pitch[:1] in "ABCDEFG" and symbol.pitch[:1]:
            place = symbol.pitch if per_octave else symbol.pitch[0]
            drawn = commas_for_lift(symbol.lift)
            if "tieStop" in symbol.articulation and symbol.pitch in tied:
                commas = tied[symbol.pitch]
            elif drawn is not None:
                commas = measure[place] = drawn
            else:
                commas = measure.get(place, signature.get(symbol.pitch[0], 0))
            if "tieStart" in symbol.articulation or "tieStop" in symbol.articulation:
                tied[symbol.pitch] = commas
            value = lift_for_commas(commas)
        previous = symbol.rhythm
        result.append(value)
    return result


def count(index: Path) -> tuple[collections.Counter[str], int]:
    found: collections.Counter[str] = collections.Counter()
    notes = 0
    for line in index.read_text(encoding="utf-8").splitlines():
        rows = [row.split() for row in Path(line.split(",")[-1]).read_text(encoding="utf-8").splitlines()]
        rows = [row for row in rows if len(row) == 5]  # noqa: PLR2004
        symbols = [EncodedSymbol(*[cell.lstrip("?") for cell in row]) for row in rows]
        per_octave, every_octave = soundings(symbols, True), soundings(symbols, False)
        for row, one, other in zip(rows, per_octave, every_octave, strict=True):
            notes += one is not None
            if one == other:
                continue
            if row[1].startswith("?"):
                found[UNKNOWN] += 1
            else:
                found[DISAGREES if row[2].startswith("?") else AGREES] += 1
    return found, notes


def main() -> int:
    total: collections.Counter[str] = collections.Counter()
    for name in DATASETS:
        index = Path("datasets") / name / "index_train.txt"
        if not index.exists():
            print(f"{name}: no {index}")
            continue
        found, notes = count(index)
        total.update(found)
        print(f"{name:15s} notes {notes:7d}, the rules differ on {sum(found.values()):4d}: per octave "
              f"{found[AGREES]} {AGREES}, {found[DISAGREES]} {DISAGREES}, {found[UNKNOWN]} {UNKNOWN}")
    print(f"{'all':15s} the rules differ on {sum(total.values())}: per octave {total[AGREES]} {AGREES}, "
          f"{total[DISAGREES]} {DISAGREES}, {total[UNKNOWN]} {UNKNOWN}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
