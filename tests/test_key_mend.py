import math
import unittest

from homr.key_mend import DIFFERS, MENDED, digits_dropped, mend_signatures, opening_signature, signature_of
from homr.makam_key import resolve_sounding
from training.transformer.training_vocabulary import read_token_lines

FLAT2 = (("B4", "flat2"),)
FLAT5 = (("B4", "flat5"),)
TWO_FLATS = (("B4", "flat5"), ("E5", "flat5"))
HICAZ = (("B4", "flat4"), ("C5", "sharp4"))


def _staff(signature, body: str = "note_4 B4 _ _ upper\nbarline . . . ."):
    signs = [f"keyAccidental {pitch} {lift} _ upper" for pitch, lift in signature]
    return read_token_lines(["clef_G2 _ _ _ upper", *signs, *body.splitlines()])


def _scorer(table: list[dict]):
    """A decoder that gives staff i the log-probabilities of table[i] (a signature missing there: very unlikely)."""
    asked: list[int] = []

    def score(staff, before, candidates):
        asked.append(staff)
        return [table[staff].get(candidate, -20.0) for candidate in candidates]

    return score, asked


class TestKeyMend(unittest.TestCase):
    def test_opening_signature_follows_the_clef(self) -> None:
        staff = _staff(TWO_FLATS)
        self.assertEqual(opening_signature(staff), (1, 3))
        self.assertEqual(signature_of(staff), TWO_FLATS)
        self.assertEqual(signature_of(_staff(())), ())

    def test_staffs_that_agree_are_not_scored(self) -> None:
        staffs = [_staff(FLAT2), _staff(FLAT2), _staff(())]
        score, asked = _scorer([{}, {}, {}])
        mended, found = mend_signatures(staffs, score)
        self.assertIs(mended, staffs)
        self.assertEqual((found, asked), ([], []))

    def test_a_near_thing_takes_the_neighbours_signature(self) -> None:
        # the folk-music flat with a 2: staff 3 read the 2 as a flat on E, hardly surer of that than of the flat2
        sure = {FLAT2: -0.5, TWO_FLATS: -9.0}
        staffs = [_staff(FLAT2), _staff(FLAT2), _staff(TWO_FLATS), _staff(FLAT2)]
        score, _ = _scorer([sure, sure, {FLAT2: -1.1, TWO_FLATS: -0.8}, sure])
        mended, found = mend_signatures(staffs, score)
        self.assertEqual(found, [(3, MENDED)])
        self.assertEqual([signature_of(staff) for staff in mended], [FLAT2] * 4)
        # the rest of the staff is as read, and its B now sounds by the signature of the page
        self.assertEqual([s.rhythm for s in mended[2]], ["clef_G2", "keyAccidental", "note_4", "barline"])
        self.assertAlmostEqual(mended[2][1].confidence, math.exp(-1.1))
        self.assertEqual(resolve_sounding(mended[2])[2].sounding, "flat2")
        self.assertEqual(resolve_sounding(staffs[2])[3].sounding, "flat5")

    def test_a_staff_sure_of_its_reading_keeps_it(self) -> None:
        sure = {FLAT2: -0.3, HICAZ: -12.0}
        staffs = [_staff(FLAT2), _staff(HICAZ), _staff(FLAT2)]
        score, _ = _scorer([sure, {FLAT2: -11.0, HICAZ: -0.2}, sure])
        mended, found = mend_signatures(staffs, score)
        self.assertEqual([signature_of(staff) for staff in mended], [FLAT2, HICAZ, FLAT2])
        self.assertEqual(found, [(2, DIFFERS), (3, DIFFERS)])

    def test_the_few_sure_staffs_win_over_the_many_in_doubt(self) -> None:
        # three staffs read a plain flat but nearly read the flat2; the two that read the flat2 were sure
        doubt = {FLAT5: -0.7, FLAT2: -1.0}
        sure = {FLAT2: -0.4, FLAT5: -6.0}
        staffs = [_staff(FLAT5), _staff(FLAT2), _staff(FLAT5), _staff(FLAT5), _staff(FLAT2)]
        score, _ = _scorer([doubt, sure, doubt, doubt, sure])
        mended, found = mend_signatures(staffs, score)
        self.assertEqual([signature_of(staff) for staff in mended], [FLAT2] * 5)
        self.assertEqual(found, [(1, MENDED), (3, MENDED), (4, MENDED)])

    def test_one_sure_staff_does_not_outvote_the_rest(self) -> None:
        mild = {FLAT2: -0.5, FLAT5: -1.5}
        staffs = [_staff(FLAT2)] * 3 + [_staff(FLAT5)] + [_staff(FLAT2)] * 3
        score, _ = _scorer([mild] * 3 + [{FLAT5: -0.1, FLAT2: -13.0}] + [mild] * 3)
        mended, found = mend_signatures(staffs, score)
        self.assertEqual([signature_of(staff) for staff in mended], [FLAT2] * 3 + [FLAT5] + [FLAT2] * 3)
        self.assertEqual(found, [(4, DIFFERS), (5, DIFFERS)])

    def test_a_section_in_another_signature_stays(self) -> None:
        # three staffs in a row with another signature, none of them sure of it: a section, not three misreadings
        first = {FLAT2: -0.5, HICAZ: -3.3}
        other = {HICAZ: -0.6, FLAT2: -3.4}
        staffs = [_staff(FLAT2)] * 3 + [_staff(HICAZ)] * 3 + [_staff(FLAT2)] * 3
        score, _ = _scorer([first] * 3 + [other] * 3 + [first] * 3)
        mended, found = mend_signatures(staffs, score)
        self.assertEqual([signature_of(staff) for staff in mended], [FLAT2] * 3 + [HICAZ] * 3 + [FLAT2] * 3)
        self.assertEqual(found, [(4, DIFFERS), (7, DIFFERS)])

    def test_a_change_announced_inside_a_staff_is_free(self) -> None:
        first = {FLAT2: -0.5, HICAZ: -2.5}
        other = {HICAZ: -0.6, FLAT2: -2.6}
        announcing = _staff(FLAT2, "note_4 B4 _ _ upper\ndoublebarline . . . .\nkeyAccidental B4 flat4 _ upper\n"
                                   "keyAccidental C5 sharp4 _ upper\nnote_4 B4 _ _ upper\nbarline . . . .")
        staffs = [_staff(FLAT2), announcing, _staff(HICAZ)]
        score, _ = _scorer([first, first, other])
        mended, found = mend_signatures(staffs, score)
        self.assertEqual([signature_of(staff) for staff in mended], [FLAT2, FLAT2, HICAZ])
        self.assertEqual(found, [])

    def test_a_staff_without_a_signature_stays_without(self) -> None:
        sure = {FLAT2: -0.5, TWO_FLATS: -9.0}
        staffs = [_staff(FLAT2), _staff(()), _staff(TWO_FLATS), _staff(FLAT2)]
        score, asked = _scorer([sure, {}, {FLAT2: -1.1, TWO_FLATS: -0.8}, sure])
        mended, found = mend_signatures(staffs, score)
        self.assertEqual([signature_of(staff) for staff in mended], [FLAT2, (), FLAT2, FLAT2])
        self.assertEqual(found, [(3, MENDED)])
        self.assertEqual(asked, [0, 2, 3])

    def test_a_staff_that_cannot_be_scored_keeps_its_reading(self) -> None:
        sure = {FLAT2: -0.5, TWO_FLATS: -9.0}
        staffs = [_staff(FLAT2), _staff(TWO_FLATS), _staff(FLAT2)]

        def score(staff, before, candidates):
            return None if staff == 1 else [sure[candidate] for candidate in candidates]

        mended, found = mend_signatures(staffs, score)
        self.assertEqual([signature_of(staff) for staff in mended], [FLAT2, TWO_FLATS, FLAT2])
        self.assertEqual(found, [(2, DIFFERS), (3, DIFFERS)])

    def test_a_dropped_digit_is_told_from_other_misreadings(self) -> None:
        self.assertTrue(digits_dropped(FLAT5, FLAT2))
        self.assertTrue(digits_dropped(TWO_FLATS, (("B4", "flat2"), ("E5", "flat5"))))
        self.assertFalse(digits_dropped(FLAT2, FLAT5))  # the other way round: a digit made up
        self.assertFalse(digits_dropped(TWO_FLATS, FLAT2))  # the 2 taken for a flat on E: one sign more
        self.assertFalse(digits_dropped((("C5", "sharp4"),), HICAZ))  # a sign lost
        self.assertFalse(digits_dropped((("B4", "sharp4"),), FLAT2))  # a flat does not become a sharp
        self.assertFalse(digits_dropped(FLAT2, (("B4", "flat3"),)))  # another digit
        self.assertFalse(digits_dropped(FLAT2, FLAT2))

    def test_the_reading_without_the_digit_does_not_win_by_numbers(self) -> None:
        # three staffs lost the 2 of the flat and two kept it, none of them sure. The reader drops the digit and
        # does not make one up: the flat2 is the signature of the page
        lost = {FLAT5: -0.5, FLAT2: -2.0}
        kept = {FLAT2: -0.6, FLAT5: -1.8}
        staffs = [_staff(FLAT5), _staff(FLAT2), _staff(FLAT5), _staff(FLAT5), _staff(FLAT2)]
        score, _ = _scorer([lost, kept, lost, lost, kept])
        mended, found = mend_signatures(staffs, score)
        self.assertEqual([signature_of(staff) for staff in mended], [FLAT2] * 5)
        self.assertEqual(found, [(1, MENDED), (3, MENDED), (4, MENDED)])
        # counted like any other signature, the three outvote the two
        mended, found = mend_signatures(staffs, score, digit_dropped_cost=0.0)
        self.assertEqual([signature_of(staff) for staff in mended], [FLAT5] * 5)
        self.assertEqual(found, [(2, MENDED), (5, MENDED)])

    def test_staffs_sure_of_the_plain_flat_keep_it(self) -> None:
        # the page prints a plain flat and every staff but one read it so, sure of it: the one that read a 2
        # beside it, a near thing, takes the plain flat
        sure = {FLAT5: -0.1, FLAT2: -9.0}
        staffs = [_staff(FLAT5), _staff(FLAT5), _staff(FLAT2), _staff(FLAT5), _staff(FLAT5)]
        score, _ = _scorer([sure, sure, {FLAT2: -0.9, FLAT5: -1.0}, sure, sure])
        mended, found = mend_signatures(staffs, score)
        self.assertEqual([signature_of(staff) for staff in mended], [FLAT5] * 5)
        self.assertEqual(found, [(3, MENDED)])


if __name__ == "__main__":
    unittest.main()
