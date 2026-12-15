import unittest

from video_to_tab.engine import arrange, group_attacks
from video_to_tab.engine.arrange import hand_positions, stretch_cost
from video_to_tab.engine.fingerings import grip_is_playable

STANDARD = (64, 59, 55, 50, 45, 40)


def note(pitch, start, end):
    return {"pitch": pitch, "start": start, "end": end, "strength": 1}


def play(notes, **kwargs):
    events, dropped, choices = group_attacks(notes, STANDARD, 22)
    if dropped:
        raise AssertionError(dropped)
    arranged, _ = arrange(events, choices, **kwargs)
    return [n for event in arranged for n in event["notes"]]


class ArrangementTests(unittest.TestCase):
    def test_opening_arpeggio_prepares_the_next_position(self):
        # A bass note and the high G keep ringing under middle C. Playing C
        # on G5 avoids jumping from B1 straight to the next bass on A6.
        notes = [
            note(48, 0, 1.49),
            note(67, 0.5, 1.49),
            note(60, 1, 1.49),
            note(51, 1.5, 2.56),
            note(70, 2, 2.49),
            note(72, 2.5, 2.99),
        ]
        result = play(notes)
        self.assertEqual([n["fret"] for n in result], [3, 3, 5, 6, 6, 8])
        for original, placed in zip(notes, result, strict=True):
            self.assertEqual(placed["start"], original["start"])
            self.assertEqual(placed["end"], original["end"])
            self.assertEqual(
                STANDARD[placed["string"] - 1] + placed["fret"], original["pitch"]
            )

    def test_open_strings_allow_a_shift_only_if_the_hand_is_free(self):
        def last_string(end, arrival):
            placed = play(
                [
                    note(72, 0, end),
                    note(40, 0.1, arrival + 0.2),
                    note(67, arrival, arrival + 0.5),
                ]
            )
            self.assertEqual(placed[0]["end"], end)
            return placed[-1]["string"]

        self.assertEqual(last_string(0.09, 0.2), 2)
        self.assertEqual(last_string(0.09, 1.6), 1)
        self.assertEqual(last_string(1.9, 1.6), 2)

    def test_barre_blocked_by_a_lower_note_needs_an_extra_finger(self):
        adjacent = ((1, 8), (2, 8), (3, 5))
        split = ((1, 8), (2, 5), (3, 8))
        self.assertLess(stretch_cost(adjacent), stretch_cost(split))
        self.assertTrue(grip_is_playable(((1, 2), (2, 2), (3, 3), (4, 4), (5, 5))))
        self.assertFalse(
            grip_is_playable(((1, 2), (2, 0), (3, 2), (4, 3), (5, 4), (6, 5)))
        )

    def test_hand_range_ignores_opens_and_supports_extensions(self):
        self.assertEqual(list(hand_positions(((1, 6), (4, 5), (6, 0)))), [3, 4, 5])
        self.assertEqual(list(hand_positions(((1, 0),))), [])
        self.assertEqual(list(hand_positions(((1, 12), (4, 7)))), [7])

    def test_roll_releases_at_the_first_conflicting_pluck(self):
        # The treble note must lift for the low F, before its own string
        # is picked again. The open A can ring across both plucks.
        events = [
            {"time": 0, "notes": [note(72, 0, 1.2), note(45, 0, 1.4)]},
            {"time": 1, "notes": [note(41, 1, 2), note(65, 1.02, 2)]},
        ]
        choices = [[((1, 8), (5, 0))], [((6, 1), (1, 1))]]
        placed, _ = arrange(events, choices)
        self.assertEqual([n["end"] for n in placed[0]["notes"]], [1, 1.4])
        self.assertEqual(events[0]["notes"][0]["end"], 1.2)

    def test_calibrated_contact_can_override_the_lower_position(self):
        observation = {
            "attack": 0,
            "source": "fretboard",
            "contacts": [{"pitch": 60, "string": 4, "fret": 10}],
        }
        placed = play([note(60, 0, 1)], observations=[observation])
        self.assertEqual((placed[0]["string"], placed[0]["fret"]), (4, 10))
