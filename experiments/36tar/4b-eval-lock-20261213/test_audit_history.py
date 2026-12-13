import unittest

from audit_history import check_images, dialogue, history_digest, interventions


class HistoryTests(unittest.TestCase):
    def test_interleaved_delay_probe_excluded(self):
        rows = [dict(prompt=str(i), text="reply " + str(i), cut=i) for i in range(6)]
        turns = dialogue(rows, [1, 2, 4], 4)
        self.assertEqual([m["content"] for m in turns], ["1", "reply 1", "2", "reply 2"])
        rows[3]["text"] = "not from this chain"
        self.assertEqual(history_digest(turns), history_digest(dialogue(rows, [1, 2, 4], 4)))
        rows[2]["cut"] = 5
        with self.assertRaises(ValueError):
            dialogue(rows, [1, 2, 4], 4)

    def test_future_and_pending_rejected(self):
        idx = [[i, float(i), str(i)] for i in range(11)]
        self.assertEqual(check_images(idx, 10, 10, [0, 3, 9]), ["0", "3", "9"])
        for count, cut, sel in [(11, 11, [10]), (10, 8, [9]), (10, 10, [10]),
                                (10, 10, [4, 4]), (10, 10, [-1]), (10, 10, [5, 2])]:
            with self.assertRaises(ValueError):
                check_images(idx, count, cut, sel)

    def test_match_only_one_slot(self):
        ids = [0, 2, 4, 6, 7, 8, 9]
        arms = interventions(ids, 10, [3], 3)
        self.assertEqual(arms["restored"], [0, 3, 4, 6, 7, 8, 9])
        self.assertEqual(arms["recent"], [6, 7, 8, 9])
        self.assertNotIn("restored", interventions(ids, 10, [2, 3], 3))
        for args in [(ids, 10, [10], 10), (ids, 12, [1], 1), (ids, 10, [2], 3),
                     ([0, 6, 7, 8, 9], 10, [2], 2)]:
            with self.assertRaises(ValueError):
                interventions(*args)


if __name__ == "__main__":
    unittest.main()
