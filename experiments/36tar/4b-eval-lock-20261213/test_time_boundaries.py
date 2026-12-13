"""Synthetic checks. Neither split contains actual evaluation material."""
import unittest

from group_lock import audit
from test_group_lock import dataset


class TestHistoryBoundaries(unittest.TestCase):
    def test_last_evidence_boundaries(self):
        items, tags = dataset()
        for i, delay in enumerate((29999, 30000, 119999, 120000, 299999, 300000), 100):
            self.assertEqual(tags[i]['kind'], 'history')
            items[i]['cutoff_ms'] = 400000
            tags[i]['evidence_end_ms'] = 400000 - delay
        out = audit(items, tags, [])
        self.assertEqual(out['history_delay_seconds']['validation'], {
            'under_30': 1, '30_to_lt120': 146, '120_to_lt300': 2, '300_plus': 1})
        self.assertEqual(out['history_delay_seconds']['test'], {'30_to_lt120': 150})

    def test_later_evidence_moves_only_the_reviewed_window(self):
        items, tags = dataset()
        items[100]['cutoff_ms'] = 201000
        tags[100]['evidence_end_ms'] = 35000
        before = audit(items, tags, [])
        tags[100]['evidence_end_ms'] = 82000
        after = audit(items, tags, [])
        self.assertEqual(before['history_delay_seconds']['validation']['120_to_lt300'], 1)
        self.assertEqual(after['history_delay_seconds']['validation'], {'30_to_lt120': 150})
        self.assertNotEqual(before['lock']['sidecar_sha'], after['lock']['sidecar_sha'])

    def test_frame_hits_count_distinct_images(self):
        items, tags = dataset()
        a, b = (items[i]['frame_sha'][0] for i in (0, 1))
        items[500]['frame_sha'][0] = a
        before = audit(items, tags, [], [a])
        after = audit(items, tags, [], [a, b])
        self.assertEqual(before['review'], dict(prior_frame_hits=1,
                         cross_split_frames=1, cross_split_sequences=0))
        self.assertEqual(after['review'], dict(prior_frame_hits=2,
                         cross_split_frames=1, cross_split_sequences=0))
        self.assertEqual(before['lock'], after['lock'])


if __name__ == '__main__':
    unittest.main()
