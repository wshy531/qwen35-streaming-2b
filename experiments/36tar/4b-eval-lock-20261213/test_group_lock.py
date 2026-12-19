import unittest
from eval_lock import digest
from group_lock import audit, SIZE, QUOTA


def dataset():
    inputs, tags = [], []
    for split in ('validation', 'test'):
        for kind, n in QUOTA.items():
            for j in range(n // SIZE[kind]):
                unit = digest([split, kind, j])
                for turn in range(1, SIZE[kind] + 1):
                    i = str(len(inputs))
                    inputs.append(dict(id=i, split=split, family=digest([unit, 'family']),
                        media_sha=digest([unit, 'video']), cutoff_ms=turn*100000,
                        pts_ms=[200, turn*100000-1], frame_sha=[digest([i, 0]), digest([i, 1])],
                        question='Same question?' if kind == 'pair' else 'What happened?',
                        prompt_sha=digest(['p', i]), protocol_sha=digest('protocol')))
                    tags.append(dict(id=i, kind=kind, turn=turn, unit=unit,
                        evidence_end_ms=70000 if kind=='history' else None))
    return inputs, tags


class TestGroups(unittest.TestCase):
    def setUp(self):
        self.inputs, self.tags = dataset()

    def check(self):
        return audit(self.inputs, self.tags, [])

    def test_complete(self):
        r = self.check()
        self.assertEqual(r['units'], 700)
        self.assertEqual(r['history_delay_seconds']['test']['30_to_lt120'], 150)
        self.assertEqual(r, audit(reversed(self.inputs), reversed(self.tags), []))
        self.assertFalse(any(r['review'].values()))

    def test_exact_images_flagged_for_review(self):
        self.inputs[500]['frame_sha'] = self.inputs[0]['frame_sha'][:]
        r = audit(self.inputs, self.tags, [], [self.inputs[0]['frame_sha'][0]])
        self.assertEqual(r['review'], dict(prior_frame_hits=1, cross_split_frames=2, cross_split_sequences=1))

    def test_mixed_group(self):
        self.tags[750]['unit'], self.tags[250]['unit'] = self.tags[250]['unit'], self.tags[750]['unit']
        with self.assertRaises(ValueError): self.check()

    def test_missing_sidecar(self):
        self.tags.pop()
        with self.assertRaises(ValueError): self.check()

    def test_duplicate_turn(self):
        self.tags[351]['turn'] = 1
        with self.assertRaises(ValueError): self.check()

    def test_pair_needs_new_pictures(self):
        self.inputs[251]['frame_sha'] = self.inputs[250]['frame_sha']
        with self.assertRaises(ValueError): self.check()

    def test_pair_cannot_just_reorder_or_repeat_frames(self):
        left, right = self.inputs[250:252]
        a, b = left['frame_sha']
        for frames in ([b, a], [a, a, b], [b, a, b], [b, b, a, a]):
            with self.subTest(frames=frames):
                right['frame_sha'] = frames
                right['pts_ms'] = list(range(100, 100 + len(frames)))
                with self.assertRaisesRegex(ValueError, 'same distinct frames'):
                    self.check()

    def test_pair_can_share_context_but_lock_still_binds_frame_order(self):
        left, right = self.inputs[750:752]
        right['frame_sha'][0] = left['frame_sha'][0]
        before = self.check()
        right['frame_sha'].reverse()
        after = self.check()
        self.assertNotEqual(before['lock']['inputs'], after['lock']['inputs'])
        self.assertEqual(before['lock']['sidecar_sha'], after['lock']['sidecar_sha'])

    def test_pair_must_be_same_question(self):
        self.inputs[251]['question'] += ' changed'
        with self.assertRaises(ValueError): self.check()

    def test_bad_chain(self):
        self.inputs[351]['media_sha'] = digest('foreign')
        with self.assertRaises(ValueError): self.check()

    def test_chain_time(self):
        self.inputs[350]['cutoff_ms'] = self.inputs[351]['cutoff_ms']
        with self.assertRaises(ValueError): self.check()

    def test_evidence(self):
        self.tags[100]['evidence_end_ms'] = 100001
        with self.assertRaises(ValueError): self.check()

    def test_quota(self):
        self.tags[100].update(kind='current', evidence_end_ms=None)
        with self.assertRaises(ValueError): self.check()

    def test_time_is_bound(self):
        a = self.check()
        self.tags[100]['evidence_end_ms'] += 1
        b = self.check()
        self.assertNotEqual(a['lock']['sidecar_sha'], b['lock']['sidecar_sha'])
        self.assertEqual(b['history_delay_seconds']['validation']['under_30'], 1)


if __name__ == '__main__':
    unittest.main()
