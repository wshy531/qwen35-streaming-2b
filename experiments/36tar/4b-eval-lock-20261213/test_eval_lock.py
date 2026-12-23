import unittest
from eval_lock import compare, digest, freeze


def sample():
    return [dict(id=str(i), split=s, family=digest(["family", i]), media_sha=digest(["media", i]),
                 cutoff_ms=4000, pts_ms=[1000, 3000], frame_sha=[digest([i, 1]), digest([i, 3])],
                 question="What changed?", prompt_sha=digest("prompt"), protocol_sha=digest("protocol"))
            for i, s in enumerate(["validation"]*500 + ["test"]*500)]


class LockTests(unittest.TestCase):
    def test_no_order_dependency(self):
        a = sample()
        self.assertEqual(freeze(a, []), freeze(reversed(a), []))

    def test_frame_order_changes_digest(self):
        a = sample()
        before = freeze(a, [])
        a[0]["frame_sha"].reverse()
        self.assertNotEqual(before, freeze(a, []))

    def test_leaks(self):
        for field in ("family", "media_sha"):
            a = sample()
            with self.assertRaises(ValueError):
                freeze(a, [a[-1][field]])
            a[0][field] = a[-1][field]
            with self.assertRaises(ValueError):
                freeze(a, [])

    def test_invalid(self):
        for key, val in (("cutoff_ms", 2000), ("pts_ms", [3000, 1000]), ("answer", "leak"),
                         ("id", "1"), ("protocol_sha", digest("other")), ("frame_sha", [])):
            a = sample()
            a[0][key] = val
            with self.assertRaises(ValueError):
                freeze(a, [])
        with self.assertRaises(ValueError):
            freeze(sample()[:-1], [])

    def test_scoring(self):
        g = [dict(id=i, base=a, candidate=b) for i, (a, b) in enumerate(
            [(True, True), (False, True), (False, False), (True, False), (None, True)])]
        self.assertEqual(compare(g, range(5))["net_bounds"], [-1, 1])
        with self.assertRaises(ValueError):
            compare(g, range(6))
        with self.assertRaises(ValueError):
            compare(g + g[:1], range(5))


if __name__ == "__main__":
    unittest.main()
