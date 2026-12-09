import json
import unittest

from ml.instruction_tuning.provenance import require_reviewed_provenance


class ProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.digest = "a" * 64
        self.record = {"input_sha256": self.digest, "sources": [json.dumps({"source_url": "https://data.publisher.org/data"})]}

    def check(self, train=None, val=None, digest=None, **kwargs):
        require_reviewed_provenance(train if train is not None else self.record,
                                   val if val is not None else self.record,
                                   self.digest if digest is None else digest, **kwargs)

    def test_matching_review_and_https_metadata(self):
        self.check()

    def test_missing_or_mismatched_hash_never_approves(self):
        for value in (None, "", "abc", "A" * 64):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.check(train={**self.record, "input_sha256": value})
        with self.assertRaises(ValueError):
            self.check(val={**self.record, "input_sha256": "b" * 64})
        with self.assertRaises(ValueError):
            self.check(digest="b" * 64)

    def test_missing_or_reserved_sources_are_not_approved(self):
        for sources in ([], None, ["invalid"], ['{}'],
                        [json.dumps({"source_url": "https://EXAMPLE.ORG"})],
                        [json.dumps({"source_url": "https://x.example.com/data"})],
                        [json.dumps({"source_url": "https://localhost/file"})],
                        [json.dumps({"source_url": "http://publisher.org/data"})],
                        [json.dumps({"source_url": "https://user@publisher.org/"})]):
            with self.subTest(sources=sources), self.assertRaises(ValueError):
                self.check(train={**self.record, "sources": sources})

    def test_smoke_mode_is_explicit_and_still_requires_matching_digests(self):
        self.check(train={**self.record, "sources": []}, allow_unverified_smoke=True)
        with self.assertRaises(ValueError):
            self.check(val={**self.record, "input_sha256": None}, allow_unverified_smoke=True)


if __name__ == "__main__":
    unittest.main()
