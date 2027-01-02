"""End-to-end regression: joint QA updates the modern ranking objective."""
import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from aria3 import fresh, train, readonly, integrity


class RankingPipeline(unittest.TestCase):
    def test_training_checkpoint_and_integrity(self):
        with tempfile.TemporaryDirectory(prefix="aria3_rank_test_") as tmp:
            folder=Path(tmp)
            rows=[
                {"type":"qa","question":"Where is alice located?","answer":"rome","subject":"alice","relation":"located"},
                {"type":"qa","question":"Where is bob located?","answer":"paris","subject":"bob","relation":"located"},
            ]
            (folder/"train.jsonl").write_text(
                "".join(json.dumps(x)+"\n" for x in rows),encoding="utf-8")
            (folder/"manifest.json").write_text(json.dumps([{
                "path":"train.jsonl","name":"ranking-regression",
                "kind":"mixed","language_mode":"joint"}]),encoding="utf-8")
            db=folder/"test.db"
            fresh(db,blocks=2,width=32)
            outcome=train(db,folder/"manifest.json",devices="cpu",
                          batch_rows=2,replay_rate=0,engine="window")
            self.assertEqual(outcome["ranking_updates"],1)
            self.assertGreaterEqual(outcome["decoder_updates"],3)
            with closing(readonly(db)) as connection:
                integrity(connection)
            resumed=train(db,folder/"manifest.json",devices="cpu",
                          batch_rows=2,replay_rate=0,engine="window")
            self.assertEqual(resumed["rows"],0)
            self.assertEqual(resumed["ranking_updates"],0)


if __name__=="__main__":
    unittest.main()
