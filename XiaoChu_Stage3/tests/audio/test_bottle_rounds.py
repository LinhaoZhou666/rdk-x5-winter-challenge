import tempfile
import unittest
from pathlib import Path
from tests.audio.test_seasoning_mode import FakeStream, Clock, make_assistant, ROOT
from src.voice.seasoning_mode import BottleMode


class Rounds(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.s = FakeStream()
        self.s.set_attempt = lambda token: setattr(self.s, "gate", token)
        self.c = Clock()
        self.m = BottleMode(ROOT, clock=self.c, stream_factory=lambda *_: self.s)
        self.m.log_dir = tmp.name
        self.addCleanup(self.m.close)
        self.a = make_assistant(self.m, "en")
        self.say("Can you help me identify these seasonings?")
        self.assertTrue(self.m.active)
        self.assertIsNone(self.m.tick())
        self.c.advance(2.1)
        self.m.tick()
        self.assertEqual(self.s.gate, 1)

    def say(self, text):
        self.a.asr.text = text
        rec = self.a._respond([0.0]*1600, 1.0)
        self.assertFalse(rec.llm_called)
        return rec.reply

    def send(self, key, token=None, n=3):
        for i in range(n):
            self.s.inference(key, attempt_id=self.m.token if token is None else token,
                             ts_mono=self.c(), seq=self.m.seq+i+1)
        self.m.tick()

    def win(self):
        self.send("soy_light")
        self.assertEqual(self.s.gate, 0)
        ann = self.m.take_announcement()
        self.assertEqual(ann["condiment"], "soy_light")
        self.assertIsNone(self.m.take_announcement())
        self.a._speak_seasoning_announcement(ann)
        self.assertEqual(self.m.state, "WAITING")

    def miss(self):
        self.send(None)
        self.c.advance(3.1)
        msg = self.m.tick()
        self.assertTrue(msg)
        self.c.advance(12)
        self.m.notice_done()
        self.m.tick()
        self.assertEqual(self.s.gate, 0)
        self.c.advance(2.1)
        self.m.tick()
        return msg

    def test_wait_and_repeat(self):
        self.win()
        self.c.advance(40)
        self.send("soy_dark")
        self.assertTrue(self.m.active)
        self.assertIsNone(self.m.take_announcement())
        self.say("What about this?")
        self.m.tick()
        self.send("soy_dark", 1)
        self.assertEqual(self.m.frames, 0)
        self.win()
        self.say("那这个呢？")
        self.m.tick()
        self.win()

    def test_three_misses(self):
        self.assertIn("closer", self.miss())
        self.assertIn("turn", self.miss())
        self.assertIn("Sorry", self.miss())
        self.assertEqual(self.m.state, "WAITING")
        self.assertEqual(self.m.outcome, "failed")
        self.assertEqual(self.m.token, 3)

    def test_second(self):
        self.miss()
        self.win()

    def test_third(self):
        self.miss()
        self.miss()
        self.win()

    def test_skip(self):
        self.miss()
        self.assertTrue(self.say("Skip this one"))
        self.assertEqual(self.s.gate, 0)
        self.assertEqual(self.m.state, "WAITING")
        self.say("下一瓶")
        self.m.tick()
        self.assertEqual(self.m.attempt, 1)
        self.win()

    def test_replace_during_adjustment(self):
        self.send(None)
        self.c.advance(3.1)
        self.assertTrue(self.m.tick())
        self.m.notice_done()
        self.say("What about this one?")
        self.m.tick()
        self.assertEqual((self.m.bottle,self.m.attempt), (2,1))
        self.win()

    def test_language_and_exit(self):
        self.say("Switch to Chinese.")
        self.assertEqual(self.m.lang, "zh")
        self.m.tick()
        self.c.advance(2.1)
        self.m.tick()
        self.assertIn("标签", self.miss())
        self.say("识别结束")
        self.assertFalse(self.m.active)
        self.assertTrue(self.s.closed)

    def test_no_frames(self):
        self.c.advance(4.)
        self.assertTrue(self.m.tick())
        self.assertFalse(self.m.active)

    def test_no_old_votes(self):
        self.send("soy_dark", n=2)
        self.say("下一瓶")
        self.m.tick()
        self.send("soy_dark", n=1)
        self.assertIsNone(self.m.take_announcement())
        self.say("That's all, thank you.")
        self.assertFalse(self.m.active)
