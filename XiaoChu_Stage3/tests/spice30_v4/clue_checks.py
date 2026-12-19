"""Known OCR excerpts, assumed confidence 0.90. These aren't independent accuracy tests."""
import unittest
from types import SimpleNamespace
import xc_spice as x

def read(*words,p=.9,german=False):
    items=[dict(text=s,confidence=p) for s in words]
    return x.decide([],items,german).get("condiment")

def votes():
    return x.LabelWindow(SimpleNamespace(window_size=5,min_votes=3,clear_after_s=2))

class Clues(unittest.TestCase):
    def test_oil_replay(self):
        w=votes()
        for t,words in [(56.69,"S sne Od|山|表|URESESAMEOIL"),
                        (57.98,"SSMEOU|油|URE SESAMEOIL"),
                        (59.07,"Wra n e o4|山|URESESAMEOIL|S"),
                        (60.12,"M|油|URESESAMEOL|-S")]:
            result=w.observe(read(*words.split("|")),t)
        self.assertEqual(result.confirmed,"sesame_oil")
        self.assertEqual(result.votes,4)
        for word in ("ESESAMEOIL","RESESAMEOIL","PURESESAMEOL","SESAMÖL","Toasted Sesame Oil","纯芝麻油","芝麻籽油"):
            self.assertEqual(read(word),"sesame_oil",word)

    def test_wine_replay(self):
        de=x.GermanClues()
        w=votes()
        for t,words in [(145.45,"数者|Akoholhariges|Reisgetrimk|ze-Kochen"),
                        (146.66,"三x智|Anohalhatiges|Reisgetraak|zoe Kochem"),
                        (148.37,"数者|tgs|ko|Arkohcthafiges"),
                        (149.74,"数|A|Arkohaihatiges|Reisgebamk")]:
            items=words.split("|")
            flag=de.vote(1,items,t)
            label=read(*items,german=flag)
            result=w.observe(label,t)
            if t<149:self.assertIsNone(result.confirmed)
        self.assertEqual(result.confirmed,"cooking_wine")
        self.assertEqual(result.votes,3)
        for word in ("Reiskochwein","Reiswein zum Kochen","Chinese cooking wine","调味料酒"):
            self.assertEqual(read(word),"cooking_wine")

    def test_reject(self):
        for word in ("SAMEO","SESAME","Sesame seeds","sesame paste","PURESESAME","SESAMEON","Sesame Oil Soap","NONSESAMEOIL","NO SESAME OIL","芝麻粒","芝麻酱","Lee Kum Kee"):
            self.assertNotEqual(read(word),"sesame_oil",word)
        self.assertIsNone(read("URESESAMEOIL",p=.4))
        self.assertIsNone(read("芝麻酱","URESESAMEOIL"))
        for word in ("米酒","黄酒","Reisgetränk","Reiswein","无酒精料酒","alkoholfrei Kochwein","rice wine","rice vinegar"):
            self.assertNotEqual(read(word),"cooking_wine",word)

    def test_wine_reset(self):
        for label in [["Reisgetränk"],["Reisgetränk","zum Kochen"],["Reisgetränk","Alkoholhaltiges"],
                      ["Reisgetränk","Alkoholhaltiges","zum Kochen","alkoholfrei"]]:
            de=x.GermanClues()
            self.assertFalse(any(de.vote(1,label,i) for i in range(7)))
        de=x.GermanClues()
        for t in (0,1):
            self.assertTrue(de.vote(1,["Reisgetränk","zum Kochen","Alkoholhaltiges"],t))
        self.assertFalse(de.vote(2,["Reisgetränk","Alkoholhaltiges"],2))
        w=votes()
        for t in (0,1):w.observe("sesame_oil",t)
        self.assertTrue(w.observe("sesame_oil",5).gap_cleared)
        self.assertIsNone(w.result().confirmed)

if __name__=="__main__":
    unittest.main(verbosity=2)

