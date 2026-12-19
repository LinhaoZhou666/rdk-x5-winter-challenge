"""OCR text replay only. Fixtures from a user log and separately authored controls."""
import unittest
from types import SimpleNamespace
import xc_spice as x

def label(*words, conf=.90):
    return x.decide([], [dict(text=t,confidence=conf) for t in words]).get("condiment")

def window():
    return x.LabelWindow(SimpleNamespace(window_size=5,min_votes=3,clear_after_s=2))

class Regression(unittest.TestCase):
    def test_log_light(self):
        for text in ["Premium Light Soy", "lght Soy Sauce", "nLight Soy Sauce", "mlight Soy Sauce"]:
            self.assertEqual(label(text),"soy_light",text)
        self.assertEqual(label("Lont Soy Sauce"),"soy_sauce")

    def test_log_dark(self):
        for t in ["DUNCLE","DUMCLE"]:
            self.assertEqual(label(t,"SDJASRUCE"),"soy_dark",t)
            self.assertEqual(label("SDJASRUCE",t),"soy_dark")
        self.assertIsNone(label("DUNLE","COAOAUCE"))

    def test_other_categories(self):
        for s,k in [("Sesme Oil","sesame_oil"),("Peant Butter","peanut_butter"),
                    ("Cooking Wine","cooking_wine"),("Panut Oil","peanut_oil"),
                    ("Chili Sau ce","chili_sauce"),("White Vinegr","white_vinegar")]:
            self.assertEqual(label(s),k,s)

    def test_no_guessing(self):
        for t in ("Night Soy Sauce","Right Soy Sauce","Light Soy Milk","Light soy protein",
                  "Black Soy Sauce","Soy Sauce","Dunkle Schokolade","SESAME SEEDS","DARK CHOCOLATE"):
            self.assertNotIn(label(t),("soy_light","soy_dark"),t)
        self.assertIsNone(label("lght soy sauce","老抽"))
        self.assertIsNone(label("Dunkle","SOJASAUCE","helle"))
        self.assertIsNone(label("nLight Soy Sauce",conf=.4))

    def test_entire_vocabulary_conflicts(self):
        for i,k in enumerate(x.DATA):
            for other in list(x.DATA)[i+1:]:
                if x.PARENTS.get(k)==other or x.PARENTS.get(other)==k:
                    continue
                self.assertIsNone(label(x.DATA[k]["en"],x.DATA[other]["en"]),(k,other))

    def test_window(self):
        w=window()
        for i,t in enumerate(["soy sauce"]*3+["mlight Soy Sauce","lght Soy Sauce","Light Soy Sauce"]):
            vote=w.observe(label(t),i*.5)
            if i<5:
                self.assertIsNone(vote.confirmed)
        self.assertEqual(vote.confirmed,"soy_light")
        w.reset()
        for i in range(5):
            self.assertIsNone(w.observe("soy_sauce",i).confirmed)
        self.assertEqual(w.result(final=True).confirmed,"soy_sauce")
        self.assertTrue(w.observe("soy_dark",8).gap_cleared)
        self.assertIsNone(w.result(final=True).confirmed)

    def test_no_leakage(self):
        w=window()
        for i,k in enumerate(["soy_dark","soy_dark","soy_light","soy_dark","soy_light"]):
            self.assertIsNone(w.observe(k,i).confirmed)
        self.assertIsNone(w.result(final=True).confirmed)
        w.reset()
        self.assertIsNone(w.observe("soy_light",6).confirmed)
        self.assertIsNone(w.observe("soy_light",7).confirmed)

if __name__=="__main__":
    unittest.main(verbosity=2)

