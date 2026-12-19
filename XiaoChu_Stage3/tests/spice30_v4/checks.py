"""Offline contract checks. No camera, microphone, credentials or network."""
import unittest
from types import SimpleNamespace as NS
import xc_spice as x

def predict(*words,p=.94):
    return x.decide([], [dict(text=t,confidence=p) for t in words]).get("condiment")

class Checks(unittest.TestCase):
    def test_dictionary(self):
        self.assertGreaterEqual(len(x.DATA),30)
        for k,r in x.DATA.items():
            for a in r["aliases"]:
                with self.subTest(alias=a):
                    self.assertEqual(predict(a),k)
            for lang in ("zh","en"):
                self.assertIn(r[lang],x.announce(lang,k))
            self.assertEqual(predict("陌生品牌"+r["zh"]),k)

    def test_unknown(self):
        for s in ("SESAME","SESAME SEEDS","soy milk","Light soy milk","配料表：香醋","大米","海天","豆奶","芝麻粒","醋味饮料","苹果醋饮料","低脂酱油味","零添加酷","酱油味","450mL","", "LEE KUM KEE","Reisgetränk","sauce","unknown product","water","sesame oil flavoured chips","salted peanuts","ingredients: sesame oil"):
            with self.subTest(label=s):
                self.assertIsNone(predict(s))
        self.assertIsNone(predict("生抽",p=.38))
        self.assertIsNone(predict("LIGHT","SOY MILK"))

    def test_label(self):
        for words,k in [(("薄盐生抽",),"soy_light"),(("金标生抽",),"soy_light"),(("0金标香醋",),"aromatic_vinegar"),
                        (("芝麻酱",),"sesame_paste"),(("SESAME PASTE",),"sesame_paste"),(("DUNKLE","SOJASAUCE"),"soy_dark"),
                        (("Dunkle Sojasoße",),"soy_dark"),(("HELLE","SOJASOSSE"),"soy_light"),(("老抽","SOY SAUCE"),"soy_dark"),
                        (("PREMIUM LIGHT SOY SAUCE",),"soy_light"),(("RICE","VINEGAR"),"rice_vinegar"),
                        (("SOY SAUCE",),"soy_sauce"),(("rice vinegar","醋"),"rice_vinegar"),(("生抽酱油 500ml",),"soy_light")]:
            with self.subTest(words=words):
                self.assertEqual(predict(*words),k)
                self.assertEqual(predict(*words[::-1]),k)

    def test_conflict(self):
        for words in [("生抽","老抽"),("老抽","LIGHT SOY SAUCE"),("米醋","香醋"),("LIGHT SOY SAUCE","DARK SOY SAUCE"),("生抽老抽",),("SESAME OIL","SESAME PASTE"),("LIGHT","DARK","SOY")]:
            self.assertIsNone(predict(*words))
            self.assertIsNone(predict(*words[::-1]))

    def test_voice(self):
        for s in ("麻烦帮我看一下这瓶是什么调料","你再帮我看看这瓶吧","这个呢","下一瓶","What about this one?","Could you tell me what this bottle is?","Try again"):
            self.assertEqual(x.intent(s),"next",s)
        for s in ("不用识别下一瓶","不要换下一瓶","这瓶不是生抽，别换下一瓶","Don't scan the next bottle","我想做饭","怎么用这个","Can I use this instead?","请再说一遍"):
            self.assertNotEqual(x.intent(s),"next",s)
        for s in ("帮我辨认一下这几瓶调料","Start seasoning recognition","Can you help me identify these sauces?"):
            self.assertTrue(x.enter(s),s)
        self.assertFalse(x.enter("不要识别这些调料"))

    def test_advice(self):
        calls=[]
        m=NS(lang="zh",state="WAITING",_spice_last="soy_light")
        fake=NS(has_key=lambda:True,chat=lambda *args,**kwargs:calls.append(args) or NS(text="可以用来调味。"))
        reply=lambda t:x.respond(m,t,lambda t:"",fake)
        self.assertIn("生抽",reply("这个怎么用"))
        self.assertIn("联网",reply("能用老抽代替吗"))
        reply("取消")
        reply("同意联网")
        self.assertFalse(calls)
        reply("能用老抽代替吗")
        self.assertEqual(reply("同意联网"),"可以用来调味。")
        reply("同意联网")
        self.assertEqual(len(calls),1)
        fake.has_key=lambda:False
        reply("能用老抽代替吗")
        self.assertIn("不可用",reply("同意联网"))
        self.assertEqual(len(calls),1)
        fake.has_key=lambda:True
        fake.chat=lambda *a,**kw:1/0
        reply("能用老抽代替吗")
        self.assertIn("不可用",reply("同意联网"))
        self.assertEqual(m.state,"WAITING")

if __name__=="__main__":
    unittest.main(verbosity=2)

