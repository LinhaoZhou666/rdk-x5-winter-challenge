"""Offline acceptance checks. Use disposable databases, no device or API access."""
import json
import shutil
import tempfile
from pathlib import Path
from kitchen import BookGuide, read_book
from cooking_session import CookingSession
from xc_semantics import Interpreter

def run():
    if not __debug__: raise RuntimeError("Tests require assertions")
    g=BookGuide(":memory:")
    s=CookingSession()
    def say(text,en=False):
        reply=g.turn(text,en,s,Interpreter(None))
        assert isinstance(reply,str) and reply.strip(),(text,g.dish,g.step,reply)
        g.last=reply
        s.note_assistant_reply(reply)
        s.end_turn()
        return reply
    def pos(): return (g.dish,g.step,g.index,g.weight)
    def stay(t,en=False):
        before=pos()
        result=say(t,en)
        assert before==pos(),(t,before,pos())
        return result
    assert len(g.book)>=30
    count=0
    for name,data in g.book.items():
        for en in (False,True):
            g.reset()
            say(data["title"] if en else name,en)
            assert g.dish==name,(name,g.dish)
            stay("ready" if en else "好了",en)
            n=int(data["recipe"].base_main_weight_g)
            say(f"{n} grams" if en else f"{n}克",en)
            assert g.weight==n
            next_word="ready" if en else "好了"
            say(next_word,en)
            for phase,k in (("prep","cut"),("cook","cook")):
                if phase=="cook":
                    assert g.step=="ready"
                    stay(next_word,en)
                    stay("Can I start cooking?" if en else "现在可以开火了吗",en)
                    say("start cooking" if en else "开始烹饪",en)
                for i,row in enumerate(data[phase]):
                    assert (g.step,g.index)==(k,i),(name,i,pos())
                    assert row["en" if en else "zh"] in g.last,(name,g.last)
                    assert s.cooking_authorized==(phase=="cook")
                    stay("not ready" if en else "我还没好",en)
                    stay("dish is done" if en else "出锅了",en)
                    stay("how much salt" if en else "生抽总共多少",en)
                    stay("repeat" if en else "重复",en)
                    say(next_word,en)
            assert g.step=="plate"
            stay(next_word,en)
            say("dish is done" if en else "出锅了",en)
            assert g.step=="feedback"
            count+=1
    print("PASS bilingual full journeys:",count)
    g.reset()
    say("你好小厨今天我想吃土豆炖牛肉")
    say("我有八百克牛腩")
    assert g.weight==800 and "胡萝卜240克" in g.last
    stay("我没有胡萝卜可以吗")
    r=stay("完整配方")
    assert "胡萝卜" not in r and "土豆480克" in r
    say("开始备菜")
    assert "土豆" in say("牛腩切好了")
    assert "斜切" in stay("滚刀块怎么切")
    stay("牛腩切好了")
    assert "胡萝卜" not in say("土豆切好了")
    assert "开始烹饪" in say("好了")
    assert "冷水" in say("现在可以开火了")
    assert "煸炒" in say("焯好了")
    say("炒好了")
    assert g.step=="cook"
    say("好了")
    assert g.row()["minutes"]==40
    stay("开始计时")
    assert g.db.execute("SELECT duration FROM timers").fetchone()[0]==2400
    assert "还剩" in stay("还剩多久")
    stay("取消计时")
    assert not g.db.execute("SELECT * FROM timers").fetchall()
    assert "carrot" not in say("ready",True)
    say("好了")
    say("好了")
    assert g.step=="plate"
    say("出锅了")
    say("下次少放盐")
    assert g.taste("土豆炖牛肉")==-1
    print("PASS: optional omission, order, questions, timer, language switch, memory")
    g.reset()
    say("I'd like to make shredded pork with green peppers",True)
    say("I have 200 grams of pork",True)
    for _ in range(3): say("Ready!",True)
    assert "14 milliliters" in stay("How much light soy sauce do I need in total?",True)
    assert "8 milliliters" in stay("How much light soy sauce for the sauce?",True)
    assert "6毫升" in stay("腌料生抽多少")
    stay("我还没有切好")
    print("PASS: shared ingredient totals and stage quantities")
    g.reset()
    say("青椒肉丝")
    stay("我有200克青椒")
    assert not g.weight
    say("200克")
    stay("我没有猪里脊")
    stay("开始备菜")
    assert g.blocked
    say("退出菜谱")
    assert not g.dish
    g.close()
    with tempfile.TemporaryDirectory() as td:
        folder=Path(td)/"recipes"
        shutil.copytree(BookGuide.folder,folder)
        extra=json.loads((folder/"broccoli.yaml").read_text(encoding="utf8"))
        extra.update(title="Garlic cauliflower",aliases=[])
        extra["formula"]["dish_name"]="蒜蓉花菜"
        extra["formula"]["main"][0]["amount"]=400
        extra["formula"]["base_main_weight_g"]=400
        extra["cook"].insert(1,dict(zh="倒入花菜翻匀。",en="Toss in the cauliflower."))
        extra["cook"][-1]=dict(zh="加水焖熟后用盐调味。",en="Cover with water and cook through. Season with salt.")
        p=folder/"new.yaml"
        p.write_text(json.dumps(extra,ensure_ascii=False).replace("西兰花","花菜").replace("broccoli","cauliflower"),encoding="utf8")
        class Trial(BookGuide):
            pass
        Trial.folder=folder
        g=Trial(":memory:")
        s=CookingSession()
        assert len(g.book)==count//2+1
        say("蒜蓉花菜")
        assert "花菜200克" in say("200克")
        for t in ("好了","好了","开始烹饪","好了","好了","好了","出锅了"): say(t)
        assert g.step=="feedback"
        g.close()
        p.write_text("{}",encoding="utf8")
        try: read_book(folder)
        except ValueError: pass
        else: raise AssertionError("Invalid card accepted")
    print("PASS: temporary extra dish with changed group and step count; bad file rejected")
    from advice_checks import check
    check()
    print("XC30 TEST PASS")

def bridge(factory):
    from language_state import current
    class Offline:
        def has_key(self): return False
        def chat(self,*args,**kwargs): raise AssertionError("Unexpected network request")
    class Speaker:
        def begin(self): self.data=""
        def feed_delta(self,t): self.data+=t
        def finish(self): return None
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        cfg=root/"config"
        cfg.mkdir()
        (cfg/"system_prompt.txt").write_text("Offline test",encoding="utf8")
        (cfg/"llm.yaml").write_text("{}",encoding="utf8")
        conv=factory(client=Offline(),config_path=str(cfg/"llm.yaml"),state_file=str(root/"state.json"))
        speaker=Speaker()
        try:
            current().set("zh")
            for text in ("土豆炖牛腩","800克","我没有胡萝卜可以吗","开始备菜","好了"):
                r=conv.reply_stream(text,speaker)
                assert r.text and r.text==speaker.data
            assert "土豆" in speaker.data
            current().set("en")
            conv.reply_stream("ready",speaker)
            assert "ginger" in speaker.data
            from advice_checks import Double
            print("SIMULATION ONLY: using a fake client for the following bridge call",flush=True)
            client=Double()
            conv.client=client
            for t in ("ask about mapo tofu","yes","two servings","repeat","exit consultation"):
                conv.reply_stream(t,speaker)
            assert len(client.calls)==1 and "ginger" in speaker.data
            assert not (root/"state.json").exists()
        finally:
            conv.xc.close()
    print("XC30 BRIDGE PASS (simulated microphone text and speaker)")
