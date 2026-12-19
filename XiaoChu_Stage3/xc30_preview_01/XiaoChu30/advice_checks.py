"""Protocol tests with local doubles. No external traffic or recipe claims."""
from types import SimpleNamespace
import json
from kitchen import BookGuide
from cooking_session import CookingSession
from xc_semantics import Interpreter

class Double:
    def __init__(self):
        self.calls=[]
        self.key=True
        self.error=None

    def has_key(self): return self.key

    def chat(self,messages,temperature,max_tokens,timeout_s):
        data=json.loads(messages[1]["content"])
        self.calls.append(data)
        if self.error=="timeout": raise TimeoutError("simulated failure")
        answer="测试回复。" if data["language"]=="简体中文" else "Sample answer."
        if self.error=="empty": answer=""
        return SimpleNamespace(text=answer,finish_reason="length" if self.error=="short" else "stop",prompt_tokens=21,completion_tokens=9)

def check():
    client=Double()
    guide=BookGuide(":memory:")
    s=CookingSession()
    def turn(text,en=False,route=None):
        p=Interpreter(client)
        r=guide.turn(text,en,s,p)
        assert r and p.called==(route is not None),(text,r,p.route)
        if route: assert route==p.route
        return r
    try:
        for name in guide.book:
            guide.reset()
            turn("今天我想做"+name)
            assert guide.dish==name and not guide.advice
        guide.reset()
        turn("你好小厨今天我想做一道糖醋里脊")
        assert guide.advice.dish=="糖醋里脊"
        turn("好了")
        turn("不用了")
        assert not guide.advice and not client.calls
        turn("糖醋里脊")
        turn("可以")
        turn("负三百克")
        turn("零克")
        assert not client.calls
        assert "仅供参考" in turn("我有三百克猪里脊",route="consult-recipe")
        turn("下一步")
        turn("重复")
        assert len(client.calls)==1
        turn("没有白糖怎么办",route="consult-followup")
        assert client.calls[-1]["recipe"]=="测试回复。"
        turn("退出咨询")
        assert not guide.advice and not guide.card
        turn("I'd like to make sweet and sour pork",True)
        turn("yes",True)
        turn("three hundred grams of pork",True,"consult-recipe")
        assert "300" in client.calls[-1]["amount"]
        turn("can I omit sugar",True,"consult-followup")
        turn("exit consultation",True)
        turn("红烧排骨")
        turn("600克")
        turn("开始备菜")
        old=(guide.dish,guide.step,guide.index,guide.weight)
        turn("咨询麻婆豆腐")
        turn("需要")
        turn("两人份",route="consult-recipe")
        assert "排骨" not in str(client.calls[-1])
        turn("ready",True)
        assert "排骨" in turn("退出咨询")
        assert old==(guide.dish,guide.step,guide.index,guide.weight)
        assert "姜" in turn("好了")
        for err in ("timeout","empty","short"):
            client.error=err
            turn("咨询酸菜鱼")
            turn("可以")
            assert "未成功" in turn("默认",route="consult-recipe")
            assert not guide.advice and guide.index==1
        client.key=False
        turn("咨询麻婆豆腐")
        assert "未发出" in turn("可以")
        assert not guide.advice and guide.index==1
        print("PASS: consultation consent, amount, follow-ups, cancellation, resume, missing key and failures (simulated)")
    finally: guide.close()
