"""Run from the root of Chinese-Cooking-Assistant."""
import sys
import os
import runpy
from pathlib import Path

here=Path(__file__).resolve().parent
voice=Path(os.environ.get("XC_VOICE_DIR",Path.cwd()/"src"/"voice")).resolve()
if not (voice/"xc_guide.py").is_file() and sys.argv[1:2]!=["voice"]:
    voice=here/"offline"/"src"/"voice"
if not (voice/"xc_guide.py").is_file():
    sys.exit("Run from the project root or set XC_VOICE_DIR.")
sys.path.insert(0,str(voice))
from kitchen import BookGuide, read_book
from cooking_session import CookingSession
import xc_guide

def connect():
    import cooking_dialogue
    class PreviewConversation(cooking_dialogue.CookingConversation):
        def __init__(self,*args,**kwargs):
            if "state_file" in kwargs:
                kwargs["state_file"]=str(Path(kwargs["state_file"]).with_suffix(".xc30.json"))
            super().__init__(*args,**kwargs)
            if not isinstance(self.xc,BookGuide):
                raise RuntimeError("The installed voice program did not load BookGuide")
    xc_guide.Guide=BookGuide
    cooking_dialogue.CookingConversation=PreviewConversation
    return PreviewConversation

def main():
    mode=sys.argv.pop(1) if len(sys.argv)>1 else "text"
    if mode=="test":
        from checks import run
        run()
        if (voice/"cooking_dialogue.py").exists():
            from checks import bridge
            bridge(connect())
        return
    if mode=="voice":
        if not (voice/"voice_assistant.py").is_file() or "from xc_guide import Guide" not in (voice/"cooking_dialogue.py").read_text(encoding="utf8"):
            sys.exit("Voice integration differs. Check cooking_dialogue.py before using this preview.")
        read_book(BookGuide.folder)
        connect()
        sys.argv[0]=str(voice/"voice_assistant.py")
        print("XC30 PREVIEW | separate preference and timer database",flush=True)
        runpy.run_path(sys.argv[0],run_name="__main__")
        return
    if mode not in ("text","online"): sys.exit("Use test, text, online or voice")
    client=None
    if mode=="online":
        if not (voice/"llm_client.py").is_file(): sys.exit("Run online from the board project root")
        from llm_client import DeepSeekClient
        client=DeepSeekClient()
        if not client.has_key(): sys.exit("Missing DEEPSEEK_API_KEY")
        print("Online mode. Consultation and extra knowledge questions may incur API fees.")
    from xc_semantics import Interpreter
    g=BookGuide(":memory:")
    s=CookingSession()
    en="en" in sys.argv
    print("菜单 / menu   zh / en   q = quit")
    try:
        while True:
            try: t=input("> ").strip()
            except (EOFError,KeyboardInterrupt): break
            if t=="q": break
            if t in ("zh","en"):
                en=t=="en"
                continue
            parser=Interpreter(client)
            g.last=g.turn(t,en,s,parser)
            print(g.advice.phase if g.advice else g.step,parser.route,g.last)
    finally: g.close()

if __name__=="__main__": main()
