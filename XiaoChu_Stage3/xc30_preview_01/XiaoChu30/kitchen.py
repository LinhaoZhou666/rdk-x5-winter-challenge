"""Data-driven guide for the XiaoChu voice project. No network is needed for steps."""
import json
import math
import re
from pathlib import Path
import xc_guide as base
from recipe import Recipe, RecipeItem, scale_recipe
from cooking_session import Dish, Stage
from xc_semantics import masses
from consult import Advice, requested_name, EXPLICIT

ROOT = Path(__file__).resolve().parent


def read_book(folder):
    book, aliases = {}, {}
    for path in sorted(folder.glob("*.yaml")):
        try:
            # JSON is a strict, dependency-free subset of YAML 1.2.
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            form=data["formula"]
            recipe=Recipe(dish_name=form["dish_name"],base_servings=form["base_servings"],
                          base_main_weight_g=form["base_main_weight_g"],source="builtin_reference")
            for stage,group in recipe.stages():
                group.extend(RecipeItem.from_dict(a) for a in form.get(stage,[]))
            name = recipe.dish_name
            if not recipe.main_ingredients or recipe.main_ingredients[0].unit != "g":
                raise ValueError("first main ingredient must be weighed in grams")
            if not 0 < recipe.base_main_weight_g == recipe.main_ingredients[0].amount <= 5000:
                raise ValueError("main weight mismatch")
            units = {}
            groups = dict(recipe.stages())
            for group, items in groups.items():
                seen = set()
                for x in items:
                    if not x.name or x.name in seen or not data["terms"][x.name].strip():
                        raise ValueError("invalid or duplicate ingredient")
                    seen.add(x.name)
                    if not math.isfinite(x.amount) or x.amount <= 0 or x.unit not in ("g","ml") or units.setdefault(x.name,x.unit)!=x.unit:
                        raise ValueError("invalid amount or inconsistent units")
                    if x.scaling not in ("linear","capped","fixed","step"):
                        raise ValueError("unsupported scaling")
            if not data["prep"] or not data["cook"]:
                raise ValueError("both phases required")
            optional = {x.name for k,items in groups.items() if k.startswith("optional") for x in items}
            for phase in ("prep","cook"):
                if not any("requires" not in a for a in data[phase]):
                    raise ValueError("phase must have a mandatory step")
                for step in data[phase]:
                    if not all(step[k].strip() for k in ("zh","en")):
                        raise ValueError("missing translation")
                    if "requires" in step and step["requires"] not in optional:
                        raise ValueError("bad optional reference")
                    if "amounts" in step and not groups.get(step["amounts"]):
                        raise ValueError("missing quantity group")
                    if not set(step.get("targets",[])) <= units.keys():
                        raise ValueError("undefined step target")
                    if "minutes" in step and (type(step["minutes"])!=int or not 1<=step["minutes"]<=1440):
                        raise ValueError("invalid timer")
            for title in [name,data["title"],*data["aliases"]]:
                key = title.lower().strip()
                if not key or aliases.setdefault(key,name)!=name or name in book:
                    raise ValueError("duplicate or empty dish name")
            data.update(recipe=recipe,optional=optional)
            book[name]=data
        except Exception as exc:
            raise ValueError(f"{path.name}: {exc}") from exc
    if not book:
        raise ValueError("No recipes")
    return book,aliases


class BookGuide(base.Guide):
    folder = ROOT/"recipes"

    def __init__(self,*args,**kwargs):
        self.book,self.aliases=read_book(self.folder)
        super().__init__(*args,**kwargs)

    def set_dish(self,name):
        super().set_dish(name)
        self.advice=None
        self.card=self.book.get(name)
        self.index=0
        self.skip=set()
        self.blocked=False

    def sync(self,s):
        if self.card and self.step=="plate":
            s.cooking_authorized=False
            s.current_stage=Stage.COOKING
            s.current_step=len(self.card["prep"])+len(self.card["cook"])+1
            return
        super().sync(s)
        if self.card and self.step in ("cut","cook"):
            s.current_step=1+self.index+(len(self.card["prep"]) if self.step=="cook" else 0)

    def row(self):
        if self.step in ("cut","cook"):
            return self.card["prep" if self.step=="cut" else "cook"][self.index]
        return {}

    def move(self):
        phase="prep" if self.step=="cut" else "cook"
        rows=self.card[phase]
        self.index+=1
        while self.index<len(rows) and rows[self.index].get("requires") in self.skip:
            self.index+=1
        if self.index==len(rows):
            self.step="ready" if phase=="prep" else "plate"
            self.index=0
        if self.step=="cook":
            self.cook=self.index

    def portions(self,s):
        if not self.card: return super().portions(s)
        if not self.weight: return {}
        parts={}
        for x in scale_recipe(self.card["recipe"],main_weight_g=self.weight).items:
            k=x.item.name
            if k in self.skip: continue
            value=x.scaled_amount
            if self.level and k in ("盐","生抽","老抽"):
                value=round(value*(1+self.level*.1),1)
            parts.setdefault(x.stage,{})[k]=(value,x.item.unit)
        return parts

    def measure(self,s,en,scope="total",only=None):
        if not self.card: return super().measure(s,en,scope,only)
        if not self.weight: return self.cue(en)
        amounts={}
        for group,items in self.portions(s).items():
            if scope not in ("total",group): continue
            for k,(n,u) in items.items():
                if only and k!=only: continue
                amounts[k]=(round(amounts.get(k,(0,u))[0]+n,1),u)
        if not amounts: return "Not in this portion." if en else "这部分没有这一项。"
        def item(k,n,u):
            if en:
                unit="gram" if u=="g" else "milliliter"
                return base.fmt(n)+" "+unit+(" of " if n==1 else "s of ")+self.card["terms"][k]
            return k+base.fmt(n)+("克" if u=="g" else "毫升")
        line=(", " if en else "，").join(item(k,*v) for k,v in amounts.items())
        return line+(". " if en else "。")

    def cue(self,en):
        if not self.card: return super().cue(en)
        if not self.weight:
            main=self.card["recipe"].main_ingredients[0].name
            return ("How many grams of "+self.card["terms"][main]+" do you have?") if en else "你有多少克"+main+"？"
        cues={"materials":("准备好说开始备菜。","Say start prep."),
              "ready":("准备好后说开始烹饪。","Say start cooking when ready."),
              "plate":("装盘后请说出锅了。","Once plated, say dish is done."),
              "feedback":("这次味道怎么样？","How did it taste?")}
        return cues.get(self.step,("完成后说好了。","Say ready when done."))[int(en)]

    def prompt(self,s,en):
        row=self.row()
        msg=row.get("en" if en else "zh","")
        if "amounts" in row:
            msg+=" "+self.measure(s,en,row["amounts"])
        if "minutes" in row:
            n=str(row["minutes"])
            msg+=(" Check after "+n+" minutes. Say start timer for a reminder." if en
                  else "建议"+n+"分钟后检查。需要提醒就说开始计时。")
        return (msg+" "+self.cue(en)).strip()

    def turn(self,raw,en,s,interpreter=None):
        self.facts={}
        try:
            return self.handle(base.norm(raw).strip("。，!！. ,"),en,s,interpreter)
        finally:
            if self.card: self.sync(s)

    def handle(self,t,en,s,parser):
        def say(z,e): return e if en else z
        def exact(p): return re.fullmatch(p,t)
        if self.advice and not self.visual and not self.awaiting_label:
            if re.search(r"过敏|忌口|不能吃|allerg|intoleran",t):
                self.advice=None
                self.blocked=True
                return say("咨询已停止，无法核实过敏原。请先核对完整配料。","Advice stopped. I cannot verify allergens. Check the ingredients.")
            if exact(r"还有多久|还剩多久|取消计时|计时状态|cancel timer|time left|cancel the timer"):
                return self.timer("取消计时" if re.search("取消|cancel",t) else "计时状态",en)
            answer=self.advice.reply(t,en,parser)
            if self.advice.closed:
                self.advice=None
                answer+=self.prompt(s,en) if self.card else say("请说菜名。","Name a dish.")
            return answer
        if self.visual or self.awaiting_label:
            if not self.card: return super().turn(t,en,s,parser)
            label,self.visual=self.visual,None
            self.awaiting_label=False
            label=label or base.xc_labels.named(t)
            if label:
                query,self.visual_query=self.visual_query or t,""
                source,self.visual_source=self.visual_source,"camera"
                return base.xc_labels.reply(self,s,label,en,source,query) or self.cue(en)
        result=base.xc_taste.identify(self,t,en) or base.xc_labels.compare(t,en)
        if result: return result
        if exact("菜单|有哪些菜|list recipes|menu"):
            return (", " if en else "、").join(v["title"] if en else k for k,v in self.book.items())
        if exact("退出菜谱|取消做菜|结束本次烹饪|cancel recipe|exit recipe"):
            self.reset()
            s.dishes=[]
            s.ingredient_weights.clear()
            s.current_stage=Stage.IDLE
            s.cooking_authorized=s.ready_for_preparation=False
            s.current_step=None
            s.prep=None
            return say("已退出菜谱，独立计时器保留。","Recipe closed. Timers are separate.")
        if re.search(r"过敏|忌口|不能吃|allerg|intoleran",t):
            self.blocked=True
            return say("当前流程已暂停，不能核实过敏原。请先核对完整配料。","Paused. I cannot verify allergens. Check every ingredient first.")
        if exact(r"开始计时|开始计时吧|start (?:the )?timer"):
            n=self.row().get("minutes")
            if not n: return say("请告诉我计时几分钟。","How many minutes?")
            return self.timer("开始计时"+str(n)+"分钟",en)
        if exact("还剩多久|还有多久|how long is left|time remaining"):
            return self.timer("计时状态",en)
        if re.search(r"计时|倒计|提醒|闹钟|还剩|timer|time left|countdown|remind",t):
            reply=self.timer(t,en)
            if reply: return reply
        if self.blocked:
            return say("请说退出菜谱。","Say cancel recipe.")
        if not self.card or EXPLICIT.fullmatch(t) or self.step=="feedback" and re.search("想做|想吃|make |cook ",t):
            candidate=requested_name(t,not self.card or self.step=="feedback")
            if candidate and candidate not in self.aliases and not any(k in t for k in self.aliases):
                self.advice=Advice(candidate)
                return self.advice.intro(en)
            if self.card and EXPLICIT.fullmatch(t) and candidate in self.aliases:
                return say("这道菜在菜单里。请先退出当前菜谱再选菜。","This dish is on the menu. Cancel the current recipe first.")
        if self.step=="feedback" or not self.card:
            names={v for k,v in self.aliases.items() if k in t}
            if len(names)>1: return say("请一次选一道菜。","Choose one dish.")
            if names and not re.search("不要|不做|不想|don't|do not",t):
                name=names.pop()
                self.set_dish(name)
                s.dishes=[Dish(name=name)]
                s.recipes[name]=self.card["recipe"]
                s.prep=None
                s.ingredient_weights.clear()
                self.facts["dish_added"]=name
                self.waiting=True
                intro=say(name+"。",self.card["title"]+". ")
                if self.level: intro+=base.xc_taste.describe(self.level,en)+". "
                return intro+self.cue(en)
            if self.card:
                return self.feedback(t,en,s) or self.cue(en)
            return say("请说一道菜名，或说菜单。","Name a dish or say menu.")
        if exact("重复|再说一遍|当前步骤|repeat|repeat that|current step"):
            return self.prompt(s,en)
        terms=self.card["terms"]
        mentioned=[k for k,v in terms.items() if k in t or re.search(r"\b"+re.escape(v.lower().rstrip("s"))+r"s?\b",t)]
        mentioned=[k for k in mentioned if not any(k!=j and k in j for j in mentioned)]
        if re.search(r"没有|没买|不放|不吃|不喜欢|能省|可以省|缺少|不用|omit|skip |without|don't have|do not have|have no|^no ",t):
            if not mentioned or len(mentioned)>1 or re.search(r"如果|假如|what if|不是没有|并非",t):
                return say("请单独说明缺哪一种食材。","Name one missing ingredient.")
            k=mentioned[0]
            if k not in self.card["optional"]:
                self.blocked=True
                return say("这项没有标为可选。先暂停，请说退出菜谱后重新选择。","That ingredient is required. Say cancel recipe and choose again.")
            if self.step!="materials":
                return say("备菜已开始，未改配方。要修改请退出菜谱后重选。","Prep has started. Cancel and reselect to change ingredients.")
            self.skip.add(k)
            return say("可以，这次省略"+k+"，其他用量不变。","I will omit "+terms[k]+". Other amounts stay the same. ")+self.cue(en)
        if re.search("多少|用量|几克|毫升|一共|配方|配料表|how much|how many|total|ingredients",t):
            group="total"
            if not re.search("合计|一共|总共|总量|全菜|total",t):
                if re.search("腌|marinad",t): group="marinade"
                elif re.search("碗汁|调味汁|sauce mix|for the sauce",t): group="sauce"
            return self.measure(s,en,group,mentioned[0] if len(mentioned)==1 else None)
        if self.step=="materials":
            weights=masses(t)
            if weights:
                main=self.card["recipe"].main_ingredients[0].name
                w=weights[0]
                bare=t.replace(w.phrase,"").strip()
                if (len(weights)!=1 or not 0<w.grams<=5000 or re.search("如果|假如|不|没|吗|[?？-]|what if|not |don't",t)
                    or (main not in mentioned and not re.fullmatch(r"我有|我现在有|有|按|改成|i have|use|make it|",bare)
                        and not base.grams(t,main,False))):
                    return say("请只报主料净重，单位克。","Give only the main weight in grams.")
                self.weight=w.grams
                self.waiting=False
                s._commit_weight(main,self.weight,self.facts)
                return self.measure(s,en)+" "+self.cue(en)
            if not self.weight: return self.cue(en)
            if exact(r"(?:小厨)?开始备菜吧?|开始准备食材|start (?:the )?prep(?:aration)?|begin prep|好了|ready"):
                self.step="cut"
                self.index=-1
                self.move()
                return self.prompt(s,en)
        if re.search("怎么|什么|如何|为什么|how|what|why",t):
            for entry in self.card.get("tips",[]):
                if any(term in t for term in entry["keywords"]):
                    return entry["en" if en else "zh"]+" "+self.cue(en)
        if re.search("多久|多长时间|how long",t) and self.row().get("minutes"):
            return self.prompt(s,en)
        if self.step=="ready" and exact(r"(?:开始烹饪|开始炒菜|开始下锅|确认开火|开火|现在可以开火了)(?:吧|了)?|start cooking"):
            self.step="cook"
            self.index=-1
            self.move()
        elif self.step=="plate" and exact(r"出锅了|装盘了|做好了|dish is done|finished cooking|it.s plated"):
            self.step="feedback"
        elif self.step in ("cut","cook") and (exact(r"(?:已经|都)?(?:好|做好|弄好|完成)了[呀啊]?|好啦|下一步|(?:i'm |i am )?ready|done|next(?: step)?")
              or any(exact(r"(?:都)?"+re.escape(verb)+r"(?:好|完)了")
                     for verb in self.row().get("actions",[]))
              or (len(self.row().get("targets",[]))==1 and any(t==k+"切好了" for k in self.row()["targets"]))):
            self.move()
        elif parser and re.search(r"为什么|怎么|如何|什么是|区别|代替|how |why |what |difference|substitute",t):
            meaning=parser.interpret(t,en,self,self.card["recipe"],s,None)
            if parser.route=="llm-explain" and meaning.response: return meaning.response
        return self.prompt(s,en)
