"""Label evidence and guided voice turns. No image, clock or bottle order as a product identifier."""
import json
import re
import unicodedata
from pathlib import Path
from itertools import permutations

def clean(s):
    s = unicodedata.normalize("NFKD", s.casefold())
    return re.sub(r"[^a-z0-9\u3400-\u9fff]+", " ", "".join(c for c in s if not unicodedata.combining(c))).strip()

def load(path):
    data = json.loads(path.read_text(encoding="utf8"))
    seen = {}
    for key, row in data.items():
        if not all(isinstance(row.get(n), str) and row[n].strip() for n in ("zh","en","use_en","use_zh")):
            raise ValueError(key)
        if not isinstance(row["aliases"],list) or not row["aliases"]:
            raise ValueError(key)
        for word in row["aliases"]:
            norm = clean(word).replace(" ","")
            if not norm or seen.setdefault(norm,key) != key:
                raise ValueError("Invalid or ambiguous alias " + word)
    return data

DATA = load(Path(__file__).with_name("catalog.json"))
CN = {}
LATIN = {}
for key, row in DATA.items():
    for alias in row["aliases"]:
        token = clean(alias).replace(" ","")
        (CN if re.search("[一-鿿]",token) else LATIN)[token] = key

def resolve(keys):
    keys = set(keys) - {None}
    if keys & {"soy_light","soy_dark"}:
        keys.discard("soy_sauce")
    if any(k.endswith("_vinegar") for k in keys):
        keys.discard("vinegar")
    return next(iter(keys)) if len(keys)==1 else None

# Avoid treating back-panel ingredients and unrelated products as labels.
IGNORE = re.compile(r"配料|成分|营养|添加剂|含有|不含|口味|风味|饮料|味的|代替|不加|无添加酱油|\b(?:ingredients?|contains?|nutrition|zutaten|enthalt|flavou?red|free|drink|seeds?|milk|ersatz)\b")
BLOCK = re.compile(r"(?:芝麻粒|豆奶|豆浆|酱油味|醋饮|调味汁|油醋汁|酱油膏|醋酸|香油精|无醇|无酒精|非酒精)|\b(?:alkoholfrei|ohne alkohol|alcohol free|soy milk|sesame seeds?)\b")
def chinese(t):
    if t in CN:
        return {CN[t]}
    # Whole endings only. Generic single-character 醋 must stand alone.
    hits = {k for a,k in CN.items() if len(a)>1 and t.endswith(a) and len(t)-len(a)<=12}
    if not hits:
        return set()
    for a,k in CN.items():
        if len(a)>1 and a in t and not any(a in b and t.endswith(b) and b!=a for b in CN):
            hits.add(k)
    return hits

def latin(t):
    hits = set()
    words = t.split()
    for i in range(len(words)):
        for n in range(1,min(5,len(words)-i)+1):
            token = "".join(words[i:i+n])
            if token in LATIN:
                hits.add(LATIN[token])
    return hits

from collections import Counter, deque, namedtuple
from functools import lru_cache

# Derive two-part labels from the catalog, never from test images or brand names.
# Short qualifiers have too many near neighbours to tolerate substitutions.
PAIRS = set()
for category, row in DATA.items():
    for name in row["aliases"]:
        words = clean(name).split()
        if len(words) >= 2 and all(w.isascii() and w.isalpha() for w in words):
            left, right = words[0], "".join(words[1:])
            if len(left)>=4 and len(right)>=3:
                PAIRS.add((left,right,category))
PAIRS = sorted(PAIRS)

@lru_cache(maxsize=4096)
def cost(word, ref):
    """Bounded Levenshtein distance. A value of 99 means insufficient evidence."""
    if word == ref:
        return 0
    if len(ref) >= 4 and len(word)==len(ref)+1 and word.endswith(ref):
        return 1
    limit = 2 if len(ref)>=6 else 1
    if len(ref)<5 or abs(len(word)-len(ref))>limit or len(word)<4 or word[0]!=ref[0]:
        return 99
    prev = list(range(len(ref)+1))
    for i,c in enumerate(word,1):
        curr=[i]
        for j,r in enumerate(ref,1):
            curr.append(min(curr[-1]+1,prev[j]+1,prev[j-1]+(c!=r)))
        if min(curr)>limit:
            return 99
        prev=curr
    return prev[-1] if prev[-1]<=limit else 99

def compounds(rows):
    # Only use adjacent text inside a box, or two complete fragments in a frame.
    # Do not stitch different camera frames into a synthetic label.
    tokens=set()
    pairs=set()
    for text in rows:
        words=text.split()
        if 1<=len(words)<=2:
            tokens.add("".join(words))
        for i in range(len(words)-1):
            for end in range(i+2,min(len(words),i+4)+1):
                pairs.add((words[i],"".join(words[i+1:end])))
    pairs.update(permutations(sorted(tokens),2))
    hits=set()
    for a,b in pairs:
        matches=[]
        for left,right,key in PAIRS:
            if abs(len(left)-len(a))>1 or abs(len(right)-len(b))>2:
                continue
            da=cost(a,left)
            if da>2 or (da==2 and (len(right)<9 or a[:2]!=left[:2] or a[-2:]!=left[-2:])):
                continue
            db=cost(b,right)
            # If both words are damaged require a long, distinctive noun.
            if db>2 or (da and db and len(right)<8):
                continue
            if (da+db)*5>len(left)+len(right) and not (
                len(left)+len(right)>=15 and da+db<=4 and b[-3:]==right[-3:]):
                continue
            matches.append((da+db,key))
        if matches:
            best=min(matches)[0]
            hits.update(key for d,key in matches if d==best)
    return hits

Vote = namedtuple("Vote","confirmed votes gap_cleared")
PARENTS = {"soy_light":"soy_sauce","soy_dark":"soy_sauce"}
PARENTS.update({k:"vinegar" for k in DATA if k.endswith("_vinegar")})

class LabelWindow:
    """One vote per fresh frame. Never turn a generic vote into a subtype vote."""
    def __init__(self, base):
        self.window_size=base.window_size
        self.min_votes=base.min_votes
        self.clear_after_s=max(3.5,base.clear_after_s)
        self.rows=deque(maxlen=self.window_size)
        self.reset()

    def reset(self):
        self.rows.clear()
        self.last=None

    def pending_detail(self):
        counts=Counter(k for k in self.rows if k)
        details=[k for k in counts if k in PARENTS]
        return (len(counts)==1 and max(counts.values())==self.min_votes-1) or (len(details)==1 and counts[details[0]]==self.min_votes-1
                and set(counts)<={details[0],PARENTS[details[0]]})

    def observe(self,key,now):
        gap=self.last is not None and now-self.last>=self.clear_after_s
        if gap:
            self.reset()
        if key:
            self.last=now
        self.rows.append(key)
        return self.result(gap=gap)

    def result(self,final=False,gap=False):
        counts=Counter(k for k in self.rows if k)
        if not counts:
            return Vote(None,0,gap)
        families={PARENTS.get(k,k) for k in counts}
        if len(families)!=1:
            return Vote(None,0,gap)
        family=next(iter(families))
        if family not in PARENTS.values():
            n=counts[family]
            return Vote(family if n>=self.min_votes else None,n,gap)
        specific=set(counts)-{family}
        if len(specific)>1:
            return Vote(None,0,gap)
        if specific:
            name=next(iter(specific))
            if counts[name]>=self.min_votes:
                return Vote(name,counts[name],gap)
        total=sum(counts.values())
        if final and total>=self.min_votes:
            return Vote(family,total,gap)
        return Vote(None,max(counts.values()),gap)



# Accept compound names joined to short, clipped modifiers on curved labels.
# Only product names at the end of one box, never a brand or an isolated seed.
@lru_cache(maxsize=1024)
def fused(t):
    word=t.replace(" ","")
    if len(word)>36 or not word.isalpha():
        return set()
    hits=set()
    for alias,key in LATIN.items():
        if len(alias)<7 or key not in ("sesame_oil","cooking_wine"):
            continue
        if word.endswith(alias):
            head=word[:-len(alias)]
            if len(head)<=4 or head in ("premium","toasted","roasted","organic","refined","natural","chinese","japanese"):
                hits.add(key)
    return hits

@lru_cache(maxsize=2048)
def distance(a,b):
    if abs(len(a)-len(b))>4:
        return 99
    prev=list(range(len(b)+1))
    for i,c in enumerate(a,1):
        row=[i]
        for j,r in enumerate(b,1):
            row.append(min(row[-1]+1,prev[j]+1,prev[j-1]+(c!=r)))
        prev=row
    return prev[-1]

def exclude_wine(text):
    return bool(re.search(r"无醇|无酒精|alkoholfrei|ohnealkohol|alcoholfree|nonalcoholic|alkoholarm|alkohol0|entalkoholisiert|reisessig|ricevinegar|reismilch|reisdrink|ricemilk",text))

class GermanClues:
    """Require corroboration of rice, alcohol and cooking on the same scan."""
    def __init__(self):
        self.rows=deque(maxlen=5)
        self.token=self.last=None

    def vote(self,token,en,now):
        if self.token!=token or self.last is None or now-self.last>=3.5 or now<self.last:
            self.rows.clear()
        self.token,self.last=token,now
        joined=[clean(t).replace(" ","") for t in en]
        veto=any(exclude_wine(w) for w in joined) or exclude_wine("".join(joined))
        words={w for t in en if not IGNORE.search(clean(t)) for w in clean(t).split()}
        words.update(w for w in joined if len(w)<=19)
        rice=any(len(w)>=9 and (distance(w,"reisgetrank")<=2 or
                 w.startswith("rei") and distance(w,"reisgetrank")<=3) for w in words)
        alcohol=any(len(w)>=11 and distance(w,"alkoholhaltiges")<=4 for w in words)
        cook=any(5<=len(w)<=10 and distance(w[-6:],"kochen")<=1 for w in words)
        self.rows.append((rice,alcohol,cook,veto))
        if any(row[3] for row in self.rows) or not rice:
            return False
        # A vote must have fresh evidence. Two matching frames can support a
        # third partially occluded one; a lone beverage name can never vote.
        totals=[sum(row[i] for row in self.rows) for i in range(3)]
        return bool((cook and alcohol) or
                    ((cook or alcohol) and min(totals)>=2))



def decide(cn, en, german=False):
    keys = set()
    pieces = []
    evidence = []
    for item in cn + en:
        p = float(item["confidence"])
        if not .55 <= p <= 1:
            continue
        t = clean(item["text"])
        if not t or ((IGNORE.search(t) or BLOCK.search(t)) and t!="sesame seed oil") or re.search(r"\b(?:protein|beans|yogurt|cookies?|ice cream|biscuits?|chocolate|bread|soap|shampoo|candy|chips|snacks?|crackers?|noodles?)\b",t):
            continue
        t = re.sub(r"\b\d+\s*(?:ml|kg|g|l|oz)\b"," ",t).strip()
        if re.search("[一-鿿]",t):
            found = chinese(t.replace(" ",""))
        else:
            found = latin(t) | fused(t)
            if t and len(t)<=96:
                pieces.append(t)
        if found:
            evidence.append((t,p))
            keys.update(found)
    inferred=compounds(pieces)
    keys.update(inferred)
    if german and not any(re.search(r"无醇|无酒精|alkoholfrei|ohnealkohol|alcoholfree",clean(i["text"]).replace(" ","")) for i in cn+en):
        keys.add("cooking_wine")
    if keys=={"cooking_wine"} and any(exclude_wine(clean(it["text"]).replace(" ","")) for it in cn+en):
        keys.discard("cooking_wine")
    if any(re.match(r"^(?:no|non|without|kein|ohne)(?:pure)?(?:sesam|cookingwine)",t.replace(" ","")) for t in pieces):
        keys.discard("sesame_oil")
        keys.discard("cooking_wine")
    k = resolve(keys)
    if not k:
        return {"matched":False,"reason":"conflict" if keys else "unknown","candidates":sorted(keys)}
    r=DATA[k]
    scores=[p for t,p in evidence if k in (chinese(t.replace(" ","")) if re.search("[一-鿿]",t) else latin(t) | fused(t))]
    return dict(matched=True,condiment=k,name_zh=r["zh"],name_en=r["en"],
                confidence=max(scores,default=None),reason="label" if scores else "combined")

def announce(lang,k):
    r=DATA.get(k)
    if not r:
        return ""
    if lang=="zh":
        return "这是"+r["zh"]+"，适合"+r["use_zh"]+"。"
    return "This is "+r["en"]+". It works well for "+r["use_en"]+"."

NEG = re.compile(r"不用|不要|别再|别换|先别|别看|别识别|暂不|不想|不是|不用再|\b(?:not|dont|never|no|stop|cancel|don t)\b")
def enter(text):
    t=clean(text)
    if NEG.search(t):
        return False
    return bool((re.search("识别|辨认|看看|认一下|认识|分辨",t) and re.search("调料|调味|佐料|这几瓶|这些瓶",t))
                or (re.search(r"\b(identify|recognize|recognise|check|scan|tell|recognition)\b",t) and
                    re.search(r"\b(seasonings?|condiments?|sauces?|bottles?)\b",t)))

def intent(text):
    t=clean(text)
    if re.fullmatch(r"(?:请)?跳过(?:这[一]?瓶|这个)?|skip(?: this (?:one|bottle))?",t):
        return "skip"
    if NEG.search(t) and not re.search("能不能用|可不可以用",t):
        return "hold"
    if re.search(r"替代|代替|换成|能用|区别|不同|为什么|怎么做|用多少|放多少|能不能用|可以用|代用|代换|\b(substitute|replace|instead|difference|why|how much|can i use)\b",t):
        return "ask"
    if re.search(r"用途|做什么用|有啥用|怎么用|有什么用|适合|干什么用|\b(used for|use it|use this|good for|use that)\b",t):
        return "usage"
    if re.search(r"再说|重复|没听清|叫什么|刚才是什么|\b(repeat|say that again)\b",t):
        return "repeat"
    if re.search(r"下[一个]*瓶|换一瓶|再试一次|再识别|继续识别",t):
        return "next"
    if (re.search("这[一]?瓶|这个|这是什么|那瓶|那个|这一款",t) and re.search("什么|看看|看一下|识别|认认|辨认|呢|哪种|认一下",t)):
        return "next"
    if re.search(r"\b(next (?:one|bottle)|try again|another bottle)\b",t):
        return "next"
    if re.search(r"\b(this|that|one|bottle)\b",t) and re.search(r"\b(check|identify|recognize|scan|what|whats|about|tell|try)\b",t):
        return "next"
    return "unknown"

def lookup(k,question,lang,client=None):
    """Only invoked after explicit, single-use permission."""
    try:
        if client is None:
            from llm_client import DeepSeekClient
            client=DeepSeekClient()
        if not client.has_key():
            return ""
        prompt="Answer only the culinary question in "+("Chinese" if lang=="zh" else "English")+". Give a brief cooking suggestion in one sentence. Do not claim to see the label or guarantee ingredients. No markup."
        payload=json.dumps(dict(seasoning=DATA[k][lang],question=question[:240]),ensure_ascii=False)
        r=client.chat([dict(role="system",content=prompt),dict(role="user",content=payload)],max_tokens=170,temperature=.2,timeout_s=8)
        out=r.text.strip()
        if not 2<=len(out)<=350 or getattr(r,"finish_reason","stop")!="stop" or re.search(r"https?://|[<>{}]",out):
            return ""
        if lang=="zh" and not re.search("[一-鿿]",out) or lang=="en" and re.search("[一-鿿]",out):
            return ""
        return out
    except Exception:
        return ""

def respond(mode,text,legacy,client=None):
    def say(zh,en):
        return zh if mode.lang=="zh" else en
    t=clean(text)
    q=getattr(mode,"_spice_question",None)
    mode._spice_question=None
    k=getattr(mode,"_spice_last",None)
    if q and t in ("同意联网","可以联网","yes go online","consult online"):
        if k and k==q[0] and mode.state=="WAITING":
            return lookup(k,q[1],mode.lang,client) or say("联网咨询暂时不可用。","Online advice is unavailable.")
        return say("请重新识别。","Please scan again.")
    if q and t in ("取消","不用了","no","cancel"):
        return say("已取消。","Cancelled.")
    action=intent(text)
    if action=="hold":
        return say("好的，不换瓶。","Okay, no new scan.")
    if action in ("usage","repeat","ask"):
        if mode.state!="WAITING" or not k:
            return say("请先让我认清这瓶调料。","Please let me identify the bottle first.")
        if action=="ask":
            mode._spice_question=(k,text)
            return say("要把调料名和问题发给在线智能助手吗？可能收费。请说同意联网或取消。",
                       "Send the seasoning name and question for online advice? Fees may apply. Say consult online or cancel.")
        return announce(mode.lang,k)
    if action=="next":
        mode.begin()
        return ""
    if action=="skip":
        mode.finish("skipped")
        mode._spice_last=None
        return say("已跳过。","Skipped.")
    previous=(mode.state,getattr(mode,"bottle",None))
    result=legacy(text)
    if result or previous!=(mode.state,getattr(mode,"bottle",None)) or mode.state!="WAITING":
        return result
    return say("要看下一瓶，请说这个呢。也可以问这瓶怎么用。",
               "Say next bottle to scan, or ask what it is used for.")

