"""Conservative, frame-local label classification for one centered bottle."""
import re
import unicodedata

# Chinese and international product names, not brands or sizes.
CATALOG = {
 "生抽":("light soy sauce","调味提鲜","seasoning","lightsoysauce|hellesojasauce|hellesojasosse|生抽"),
 "老抽":("dark soy sauce","主要用来上色","adding color","darksoysauce|dunklesojasauce|dunklesojasosse|老抽"),
 "米醋":("rice vinegar","凉拌或调酸","sour dressings","ricevinegar|ricewinevinegar|reisessig|米醋"),
 "白醋":("white vinegar","调酸，颜色浅","adding acidity with little color","whitevinegar|weisseressig|白醋"),
 "饺子醋":("dumpling vinegar","蘸饺子，可能已经调味","dipping dumplings","dumplingvinegar|饺子醋|餃子醋"),
 "香醋":("aromatic vinegar","凉拌、蘸食或调酸","dips and dressings","aromaticvinegar|chinkiangvinegar|zhenjiangvinegar|香醋"),
 "陈醋":("aged vinegar","增加酸味和陈香","adding rich acidity","agedvinegar|maturevinegar|陈醋|陳醋"),
 "黑醋":("black vinegar","调酸增香，具体品类要看标签","adding acidity and depth","blackvinegar|schwarzeressig|黑醋"),
 "料酒":("cooking wine","腌肉去腥增香","marinating meat","cookingricewine|cookingwine|shaoxingcookingwine|kochwein|reisgetrankzumkochen|reisgetrnkzumkochen|reiskochwein|cookinghuangjiu|料酒"),
 "芝麻油":("sesame oil","增香","finishing dishes","sesameoil|sesamöl|sesamol|芝麻油|香油"),
 "蚝油":("oyster sauce","调味提鲜","adding savory flavor","oystersauce|austernsauce|蚝油|蠔油"),
 "鱼露":("fish sauce","增添咸鲜味","salty seasoning","fishsauce|fischsauce|鱼露|魚露"),
 "豆瓣酱":("broad bean paste","炒出酱香","adding savory depth","broadbeanpaste|doubanjiang|豆瓣酱|豆瓣醬"),
 "辣椒油":("chili oil","增辣增香","adding heat","chill?ioil|chilliol|辣椒油"),
 "酱油":("soy sauce","调味","seasoning","酱油|醬油|soysauce|sojasauce|sojasosse"),
 "醋":("vinegar","调酸","adding acidity","vinegar|essig|醋"),
}


def clean(x):
    raw=unicodedata.normalize("NFKD",str(x)).casefold()
    return "".join(ch for ch in raw if ch.isalnum())


def canonical(name):
    for k,data in CATALOG.items():
        if clean(name) in (clean(k),clean(data[0])):
            return k
    return {"香油":"芝麻油","醬油":"酱油","蠔油":"蚝油","soylight":"生抽","soydark":"老抽","sesameoil":"芝麻油"}.get(clean(name),"")


def label(items):
    lines=[]
    for it in items or []:
        if not isinstance(it,dict):
            continue
        conf=it.get("confidence",it.get("score",it.get("conf")))
        try:
            if conf is not None and not float(conf)>=.62:
                continue
        except (ValueError,TypeError):
            continue
        v=clean(it.get("text",""))
        if v:
            lines.append(v)
    # OCR may return the adjective and the noun in either order.
    words=" ".join(lines)
    joined="".join(lines)
    hits={k for k,(_,_,_,pat) in CATALOG.items() if re.search(pat,joined)}
    if "sojasauce" in joined or "sojasosse" in joined or "soysauce" in joined or "酱油" in joined:
        if re.search(r"\b(?:dark|dunkle|dunkel)\b",words):
            hits.add("老抽")
        if re.search(r"\b(?:light|helle|hell)\b",words):
            hits.add("生抽")
    if "vinegar" in joined or "essig" in joined:
        for pat,k in (("rice|reis","米醋"),("white|weisser","白醋"),("dumpling","饺子醋"),
                      ("aromatic|chinkiang|zhenjiang","香醋"),("aged|mature","陈醋")):
            if re.search(r"\b(?:"+pat+r")\b",words):
                hits.add(k)
    if "zumkochen" in joined and re.search("reisgetr[a]?nk",joined):
        hits.add("料酒")
    if "wine" in lines and "cooking" in lines:
        hits.add("料酒")
    if any(v in joined for v in ("whitericevinegar","白米醋","ricewinevinegar")):
        hits.discard("白醋")
        hits.add("米醋")
    if hits & {"老抽","生抽"}:
        hits.discard("酱油")
    if any(k.endswith("醋") and k!="醋" for k in hits):
        hits.discard("醋")
    if len(hits)>1:
        return "conflict"
    return next(iter(hits),"")


def refine(raw):
    """Keep the upstream fuzzy matcher, veto contradictory explicit evidence."""
    result=dict(raw)
    k=label(result.get("ocr_items"))
    existing=canonical(result.get("name_zh") or result.get("name_en") or result.get("condiment")) if result.get("matched") else ""
    family=lambda x: ("酱油" if x in ("生抽","老抽","酱油") else "醋" if x.endswith("醋") else x)
    if k=="conflict" or (existing and k and k!=existing and
        (family(k)!=family(existing) or (k!=family(k) and existing!=family(existing)))):
        result.update(matched=False,name_zh="",name_en="",condiment=None,reason="conflicting_label")
        return result
    if existing and k in ("酱油","醋") and existing!=k:
        return result
    if k and (not result.get("matched") or existing in ("酱油","醋")):
        result.update(matched=True,name_zh=k,name_en=CATALOG[k][0],condiment=k,
                      confidence=0.0,reason="label_rule",source="label_rule")
    return result


_QTY = re.compile(
    r"多少|用量|各放|各加|各用|配比|比例|几克|几毫升|几勺|克数|怎么配|"
    r"\b(?:how much|how many|amounts?|quantit(?:y|ies)|ratio|measurements?)\b", re.I)


def requested(t):
    """Ingredients in an amount question. A class name must not hide a subtype."""
    t=t.lower()
    if not _QTY.search(t):
        return []
    t=re.sub(r'\b(light|dark)\s+(?:and|or)\s+(?=(?:dark|light)\s+soy)',r'\1 soy sauce and ',t)
    t=re.sub(r'\b(light|dark) soy\b(?! sauce)',r'\1 soy sauce',t)
    names=[k for k,(en,*_) in CATALOG.items() if k in t or en in t]
    if "生抽" in names or "老抽" in names:
        names=[k for k in names if k!="酱油"]
    if any(n!="醋" and n.endswith("醋") for n in names):
        names=[k for k in names if k!="醋"]
    return names


def amounts(g,s,t,en):
    names=requested(t)
    if len(names)<2 or not g.dish or not s.recipe_for(g.dish):
        return None
    if not g.weight:
        return g.measure(s,en)
    scope=("total" if re.search("总共|一共|全菜|合计|total",t) else
           "marinade" if re.search("腌|marinat",t) else
           "sauce" if re.search("碗汁|料汁|芡汁|sauce mix",t) else
           g.step if g.step in ("marinade","sauce") else "total")
    parts=g.portions(s)
    present={k for stage,part in parts.items() if scope in ("total",stage) for k in part}
    answers=[]
    for k in names:
        item="香油" if k=="芝麻油" and "香油" in present else k
        if item in present:
            answers.append(g.measure(s,en,scope,item))
        elif k in ("醋","酱油"):
            answers.append(compare("生抽和酱油",en) if k=="酱油" else
                           ("Which vinegar?" if en else "请说一下具体是哪种醋。"))
        else:
            answers.append(("No "+CATALOG[k][0]+" is listed here." if en else "这份配方里不用"+k+"。"))
    return " ".join(answers+[g.cue(en)])


def quantity_directive(t,en):
    names=requested(t)
    if not names:
        return ""
    return ("QUANTITY_QUERY. Read-only question. Answer in "+("English" if en else "Chinese")+
            ". First give an amount for each named ingredient separately, using the confirmed "
            "dish and main ingredient weight in context. This includes both light and dark soy when asked. "
            "For a dish without a local recipe, give a clearly marked suggested starting quantity, "
            "never claim a fixed recipe. If the weight is missing ask for it, never invent a baseline. "
            "Use ml for liquids, grams for solids. Do not equate grams and ml. No spoons. "
            "Do not replace amounts with a comparison, restart prep, move steps, or authorize cooking. "
            "Requested: "+", ".join(CATALOG[k][0] for k in names)+".")


def compare(t,en):
    if requested(t):
        return ""
    if re.search(r"酱油|醬油|soy sauce",t) and re.search(r"生抽|老抽|一样|区别|代替|替代|换成|酱油是什么|什么是酱油|same|instead|difference|interchange|substitute|is soy sauce light|what is soy sauce",t):
        return ("Light soy sauce is a type of soy sauce. A generic label does not confirm the type. Check for light or dark." if en
                else "生抽是酱油的一种，老抽也是。生抽重在提鲜，老抽重在上色。只写酱油，不能确定就是生抽。")
    if re.search(r"生抽|light soy",t) and re.search(r"老抽|dark soy",t):
        return ("Light soy sauce is mainly for seasoning. Dark soy sauce adds color. Check the recipe before swapping." if en else "生抽主要调味提鲜，老抽主要上色，先按配方选，不要直接等量换。")
    if re.search(r"米醋|rice vinegar",t) and re.search(r"白醋|饺子醋|white vinegar|dumpling vinegar",t):
        return ("Rice vinegar, white vinegar and dumpling vinegar can differ in flavor and acidity. Do not assume equal quantities." if en
                else "米醋带米香，白醋的酸味可能更直接，饺子醋还可能调过味。配方指定米醋时，先别等量替换。")
    return ""


def named(t):
    m=re.match(r"^(?:(?:这|那)(?:一)?(?:瓶|个)?(?:是|叫)|我拿的是|我说的是|(?:this|that|it) is (?:a )?)?\s*(.+?)[啊呀啦。.! ]*$",t)
    return canonical(m[1]) if m else ""


def reply(g,s,name,en,source="camera",query=""):
    k=canonical(name)
    if k not in CATALOG:
        return ""
    if source=="photo" and k=="香醋":
        return ("This looks like aromatic vinegar. It works well in dressings and dips." if en
                else "看瓶标，这瓶应该是香醋，适合凉拌或者蘸饺子。")
    english,zh_use,en_use,_=CATALOG[k]
    prefix={"voice":("你说的是","You said "), "reference":("这瓶看起来像","This looks like ")}.get(
        source,("这是","This is "))
    line=(prefix[1]+english+". " if en else prefix[0]+k+"。")
    asked=query.casefold()
    if source=="camera" and k in ("生抽","老抽"):
        light=bool(re.search("生抽|light soy",asked))
        dark=bool(re.search("老抽|dark soy",asked))
        if light!=dark and light!=(k=="生抽"):
            if k=="老抽":
                line=("That is dark soy sauce, not light soy sauce. " if en else "你拿的是老抽，不是生抽。")
            else:
                line=("That is light soy sauce, not dark soy sauce. " if en else "你拿的是生抽，不是老抽。")
    if k in ("酱油","醋"):
        g.awaiting_label=True
    if k=="酱油":
        line+=compare("生抽和酱油",en)
    elif k=="醋":
        line+=("I cannot tell which vinegar. Please tell me the type." if en else "还没分清具体品种，请告诉我是米醋、白醋，还是其他醋。")
    elif k=="老抽":
        line+=("It adds color." if en else "老抽主要用来上色。")
    elif k=="生抽":
        line+=("It seasons the dish." if en else "生抽主要用来调味提鲜。")
    else:
        line+=("It is used for "+en_use+". " if en else "通常用于"+zh_use+"。")
    if source=="reference":
        return line
    recipe={}
    if g.dish and g.weight and g.step in ("marinade","sauce"):
        stage=g.step
        recipe=g.portions(s).get(stage,{})
        if k in recipe:
            line+=g.measure(s,en,stage,k)
        elif k not in ("酱油","醋"):
            target="生抽" if "生抽" in recipe else next((v for v in recipe if v.endswith("醋")),"")
            if k.endswith("醋") and any(v.endswith("醋") for v in recipe):
                target=next(v for v in recipe if v.endswith("醋"))
            if target:
                line+=("This step calls for "+CATALOG.get(target,(target,))[0]+". Please check the other bottle." if en
                       else "这一步的配方里没有"+k+"，需要的是"+target+"，先别倒。")
            else:
                line+=("This is not in the current mixture." if en else "当前这份配方不用它。")
    elif k=="老抽" and g.dish=="青椒肉丝":
        line+=("Use light soy sauce for this recipe." if en else "这道菜的配方用生抽，先别倒老抽。")
    if g.dish and k not in ("酱油","醋") and g.step in ("marinade","sauce") and k in recipe:
        line+=" "+g.cue(en)
    return line


def has_photo():
    from pathlib import Path
    return (Path(__file__).resolve().parents[2]/"output"/"bottle_refs"/"xc164_aromatic.npz").is_file()


def last_attempt(result):
    """Optional independent capture. Never mix label evidence between frames."""
    import os
    from pathlib import Path
    import subprocess
    if result.get("matched") or result.get("reason")=="conflicting_label":
        return result
    root=Path(__file__).resolve().parents[2]
    if not any((root/"output"/"bottle_refs").glob("*.npz")):
        return result
    try:
        job=subprocess.run(["/bin/bash","-c","source /opt/tros/humble/setup.bash && exec .venv_vis/bin/python src/voice/xc_bottle.py match"],
                           cwd=root,env={k:v for k,v in os.environ.items() if k!="DEEPSEEK_API_KEY"},
                           capture_output=True,text=True,timeout=12,check=True)
        key=next((x.split("=",1)[1] for x in job.stdout.splitlines() if x.startswith("XC_BOTTLE=")),"")
        if key in CATALOG and key not in ("醋","酱油"):
            photo="XC_PHOTO_MATCH=1" in job.stdout.splitlines()
            metric=next((x for x in job.stdout.splitlines() if x.startswith("XC164_LABEL_SIMILARITY=")),"")
            if metric:
                print("[bottle]",metric,flush=True)
            return dict(result,matched=True,name_zh=key,name_en=CATALOG[key][0],condiment=key,
                        reason="separate_capture",source="photo" if photo else "reference",
                        confidence=0.,evidence=[],ocr_items=[])
    except (OSError,ValueError,subprocess.SubprocessError) as err:
        print("[bottle]",type(err).__name__,flush=True)
    return result
