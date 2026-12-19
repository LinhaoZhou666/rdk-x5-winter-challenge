"""Per-profile seasoning memory. One rating per dish per cooking session."""
import re
import unicodedata


def _profile(g):
    return getattr(g,"profile","default")


def key(g,dish):
    # Preserve the old owner's keys. Named profiles do not inherit them.
    who=_profile(g)
    return dish if who=="default" else "profile/"+who+"/"+dish


def describe(level,en):
    return (("清淡版，咸味调料减少百分之十","标准口味","稍重口版，咸味调料增加百分之十"),
            ("ten percent less salty seasoning","standard seasoning",
             "ten percent more salty seasoning"))[int(en)][level+1]


def identify(g,text,en):
    t=unicodedata.normalize("NFKC",text).strip("。，、.!！ ")
    if re.fullmatch(r"(?:小厨)?(?:现在是哪个用户|当前用户|我是谁|who am i|current profile)",t):
        return "Profile: "+_profile(g) if en else "当前口味档案是"+("默认用户" if _profile(g)=="default" else _profile(g))+"。"
    m=re.fullmatch(r"(?:小厨[ ,，]*)?(?:切换(?:到)?用户|换成用户|使用档案|switch (?:to )?profile)[:： ,，]*([\w一-鿿][\w 一-鿿-]{0,23})",t)
    if not m:
        return None
    if g.dish and g.step not in ("materials","feedback"):
        return "Finish this dish before changing profiles." if en else "这道菜还在做，出锅后再换用户吧。"
    name=m[1].casefold().strip()
    if name in ("默认用户","默认","default"):
        name="default"
    g.profile=name
    if g.dish and g.step in ("materials","feedback"):
        g.level=g.taste(g.dish)
    g.last=""
    g.last_rating=None
    g.pending_mass=None
    g.pending_step=None
    return ("Using profile "+name+"." if en else "已切换到"+("默认用户" if name=="default" else name)+"的口味档案。")


def feedback(g,t,en,session):
    has=lambda p: bool(re.search(p,t))
    global_pref=has("所有菜|每道菜|全部菜|所有的菜|all dishes|every dish")
    target="*" if global_pref else g.dish
    if not target:
        return None
    if has("不要记|别记|不用记|先不记|不想记|don.t save|do not save"):
        return "I will leave your preferences unchanged." if en else "这次不改口味记录。"
    if has("我的口味|记住了什么|口味偏好是什么|记得.*口味|what.*preference"):
        return ("Your saved seasoning is "+describe(g.taste(target),True)+"." if en
                else "当前保存的是"+describe(g.taste(target),False)+"。")
    if has("吗|假设|要是|如果|假如|会不会|怎么补救|怎么办|怎么调|是不是|[?？]|what if|how (can|do)|should i"):
        return None
    if has("恢复默认|恢复原味|忘掉口味|清除口味|取消偏好|reset (?:my )?(?:taste|preference)|normal seasoning"):
        g.set_taste(target,None)
        g.level=g.taste(g.dish)
        g.last_rating=None
        return "Preference cleared." if en else "这条口味偏好已清除。"
    # Negative statements alone are not new preferences.
    t=re.sub(r"不是(?:太|有点|很)?[咸淡]了?[，, ]*(?:而)?是", "", t)
    if re.search(r"不[是太很]*[咸淡]|别放盐|不要.*[咸淡]|别再|不想|不用.*[咸淡]|not (?:too )?(?:salty(?! enough)|bland)|no change",t):
        return "I will keep your preference." if en else "好，口味记录保持不变。"
    if re.search(r"不太咸|不太淡|不想改|不用改|别改|不要改|不用调整|别调整|不调整|不用减|不用加",t):
        return "Keeping your preference." if en else "好，保持原来的口味。"
    lighter=bool(re.search(r"淡一?点|淡些|淡一点儿|少放.*(?:盐|生抽|酱油)|少盐|减盐|少点盐|清淡|less salt|lighter next|less soy",t))
    stronger=bool(re.search(r"咸一?点|重一?点|咸些|多放.*(?:盐|生抽|酱油)|多点盐|多加.*盐|加点盐|more salt|saltier|more soy",t))
    too_salty=bool(re.search(r"(?:太|有一?点点?儿?|偏|稍微|有些|好|比较)咸|咸[了啦]|盐放多了|齁咸|咸味太重|too salty|bit salty|over.?salted",t))
    too_plain=bool(re.search(r"(?:太|有一?点点?儿?|偏|稍微|有些|好|比较)淡|淡[了啦]|没什么味|没味道|不够咸|盐放少了|咸味不够|口味偏轻|bland|under.?seasoned|not salty enough",t))
    # A wish for next time takes priority over an observation.
    if re.search("下次|以后|next time",t):
        wish=re.split("下次|以后|next time",t)[-1]
        if re.search("淡|少盐|少放|less salt|lighter",wish):
            lighter,stronger=True,False
        elif re.search("咸|重口|多放|more salt|saltier",wish):
            lighter,stronger=False,True
    if not has("下次|以后|想要|我想|希望|more salt|less salt|next time|i prefer"):
        if too_plain and not too_salty:
            lighter=False
        if too_salty and not too_plain:
            stronger=False
    if lighter and stronger or (not (lighter or stronger) and too_plain and too_salty):
        return "Would you like more or less salt next time?" if en else "下次想稍微咸一点，还是淡一点？"
    delta=(-1 if lighter else 1 if stronger else -1 if too_salty else 1 if too_plain else 0)
    if not delta:
        if g.step=="feedback" and re.search("好吃|不错|挺好的|味道很好|tastes good|delicious",t):
            return "Glad you liked it. I will keep the seasoning." if en else "喜欢就好，下次保持这个口味。"
        if g.step=="feedback" and re.search("刚刚好|咸淡正好|正合适|就这样|just right|perfect",t):
            g.set_taste(target,g.level)
            g.next_dish=True
            return "Saved this seasoning for next time." if en else "记下了，下次保持这个咸淡。"
        return None
    if not (g.step=="feedback" or has("下次|以后|这次|今后|今天|记住|我喜欢|所有菜|next time|today|this time|remember|i prefer")):
        return None
    base=g.taste("*") if global_pref else g.level
    proposed=max(-1,min(1,base+delta))
    if has("只限这次|仅这次|就这次|只要这次|just this time|only today") or (
        g.step!="feedback" and has("这次想|这次要|今天|这次做|this time|today") and not has("下次|以后|next time")):
        g.level=proposed
        return "Only this time. Your saved preference is unchanged." if en else "只调整这一次，不改下次的口味。"
    rating=(_profile(g),target,delta)
    if getattr(g,"last_rating",None)==rating:
        return "I already saved that. No extra change." if en else "刚才记过了，不会重复加减。"
    g.set_taste(target,proposed)
    g.last_rating=rating
    g.next_dish=True
    if _profile(g)=="default":
        session.record_feedback(t)
    if g.step=="materials" and not has("下次|以后|next time"):
        g.level=proposed
    who="所有菜的默认值" if global_pref else target
    if en:
        return "Saved for next time. I will use "+describe(proposed,True)+"."
    return "记下了，下次"+who+"用"+describe(proposed,False)+"。"
