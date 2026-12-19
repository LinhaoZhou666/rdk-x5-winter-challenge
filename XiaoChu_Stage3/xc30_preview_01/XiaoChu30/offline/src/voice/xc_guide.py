"""Xiaochu v16. One owner (voice main loop), local SQLite storage, no network."""
import re
import math
import time
import sqlite3
from pathlib import Path
if __package__:
    from . import xc_taste, xc_labels, xc_progress, xc_open_dish
else:
    import xc_taste, xc_labels, xc_progress, xc_open_dish

DIG = dict(zip("零一二三四五六七八九两〇", [0,1,2,3,4,5,6,7,8,9,2,0]))
NUM = r"(?:\d+(?:\.\d+)?|[零〇一二两三四五六七八九十百千]+)"
def number(s):
    if re.fullmatch(r"\d+(?:\.\d+)?",s):
        return float(s)
    n=0
    v=0
    for ch in s:
        if ch in DIG:
            v=v*10+DIG[ch]
        else:
            n+=(v or 1)*{"十":10,"百":100,"千":1000}[ch]
            v=0
    return n+v

def norm(t):
    t=re.sub(r"(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff])","",t.lower().strip())
    t=re.sub("一个半小时|1个半小时","90分钟",t)
    t=re.sub(r"(\d+)[- ](minute|second|hour)",r"\1 \2",t)
    t=t.replace("’","'").replace("半个小时","30分钟").replace("半小时","30分钟")
    t=re.sub(r"\b(?:half an hour|half hour)\b","30 minutes",t)
    t=re.sub(r"\b(an?|one) (hour|minute|second)\b",r"1 \2",t)
    nums="zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
    words={k:i for i,k in enumerate(nums)}
    for j,k in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(),2):
        words[k]=j*10
    def english(m):
        v=total=0
        for w in re.split(r"[\s-]+",m.group().strip()):
            if w=="hundred":
                v=(v or 1)*100
            elif w=="thousand":
                total+=(v or 1)*1000
                v=0
            elif w in words:
                v+=words[w]
        return str(total+v)
    pat=r"(?:hundred|thousand|"+'|'.join(words)+r")"
    return re.sub(r"\b"+pat+r"(?:[\s-]+(?:and )?"+pat+r")*\b(?=\s*(?:grams?\b|g\b|kg\b|minutes?\b|hours?\b|seconds?\b|mins?\b|secs?\b))",english,t)

def duration(t):
    t=re.sub("("+NUM+r")个?小时半",r"\1小时30分钟",t)
    t=re.sub("("+NUM+r")分半",r"\1分钟30秒",t)
    parts=re.findall("("+NUM+r")\s*(个小时|小时|钟头|分钟|分(?=\d|钟|$)|秒钟?|hours?|hrs?|minutes?|mins?|seconds?|secs?)",t)
    return sum(round(number(n)*(3600 if re.match("个?小时|钟头|h",u) else 60 if re.match("分|m",u) else 1)) for n,u in parts)

def span(seconds,en):
    m,s=divmod(max(0,math.ceil(seconds)),60)
    if en:
        return ' '.join(str(v)+' '+u+('s' if v!=1 else '') for v,u in [(m,'minute'),(s,'second')] if v) or '0 seconds'
    return (str(m)+'分钟' if m else '')+(str(s)+'秒' if s or not m else '')

def say(en,zh,eng):
    return eng if en else zh

class Kitchen:
    def __init__(self,path,clock=time.time):
        self.now=clock
        if str(path)!=':memory:':
            Path(path).parent.mkdir(parents=True,exist_ok=True)
        self.db=sqlite3.connect(str(path),timeout=4)
        self.db.row_factory=sqlite3.Row
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS timers (
          name TEXT PRIMARY KEY, due REAL, paused REAL, duration INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS taste (
          dish TEXT PRIMARY KEY, level INTEGER NOT NULL, updated REAL NOT NULL);
        """)
        self.offer=None

    def close(self):
        self.db.close()

    def due(self,en=False):
        rows=self.db.execute('SELECT name,due FROM timers WHERE due<=? ORDER BY due',(self.now(),)).fetchall()
        names=[self.label(r[0],en) for r in rows]
        return ([(r[0],r[1]) for r in rows],
            say(en,'、'.join(names)+'时间到了，请检查一下。','Time is up for '+', '.join(names)+'. Please check now.') if rows else '')

    def ack(self,keys):
        with self.db:
            self.db.executemany("DELETE FROM timers WHERE name=? AND due=?",keys)

    def label(self,k,en):
        return {'stew':('炖菜','the stew'),'marinade':('腌肉','the marinade'),
                'rice':('煮饭','the rice'),'steam':('蒸菜','steaming'),
                'general':('计时','the timer')}[k][int(en)]

    def timer(self,t,en=False):
        t=norm(t)
        has=lambda p: bool(re.search(p,t))
        key=next((k for p,k in [('炖|焖|stew|simmer|brais','stew'),('腌|marinat','marinade'),
                  ('煮饭|煮米|cook rice','rice'),('蒸|steam','steam')] if has(p)),None)
        try:
            seconds=duration(t)
        except (ValueError,OverflowError):
            return say(en,'请再说一次时长。','Please repeat the duration.')
        explicit=has('计时|倒计|定时|提醒|闹钟|timer|remind|countdown')
        status=has('还剩|还要多久|还有多久|计时状态|how (?:much )?(?:time|long).*(?:left|remain)|time left|timers$')
        adjust=bool(seconds) and has('延长|再加|增加|加时|推迟|减少|减去|缩短|提前|加上|add |extend|shorten|subtract|take off')
        pause=has('暂停|pause')
        resume=has('恢复计时|继续计时|继续炖|恢复炖|接着计时|resume|unpause')
        cancel=has('取消|停止计时|结束计时|关掉计时|删除计时|cancel|stop (?:the |my )?.*timer')
        rows=self.db.execute("SELECT * FROM timers ORDER BY name").fetchall()
        now=self.now()
        if self.offer and self.offer[2]<now:
            self.offer=None
        if has('不要计时|不用计时|别计时|先别开始炖|先不计时|暂时不计时|不需要计时|不要开始计时|don.t start|do not start|not yet'):
            self.offer=None
            return say(en,'好，先不开新计时。','I will not start a new timer.') if explicit or key else None
        if has('还没开始|先不要开始|别开始|不开始|暂不开始|不要启动|never start'):
            self.offer=None
            return say(en,'先不开始新的计时。','No new timer started.') if explicit or (key and seconds) else None
        if has('要不要|吗$|吗[？?]|多久合适|应该.*多久|要炖多久|怎么炖|炖多长|how long should|can i|可以吗|行不行') and not explicit:
            return None
        confirm=self.offer and has(r'^(?:好了?|开始吧|可以|确认|嗯|yes|start|go ahead)[。.!！ ]*$|开始炖|已经炖|开始计时|start the timer|start simmering')
        if confirm and not seconds and (key is None or key==self.offer[0]) and not (cancel or pause or resume or status):
            key,seconds,_=self.offer
            explicit=True
        if not seconds and self.offer and (cancel or has('不用了|先不要|no thanks')):
            self.offer=None
            if not rows:
                return say(en,'好，先不计时。','No timer started.')
        control=adjust or pause or resume or cancel
        if not (explicit or (rows and (status or (control and (seconds or key or has('计时|timer|全部|所有|^暂停$|^resume$|^pause$'))))) or (key and seconds)):
            return None
        rows_for=[r for r in rows if key is None or r['name']==key]
        label=lambda k:self.label(k,en)
        def pick(zh,en_text):
            return say(en,zh,en_text)
        def describe(r):
            left=r['paused'] if r['due'] is None else r['due']-now
            return label(r['name'])+pick('已暂停，还剩' if r['due'] is None else '还剩',
                ' paused, ' if r['due'] is None else ' has ')+span(left,en)+pick('。',' left.')
        if has("不要取消|别取消|不要暂停|don't cancel|do not cancel"):
            return pick('保持原计时。','Timers unchanged.')
        if cancel or pause or resume or adjust:
            if not rows_for:
                if cancel:
                    self.offer=None
                return pick('没有对应的计时。','No matching timer.')
            if len(rows_for)>1 and not (cancel and has('所有|全部|all')):
                return pick('你要改哪个计时？请说名称。','Which timer do you mean?')
            r=rows_for[0]
            key=r['name']
            left=r['paused'] if r['due'] is None else r['due']-now
            with self.db:
                if cancel:
                    self.db.executemany('DELETE FROM timers WHERE name=?',[(x['name'],) for x in rows_for])
                    self.offer=None
                    return pick('已取消指定计时。','Timer canceled.')
                if resume or pause:
                    self.db.execute('UPDATE timers SET due=?,paused=? WHERE name=?',
                        (now+left,None,key) if resume else (None,left,key))
                    return pick('计时已'+('继续' if resume else '暂停')+'，还剩'+span(left,en)+'。',
                        ('Resumed. ' if resume else 'Paused. ')+span(left,en)+' left.')
                if not seconds:
                    return pick('要调整几分钟？','How many minutes should I change it by?')
                left+=seconds*(-1 if has('减少|减去|缩短|提前|shorten|subtract|take off') else 1)
                if left<=0:
                    return pick('调整后会少于一秒，请确认是否取消。','That would end the timer. Do you want to cancel it?')
                self.db.execute('UPDATE timers SET due=?,paused=? WHERE name=?',
                    (None,left,key) if r['due'] is None else (now+left,None,key))
                return pick('已调整，剩余'+span(left,en)+'。','Updated. '+span(left,en)+' left.')
        if status:
            return ' '.join(map(describe,rows_for)) or pick('没有对应的计时。','No matching timer.')
        if not seconds or seconds>86400:
            return pick('请说计时长度，例如计时三十分钟。','Tell me the duration, for example thirty minutes.')
        key=key or 'general'
        if not explicit and not has('开始|已[经]?|现在|炖上|腌上|start|now|just put'):
            self.offer=(key,seconds,now+180)
            return pick('需要我从现在开始计时'+span(seconds,en)+'吗？','Start a timer for '+span(seconds,en)+' now?')
        if any(r['name']==key for r in rows) and not has('重设|重新计时|重新开始|restart|reset'):
            return pick('这个计时已存在。要重设请说重新计时和时长。','That timer exists. Say reset with a duration to replace it.')
        self.offer=None
        with self.db:
            self.db.execute('INSERT OR REPLACE INTO timers VALUES(?,?,NULL,?)',(key,now+seconds,seconds))
        return pick((label(key) if key!='general' else '')+'计时已开始，'+span(seconds,en)+'后提醒你。','Timer started for '+span(seconds,en)+'. I will remind you.')

    def taste(self,dish):
        for item in (dish,'*'):
            d=xc_taste.key(self,item)
            r=self.db.execute('SELECT level FROM taste WHERE dish=?',(d,)).fetchone()
            if r:
                return r[0]
        return 0

    def set_taste(self,dish,level):
        dish=xc_taste.key(self,dish)
        with self.db:
            if level is None:
                self.db.execute('DELETE FROM taste WHERE dish=?',(dish,))
            else:
                self.db.execute('INSERT OR REPLACE INTO taste VALUES(?,?,?)',(dish,level,self.now()))

try:
    from .recipe import scale_recipe
    from .cooking_session import Stage, Dish
except ImportError:
    from recipe import scale_recipe
    from cooking_session import Stage, Dish

PP="青椒肉丝"
DISHES={PP:r'青椒炒?肉丝|(?:stir.?fried )?(?:shredded )?pork (?:with|and) green (?:bell )?peppers?|green pepper pork',
        '鱼香肉丝':'鱼香肉丝|fish.fragrant pork',
        '西红柿炒鸡蛋':'番茄炒(?:鸡)?蛋|西红柿炒(?:鸡)?蛋|tomato and eggs?',
        '土豆炖牛肉':'土豆[烧炖]牛[腩肉]|牛[腩肉]炖土豆|beef stew with potatoes|beef and potato stew'}
ENG={'猪里脊':'pork','青椒':'green pepper','姜':'ginger','蒜':'garlic','淀粉':'starch','料酒':'cooking wine',
     '生抽':'light soy sauce','老抽':'dark soy sauce','食用油':'cooking oil','水':'water','白糖':'sugar',
     '牛腩':'beef','土豆':'potatoes','鸡蛋':'eggs','西红柿':'tomatoes','胡萝卜':'carrots','盐':'salt','清水':'water',
     '香醋':'black vinegar','洋葱':'onion','冰糖':'rock sugar','八角':'star anise','香叶':'bay leaf',
     '水发黑木耳':'wood ear mushrooms','冬笋':'bamboo shoots','姜末':'minced ginger','蒜末':'minced garlic',
     '葱花':'spring onion','剁碎的泡椒或豆瓣酱':'pickled chilies or bean paste','香油':'sesame oil'}
MAIN={'猪里脊':r'猪里脊肉?|猪肉丝?|里脊肉?|肉丝|瘦肉|pork(?: tenderloin)?','牛腩':'牛腩|牛肉|beef','鸡蛋':'鸡蛋|eggs?'}
def fmt(n):
    return ('%.1f'%n).rstrip('0').rstrip('.')

def grams(t,main,waiting):
    pattern=MAIN.get(main,re.escape(main))
    units=r'(公斤|千克|克|斤|kg\b|grams?\b|g\b)'
    val='('+NUM+r')\s*'+units
    target='(?:'+pattern+')'
    hits=[]
    for p in (val+r'\s*(?:的|of )?\s*'+target,target+r'\s*(?:一共|大概|现在|净重|是|有|改成|改为|换成|改到|改了|重量|重|用|为|weighs?|is|about|\s){0,5}'+val):
        for m in re.finditer(p,t):
            hits.append((m.start(),m.group(1),m.group(2)))
    if not hits and waiting:
        m=re.fullmatch(r'(?:好[的啊]?|实际|现在|我有|一共|改成|改为|用|按|是|算|i have |make it |use |\s)*'+val+r'[。！. ]*(?:吧|来算|来计算|算)?',t)
        if m:
            hits.append((0,m.group(1),m.group(2)))
    if not hits or re.search('如果|假如|假设|要是|what if|instead of|够吗|行吗|是不是|对吗',t):
        return None
    _,n,u=sorted(hits)[-1]
    return round(number(n)*({'公斤':1000,'千克':1000,'斤':500,'kg':1000}.get(u,1)),1)

class Guide(Kitchen):
    """The active dish is per conversation. Only timers and future preferences persist."""
    def __init__(self,path,clock=time.time):
        super().__init__(path,clock)
        self.reset()

    def reset(self):
        self.offer=None
        self.visual=None
        self.set_dish('')

    def set_dish(self,name):
        xc_open_dish.reset(self)
        self.visual_query=''
        self.last_rating=None
        self.pending_step=None
        self.awaiting_label=False
        self.visual_source="camera"
        self.pending_mass=None
        self.next_dish=False
        self.block=False
        self.dish=name
        self.weight=None
        self.level=self.taste(name) if name else 0
        self.step='materials'
        self.done=set()
        self.focus='total'
        self.waiting=False
        self.last=''
        self.locked={}
        self.cook=0

    def sync(self,s):
        if not self.dish:
            return
        if self.open_explicit and not s.dishes:
            s.dishes=[Dish(name=self.dish)]
        s.ready_for_preparation=self.step!='materials'
        s.cooking_authorized=self.step=='cook'
        s.current_stage={'cook':Stage.COOKING,'feedback':Stage.FEEDBACK}.get(self.step,Stage.PREPARATION)
        s._assistant_asked_cooking=False
        s.current_step={'materials':None,'cut':1,'marinade':2,'sauce':3,'ready':4,'cook':self.cook+5,'feedback':None}[self.step]

    def feedback(self,t,en,s):
        return xc_taste.feedback(self,t,en,s)

    def portions(self,s):
        recipe=s.recipe_for(self.dish)
        if not recipe or not self.weight:
            return {}
        avoid=list(s.excluded_ingredients)+list(s.allergies)+list(s.disliked_ingredients)+list(s.missing_ingredients)
        scaled=scale_recipe(recipe,main_weight_g=self.weight,excluded=avoid)
        parts={}
        for x in scaled.items:
            k=x.item.name
            a=x.scaled_amount
            if self.level and k in ('盐','生抽','老抽'):
                a=round(a*(1+.1*self.level),1)
            parts.setdefault(x.stage,{})[k]=(a,x.item.unit)
        for stage,actual in self.locked.items():
            parts[stage]={k:v for k,v in actual.items() if k in parts.get(stage,{})}
        return parts

    def measure(self,s,en,scope='total',only=None):
        data=self.portions(s)
        if not self.weight:
            self.waiting=True
            main=s.recipe_for(self.dish).main_ingredients[0].name
            return say(en,'你有多少克'+main+'？我按实际重量算。','How many grams of '+ENG.get(main,'the main ingredient')+' do you have?')
        names={}
        for stage,part in data.items():
            if scope not in ('total',stage):
                continue
            for k,(a,u) in part.items():
                if only and k!=only:
                    continue
                names[k]=(round(names.get(k,(0,u))[0]+a,1),u)
        if not names:
            return say(en,'这份配方里没有这一项。','That item is not in this recipe.')
        def item(k,v):
            a,u=v
            return (fmt(a)+(' milliliters of ' if u=='ml' else ' grams of ')+ENG.get(k,'seasoning') if en
                    else k+fmt(a)+('毫升' if u=='ml' else '克'))
        amounts=(', ' if en else '，').join(item(k,v) for k,v in names.items())
        lead={'total':('全菜合计','Totals for the dish, '),'marinade':('腌料用','For the marinade, '),
              'sauce':('碗汁用','For the sauce, '),'cooking':('炒制用','For cooking, ')}[scope][int(en)]
        return lead+amounts+('.' if en else '。')

    def cue(self,en):
        return {'materials':('要动手时说“开始备菜”。','Say start prep when ready.'),
                'cut':('切好后说切好了。','Say done when you finish cutting.'),
                'marinade':('拌好后说腌上了。','Say marinating when ready.'),
                'sauce':('搅匀后说碗汁好了。','Say sauce ready once mixed.'),
                'ready':('准备好下锅时说“开始炒菜”。','Say start cooking when ready.'),
                'cook':('要继续就说下一步。','Say next to continue.'),
                'feedback':('这次味道怎么样？','How did it taste?')}[self.step][int(en)]

    def directive(self,en):
        return ('Use only grams and milliliters. Never use spoons, cups or unmeasured amounts. '
                'Reply briefly in the active language, with one relevant next cue. Never recite rules. '
                'Answer side questions without repeating completed steps. Never claim a timer was set. '
                'Only the local guide changes stages. '
                +('Materials only. No washing, cutting, marinating or cooking instructions. ' if self.step=='materials' else '')
                +('No heat instructions. ' if self.step!='cook' else '')
                +('Confirmed main ingredient: '+self.open_main[0]+'. Keep the current dish and amount. ' if self.open_main else '')
                +'Dish '+self.dish+', step '+self.step+', main weight '+str(self.weight)+' g, done '+str(sorted(self.done))
                +(', use 10 percent less salt and soy sauce.' if self.level<0 else
                   ', use 10 percent more salt and soy sauce.' if self.level>0 else '.'))

    def turn(self,raw,en,s,interpreter=None):
        t=norm(raw)
        has=lambda p: bool(re.search(p,t))
        pick=lambda a,b:say(en,a,b)
        facts={}
        self.facts=facts
        visual,self.visual=self.visual,None
        waiting_label,self.awaiting_label=self.awaiting_label,False
        if visual:
            source,self.visual_source=self.visual_source,'camera'
            query,self.visual_query=self.visual_query or raw,''
            return xc_labels.reply(self,s,visual,en,source,query) or None
        if waiting_label:
            name=xc_labels.named(t)
            if name:
                return xc_labels.reply(self,s,name,en,'voice')
        timer=self.timer(t,en)
        if timer is not None:
            return timer
        result=xc_taste.identify(self,t,en) or xc_labels.compare(t,en)
        if result:
            return result
        t,reply=xc_progress.resolve(self,t,en)
        if reply:
            return reply
        if self.step=='cook' and t=='出锅了':
            self.step='feedback'
            self.sync(s)
            return self.feedback(norm(raw),en,s) or self.cue(en)
        feedback=self.feedback(t,en,s)
        if feedback:
            return feedback
        found=next((k for k,p in DISHES.items() if has(p)),None)
        open_name=xc_open_dish.title(t) if not found else ""
        if open_name and not s.recipe_for(open_name):
            found=open_name
        selecting=found and (not self.dish or found!=self.dish or self.step=='feedback' or (self.next_dish and has('做|想吃|再来|make|cook')) or has('重新做|再做一次|新的一轮|start over|make it again'))
        if selecting and not has('不想做|不要做|不做|don.t want'):
            reuse=not self.dish and found in s.dish_names
            self.set_dish(found)
            self.open_explicit=bool(open_name and found==open_name)
            s.dishes=[Dish(name=found)]
            s.prep=None
            if not reuse:
                s.ingredient_weights.clear()
            self.sync(s)
            facts['dish_added']=found
        if not self.dish and s.dish_names:
            self.set_dish(s.dish_names[-1])
        if not self.dish:
            return None
        if not found and has('换成做|改做|换一道|不做这|换个菜|switch dish|change the dish'):
            self.reset()
            s.dishes=[]
            s.ingredient_weights.clear()
            s.prep=None
            s.ready_for_preparation=False
            s.cooking_authorized=False
            s.current_stage=Stage.IDLE
            return pick('好，换成哪道菜？','What would you like to cook instead?')
        if has('过敏|不吃|不喜欢|忌口|不能吃|不放|不要放|allerg|avoid |without '):
            s.ingest(raw)
            self.sync(s)
            if self.dish==PP:
                self.block=True
            return pick('先暂停固定配方，请确认替代食材后再继续。','The preset is paused. Please check the ingredients before continuing.')
        if getattr(self,'block',False):
            return pick('当前配方已暂停，请重新选一道合适的菜。','Please choose a suitable recipe before continuing.')
        rec=s.recipe_for(self.dish)
        if not rec and self.open_explicit:
            answer=xc_open_dish.turn(self,t,en,s,interpreter,selecting,grams,NUM,fmt)
            if answer is not None:
                return answer
        newweight=None
        if rec and not re.search(r'改成|改为|称了|我有|我现在有|\d+\s*(?:克|公斤|斤|g\b|grams?\b)|i have|i weighed',t):
            portion_reply=xc_labels.amounts(self,s,t,en)
            if portion_reply:
                return portion_reply
        if rec:
            main=rec.main_ingredients[0].name
            newweight=grams(t,main,self.waiting or has('改为|改成|按|实际|make it'))
            if interpreter is not None:
                meaning = interpreter.interpret(t, en, self, rec, s, newweight)
                if meaning.response:
                    return meaning.response
                newweight = meaning.weight
            if newweight is not None:
                if not 0<newweight<=5000:
                    return pick('重量没有更新，请再报一次主料的克数。','Please repeat the weight in grams.')
                s._commit_weight(main,newweight,facts)
                self.weight=s._main_weight_for(rec) or newweight
                self.waiting=False
            if self.weight is None:
                for k,v in s.ingredient_weights.items():
                    if s._canon_for_match(k)==s._canon_for_match(main) and v.get('grams'):
                        self.weight=v['grams']
                        break
        side=xc_progress.side_question(self,t,en)
        if side:
            return side
        denied=has(r'不要|不能|别|暂不|先不|还不|不想|还没|还未|没准备|等会|等等|先等等|可以.*吗|是否|要不要|吗[？?。 ]*$|[?？]|not yet|don.t|do not|should (?:i|we)|can (?:i|we)|how (?:to|do)|怎么开始|什么时候|如何开始')
        prep=has(r'^(?:小厨)?备菜[了吧。！ ]*$|开始备菜|开始准备食材|start (?:the )?prep(?:aration|ping|aring)?\b|begin prep\b')
        fire=has(r'开始炒菜|确认开火|现在开火|开始下锅|开始烹饪|^开火[了吧。！]*$|start cooking|start stir.frying|turn on the heat')
        if prep and not denied and self.step=='materials':
            self.step='cut'
        if fire and not denied and self.step in ('ready','cut','marinade','sauce'):
            if self.dish==PP and self.step!='ready':
                return pick('先完成当前这步。','Finish this step first. ')+self.cue(en)
            self.step='cook'
        if self.step=='cook' and not denied and has('^(?:做好了|炒好了|结束做菜|finished cooking|dish is done)[。.! ]*$'):
            self.step='feedback'
            self.sync(s)
            return self.cue(en)
        self.sync(s)
        if not rec:
            return None
        total=has(r'配菜|完整配方|配料表|所有调料|全部|总量|一共|总共|食材用量|调料的?用量|full recipe|how much .*total|total|ingredients do i need')
        amount=has(r'多少|用量|克数|毫升|几克|几勺|勺|比例|按重量|算一下|how much|how many grams|quantit|spoon|measurements')
        sauce=has(r'碗汁|料汁|调味汁|调汁|芡汁|sauce mix|stir.fry sauce|mix the sauce|bowl sauce')
        marinade=has(r'腌料|腌制|怎么腌|腌肉|腌一下|marinade|how to marinate')
        repeat=has('再重复一遍|再说一遍|没听清|重复一下|再来一遍|repeat|say that again')
        def give(scope,item=None):
            self.focus=scope
            msg=self.measure(s,en,scope,item)
            if not self.weight:
                return msg
            return msg+' '+self.cue(en)
        if self.step=='materials':
            if self.level>0 and selecting:
                intro=pick('按你保存的口味，这次咸味调料加百分之十。','Using ten percent more salty seasoning. ')
            elif self.level<0 and selecting:
                intro=pick('记得你上次说偏咸，这次按清淡版来。','I will use less salty seasoning this time. ')
            else:
                intro=''
            if total or amount or marinade or sauce or (repeat and self.weight):
                return intro+give('sauce' if sauce else 'marinade' if marinade else 'total')
            if not self.weight:
                self.waiting=True
                return intro+pick('这道菜需要'+ '、'.join(x.name for x in rec.main_ingredients)+'。','For this dish we need '+ ' and '.join(ENG[x.name] for x in rec.main_ingredients)+'. ')+self.measure(s,en)
            if newweight is not None:
                return intro+give('total')
            return intro+pick('材料确认好了。','Ingredients noted. ')+self.cue(en)
        if self.dish=='土豆炖牛肉' and self.step=='cook' and has('炖多久|炖多长|how long') and not has('还剩|还有'):
            self.offer=('stew',2400,self.now()+180)
            return pick('可以先炖40分钟再检查。开始炖时说开始计时。','Check the stew after 40 minutes. Say start the timer when ready.')
        if self.dish!=PP:
            if amount or total:
                return give('sauce' if sauce else 'marinade' if marinade else 'total')
            return None
        if self.step=='feedback':
            return pick('这次偏咸、偏淡，还是刚刚好？','Too salty, too bland, or just right?')
        if not self.weight:
            return self.measure(s,en)
        if any((s.allergies,s.excluded_ingredients,s.disliked_ingredients,s.missing_ingredients)):
            return pick('已记录食材限制，先核对可用食材再继续。','Please review the ingredient restrictions first.')
        previous=self.step
        if self.step=='cut' and not denied and not has('没切|先不切|切好后|切完后|切好再|要切|怎么切|切好要|还没|没洗|没备|not yet|not cut|切好了吗|切好了没|是不是'):
            cut=has(r'切好|切完|切成.{0,4}丝.*了|切了|sliced|cut up|finished cutting|chopped')
            meat=has('肉|里脊|pork|meat')
            pepper=has('青椒|辣椒|pepper')
            if cut and meat:
                self.done.add('pork')
            if cut and pepper:
                self.done.add('pepper')
            if has('都切好|全切好|都切完|both.*sliced|all cut|everything is sliced') or (cut and not meat and not pepper) or has(r'^done[.! ]*$'):
                self.done.update(('pork','pepper'))
            if {'pork','pepper'}<=self.done:
                self.step='marinade'
        if self.step in ('cut','marinade') and not denied and not has('腌好后|腌好了再|假如|如果|还没|没有|没腌|腌好了吗|not yet') and has(r'腌上|腌好|腌完|开始腌了|已经腌|抓匀了|肉.*拌匀了|marinating|marinated|marinade is in'):
            self.locked['marinade']=self.portions(s).get('marinade',{})
            self.done.add('marinade')
            self.step='sauce'
        if self.step=='sauce' and not denied and not has('调好后|如果|假如|还没|没有|没调|好了吗|not yet') and has(r'(碗汁|料汁|调味汁|汁).{0,6}(好了|好啦|调好|拌好|搅匀)|调好了|搅匀了|sauce (?:is )?(?:done|ready|mixed)'):
            self.locked['sauce']=self.portions(s).get('sauce',{})
            self.done.add('sauce')
            self.step='ready'
        self.sync(s)
        if newweight is not None:
            return (pick('已完成的部分保留原配方。','Completed portions stay the same. ') if self.locked else '')+give(self.step if self.step in ('marinade','sauce') else 'total')
        if repeat and not (amount or sauce or marinade) and self.last and previous==self.step:
            return self.last
        if total and not (sauce or marinade):
            return give('total')
        if amount or ((sauce or marinade) and self.step==previous and not denied):
            scope='sauce' if sauce else 'marinade' if marinade else self.step if self.step in ('marinade','sauce') else self.focus
            if has('不.*勺|别.*勺|克数|换成克|spoon') and not (sauce or marinade):
                scope=self.focus
            k=next((k for k in ('生抽','料酒','淀粉','白糖','青椒','食用油') if k in t or ENG[k] in t),None)
            if k in ('青椒','食用油'):
                scope='total'
            return give(scope,k)
        if has('为什么|怎么区分|区别|用什么代替|能代替|可以换|是什么|有什么用|why |difference|substitute|what is ') and not (amount or total):
            return None
        if self.step=='cook':
            if not denied and not fire and has('下一步|然后呢|继续|已下锅|next|continue'):
                self.cook=min(2,self.cook+1)
            self.sync(s)
            return [
                pick('锅热后加'+self.measure(s,en,'cooking').replace('炒制用','')+'下肉丝炒散，接着说下一步。',
                     'Heat the pan. '+self.measure(s,en,'cooking')+' Stir fry the pork, then say next.'),
                pick('加入青椒翻炒，姜蒜可以按口味加入。要继续就说下一步。',
                     'Stir fry the peppers with the pork. Say next to continue.'),
                pick('把碗汁重新搅匀，倒进锅里翻炒，等肉熟透再出锅。装盘后说出锅了。',
                     'Stir the sauce again and add it. Cook the pork through. Say dish is done once plated.')][self.cook]
        if self.step=='cut':
            if 'pork' in self.done:
                return pick('肉丝备好了。青椒洗净去籽切丝，切好后说青椒切好了。',
                            'Slice the green pepper. Say pepper sliced when done.')
            if 'pepper' in self.done:
                return pick('青椒备好了。把猪肉切成细丝，切好后说肉切好了。',
                            'Slice the pork into strips. Say pork sliced when done.')
            return pick('先把青椒洗净去籽切丝，再把猪肉切成细丝。两样都切好后说都切好了。',
                        'Wash, seed and slice the pepper, then slice the pork. Say all cut when ready.')
        if self.step=='marinade' and has('腌多久|腌多长|多长时间|how long'):
            self.offer=('marinade',600,self.now()+180)
            return pick('先腌10分钟，需要提醒就说开始计时。','Marinate for 10 minutes. Say start the timer for a reminder.')
        if self.step=='marinade':
            self.focus='marinade'
            return self.measure(s,en,'marinade')+pick('和肉丝抓匀，拌好说腌上了。',
                                                      ' Mix with the pork, then say marinating.')
        if self.step=='sauce':
            self.focus='sauce'
            return self.measure(s,en,'sauce')+pick('放进同一个碗里搅匀，调好后说碗汁好了。',
                                                   ' Mix in a bowl, then say sauce ready.')
        return self.cue(en)
