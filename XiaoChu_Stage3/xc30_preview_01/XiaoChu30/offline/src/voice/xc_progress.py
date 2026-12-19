"""Interpret completion in the current step. Never authorize heat by inference."""
import re

BLOCK=re.compile(r'没|未|不急|先不|别|等会|不要|等我|如果|假如|是不是|要是|能否|是否|可以|还要|要不要|怎么|什么时候|吗|呢|[?？]|\b(?:not|never|should|when|how|can i|is it)\b')
PLATED=re.compile(r'(?:出锅|出鍋|盛出来|装好盘|装盘|炒好|做好)(?:了|啦|拉|勒|咯|喽|啰|了啊|了呀|了吧|了哈)|\b(?:finished cooking|dish is done|i.m done cooking|it.s plated)\b')
SAUCE=re.compile(r'(?:碗|丸|晚|玩|料|芡|调味)(?:汁|芝|之|支|治|知|质|只)儿?.{0,8}(?:调好|拌好|做好|弄好|搅匀|调完|好)(?:了|啦|拉|勒|了啊|咯|喽|了呀)?|(?:调|拌|搅)(?:匀|好)[啦拉了勒咯喽]|(?:sauce|mixture) (?:is )?(?:done|ready|mixed)')
UNCLEAR=re.compile(r'^(?:小厨)?(?:嗯|呃|啊|额|好|那个|我|已经|都|就|这|现在|[ ，,])*(?:治|制|汁|芝|支|之|知|质)?儿?好[啦拉了勒咯喽呀啊]+[。！.! ]*$')


def resolve(g,t,en):
    pending,g.pending_step=g.pending_step,None
    if pending and g.step==pending[0] and g.now()<=pending[1]:
        if re.fullmatch(r'(?:嗯|嗯嗯|是|是的|对|对啊|没错|对的|确认|yes|correct|that.s right)[。！.! ]*',t):
            return pending[2],''
        if re.fullmatch(r'(?:还没|不是|不对|取消|no|not yet)[。！.! ]*',t):
            return t,('No change. ' if en else '好，先留在这一步。')+g.cue(en)
    if g.step not in ('cook','sauce'):
        return t,''
    if BLOCK.search(t) or re.search('不(?:能|要|是|算|敢|用)?(?:出锅|炒好|调好|装盘)|差点|好像|快要|准备出锅|出了锅再|之后|出锅了再|好了再',t):
        if (PLATED.search(t) or SAUCE.search(t)) and not re.search(r'用量|几克|毫升|多少|调汁用',t):
            return t,('I will stay on this step. '+g.cue(en) if en else '我先留在这一步。'+g.cue(en))
        return t,''
    if g.step=='cook' and PLATED.search(t) and not re.search(r'准备好|可以出|等.*出锅|什么时候|想问|要出锅|快出锅|差不多|要不要|吗|该出锅|能出锅|还没',t):
        return '出锅了',''
    if g.step=='sauce':
        if SAUCE.search(t) and not re.search(r'好后|好再|要调好|怎么|还差|才算|需要|会不会|提前|以后',t):
            return '碗汁好了',''
        if UNCLEAR.fullmatch(t):
            g.pending_step=(g.step,g.now()+90,"碗汁好了")
            return t,('Do you mean the sauce is ready?' if en else '你是说碗汁已经调好了吗？')
    return t,''


def side_question(g,t,en):
    # If the semantic service has no usable explanation, keep questions read-only.
    if g.step=='cook' and re.search(r'锅.*热|热.*锅|几成热|火候|油温|油.*热|how hot|pan.*hot|oil.*hot',t):
        return ('Look for oil that flows easily and just begins to shimmer. No need to wait for smoke. ' if en
                else '看油的状态，油容易流动、表面微微起波纹就可以了，不用等到冒烟。')+g.cue(en)
    if g.step in ('cut','marinade','sauce','cook') and re.search(r'多热|多细|多粗|算好|怎样判断|怎么算|几成|如何判断|什么样才|how do i tell',t) and not re.search(r'用量|毫升|克数',t):
        return ('Which part would you like to check?' if en else '你想确认哪一步的状态？我先不往下走。')
    return ''
