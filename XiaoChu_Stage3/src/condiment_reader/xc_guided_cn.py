"""XiaoChu guided mode only. HB runtime for both recognizers."""
from pathlib import Path
import collections, time, re, unicodedata, difflib
import xc_spice as spices
def near(t,w):
    return abs(len(t)-len(w))<=1 and difflib.SequenceMatcher(None,t,w).ratio()>=1-1/len(w)
def norm(t):
    return re.sub('[^A-Z]','',unicodedata.normalize('NFKD',t.upper()))
Window = spices.GermanClues

class Reader:
    def __init__(self):
        from hbm_runtime import HB_HBMRuntime
        d=Path(__file__).resolve().parents[2]/'models'/'xc_cn_v1'
        self.keys=['']+(d/'keys_candidate.txt').read_text(encoding='utf-8-sig').splitlines()+[' ']
        if len(self.keys)!=1024: raise ValueError('CN dictionary mismatch')
        self.model=HB_HBMRuntime(str(d/'probe_only.bin'))
        self.name,=self.model.model_names
        self.key,=self.model.input_names[self.name]
        if tuple(self.model.input_shapes[self.name][self.key])!=(1,3,48,320): raise ValueError('CN input')
    def read(self,im):
        import numpy as np, cv2
        h,w=im.shape[:2]
        width=min(320,max(1,round(w*48/h)))
        x=np.zeros((48,320,3),np.float32)
        x[:,:width]=cv2.resize(im,(width,48)).astype(np.float32)/127.5-1
        z,=self.model.run({self.key:np.ascontiguousarray(x.transpose(2,0,1)[None])})[self.name].values()
        z=z.squeeze()
        if z.shape==(1024,40): z=z.T
        if z.shape!=(40,1024) or not np.isfinite(z).all(): raise ValueError('CN output')
        ids=z.argmax(1)
        keep=[i for i,k in enumerate(ids) if k and (i==0 or k!=ids[i-1])]
        if not keep: return '',0.
        v=z[keep]
        prob=1/np.exp(v-v.max(1,keepdims=True)).sum(1)
        return ''.join(self.keys[ids[i]] for i in keep).strip(),float(prob.mean())
def identify(session,token,frame):
    a=session.assist
    if not hasattr(a,'xc_reader'):
        try: a.xc_reader=Reader()
        except Exception as exc:
            print('[CN unavailable]',repr(exc),flush=True)
            a.xc_reader=None
    if not hasattr(session,'xc_window'): session.xc_window=Window()
    t=time.monotonic()
    e=a.engine
    roi=a.crop_roi(frame)
    boxes=e.post_process(e.forward(e.pre_process(roi)),roi)
    det=time.monotonic()
    en,cn=[],[]
    import cv2, numpy as np
    boxes=sorted(boxes,key=lambda box:abs(cv2.contourArea(np.asarray(box,dtype=np.float32).reshape(-1,2))),reverse=True)
    for idx,b in enumerate(boxes):
        if session.gate[0]!=token or session._stop.is_set(): return {}
        im=e._crop_and_rotate(roi,b)
        if not im.size: continue
        txt,p=e._rec_one(im)
        if txt.strip() and p>=a.min_text_conf: en.append(dict(text=txt,confidence=float(p)))
        if a.xc_reader and idx<8:
            try: txt,p=a.xc_reader.read(im)
            except Exception as exc:
                print('[CN error]',repr(exc),flush=True)
                a.xc_reader=None
                continue
            if txt: cn.append(dict(text=txt,confidence=p))
    german=bool(token) and session.xc_window.vote(token,[r["text"] for r in en if r["confidence"]>=.55],time.monotonic())  # XC_LIVE_V3
    match=spices.decide(cn,en,german)
    k=match.get("condiment")
    if token: print('[guided]',token,'CN',[(r['text'],round(r['confidence'],2)) for r in cn],
          'EN',[r['text'] for r in en],'=>',k,flush=True)
    end=time.monotonic()
    return dict(match=match,ocr_items=cn+en,
                timing=dict(det_ms=1000*(det-t),rec_ms=1000*(end-det),total_ms=1000*(end-t),num_boxes=len(boxes),cn_loaded=a.xc_reader is not None))
