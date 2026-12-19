"""Local multi-scale label retrieval. The camera image is never saved or sent."""
import cv2
import numpy as np
from pathlib import Path
import os
import sys

cv2.setNumThreads(1)
REF=Path(__file__).resolve().parents[2]/"output"/"bottle_refs"/"xc164_aromatic.npz"
# Interior corners of the label in the user's upright 1080x1440 source.
# The bottom edge cuts off the ingredients, volume and all background.
CORNERS=np.float32([[430,314],[750,303],[768,909],[448,920]])
W,H=80,152


def normalized_label(photo):
    image=cv2.imread(str(photo),cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Cannot read the supplied JPEG.")
    h,w=image.shape[:2]
    if abs(w/h-.75)>.012 or w<480:
        raise ValueError("Use the original vertical full photo, not a cropped screenshot.")
    transform=cv2.getPerspectiveTransform(CORNERS*np.float32([w/1080,h/1440]),
                    np.float32([[0,0],[319,0],[319,607],[0,607]]))
    crop=cv2.warpPerspective(image,transform,(320,608))
    b,g,r=cv2.split(crop.astype(np.float32))
    red=(r>g*1.35)&(r>b*1.22)&(r>55)
    if red[5:110,75:245].mean()<.16 or red[150:490].mean()<.15 or red[515:].mean()>.2:
        raise ValueError("Wrong photograph or label position. No reference saved.")
    ref=cv2.resize(cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY),(W,H),interpolation=cv2.INTER_AREA)
    if np.std(ref[128:149])<12:
        raise ValueError("Missing product title.")
    return ref


def corr(x,y):
    a=x.astype(np.float32)-float(x.mean())
    b=y.astype(np.float32)-float(y.mean())
    return float((a*b).sum()/max(1.,np.linalg.norm(a)*np.linalg.norm(b)))


def smooth(x):
    return cv2.GaussianBlur(x,(5,5),.95)


def check(scene,template):
    """Propose by overall similarity, then verify the ring and product text separately."""
    rh,rw=scene.shape[:2]
    tmp=smooth(template)
    guesses=[]
    for width in (72,82,94,107,122,139,159,181,206,235,268,306,349,398,454,518):
        ratio=W/width
        sw,sh=round(rw*ratio),round(rh*ratio)
        if sw<W or sh<H:
            continue
        small=cv2.resize(scene,(sw,sh),interpolation=cv2.INTER_AREA if ratio<=1 else cv2.INTER_LINEAR)
        _,score,_,(x,y)=cv2.minMaxLoc(cv2.matchTemplate(smooth(small),tmp,cv2.TM_CCOEFF_NORMED))
        if score>.30:
            guesses.append((score,(x+W/2)/ratio,(y+H/2)/ratio,width))
    best=0.
    for score,cx,cy,width in sorted(guesses,reverse=True)[:3]:
        # A local search absorbs small camera roll and distance changes.
        for roll in (-8,-4,0,4,8):
            for zoom in (.95,1.,1.05):
                mat=cv2.getRotationMatrix2D((cx,cy),roll,W/(width*zoom))
                mat[:,2]+=[W/2+6-cx,H/2+7-cy]
                area=cv2.warpAffine(scene,mat,(W+12,H+14),flags=cv2.INTER_LINEAR)
                area=smooth(area)
                _,whole,_,(x,y)=cv2.minMaxLoc(cv2.matchTemplate(area,tmp,cv2.TM_CCOEFF_NORMED))
                if whole<.55:
                    continue
                ring=corr(area[y+32:y+121,x+4:x+76],tmp[32:121,4:76])
                logo=corr(area[y+4:y+29,x+18:x+62],tmp[4:29,18:62])
                # Require the actual name row. The brand or red zero alone is insufficient.
                title=area[y+125:y+152,x:x+W]
                # Remove horizontal brightness bands and reject flat rows.
                word_ref=tmp[129:149,4:76].astype(np.float32)
                title=title.astype(np.float32)
                title-=title.mean(axis=1,keepdims=True)
                word_ref-=word_ref.mean(axis=1,keepdims=True)
                if title[4:23,6:-6].std()<4:
                    continue
                word=cv2.minMaxLoc(cv2.matchTemplate(title,word_ref,cv2.TM_CCOEFF_NORMED))[1]
                if ring>=.56 and logo>=.28 and word>=.35:
                    best=max(best,.45*whole+.30*ring+.25*word)
    return best


def validate(ref):
    for w in (122,206):
        tile=cv2.resize(ref,(w,round(w*H/W)),interpolation=cv2.INTER_LINEAR)
        sample=np.full((640,460),132,np.uint8)
        sample[90:90+len(tile),100:100+w]=tile
        score=check(cv2.convertScaleAbs(sample,alpha=.88,beta=18),ref)
        if score<.60:
            raise ValueError("Positive control failed: "+str(score))
    if check(np.full((480,360),120,np.uint8),ref)>=.60:
        raise ValueError("Empty frame false match.")
    missing=ref.copy()
    missing[124:]=np.uint8(np.median(ref[:10]))
    # A missing title must not be enough, even with the same logo.
    silent=np.full((440,270),100,np.uint8)
    silent[50:50+H,70:70+W]=missing
    if check(silent,ref)>=.60:
        raise ValueError("Logo without title was accepted.")
    print("XC164_PHOTO_CONTROLS_OK")


def inspect_frame(scene):
    if not REF.is_file():
        return False
    with np.load(REF,allow_pickle=False) as data:
        ref=data['gray']
    if ref.shape!=(H,W) or ref.dtype!=np.uint8:
        return False
    score=check(scene,ref)
    print("XC164_LABEL_SIMILARITY=%.3f"%score)
    return score>=.60


if __name__=="__main__":
    if len(sys.argv)!=3 or sys.argv[1] not in ("check","enroll"):
        sys.exit("Use check or enroll followed by the path to the exact original photo.")
    ref=normalized_label(sys.argv[2])
    validate(ref)
    if sys.argv[1]=="enroll":
        REF.parent.mkdir(parents=True,exist_ok=True)
        if REF.exists():
            with np.load(REF,allow_pickle=False) as f:
                if not np.array_equal(f["gray"],ref):
                    sys.exit("Existing different photo template retained. No overwrite.")
        else:
            tmp=REF.with_suffix(".tmp.npz")
            np.savez_compressed(tmp,gray=ref)
            os.replace(tmp,REF)
        print("XC164_PHOTO_READY",REF)
