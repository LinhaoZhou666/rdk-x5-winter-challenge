"""Optional local label templates. Run with the visual venv and an existing ROS camera."""
import os
from pathlib import Path
import sys
import time
import numpy as np
import cv2
from xc_labels import CATALOG, canonical

ROOT=Path(__file__).resolve().parents[2]/"output"/"bottle_refs"
cv2.setNumThreads(1)


def capture(wide=False):
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from rosidl_runtime_py.utilities import get_message
    rclpy.init(args=[])
    node=rclpy.create_node("xc_label_"+str(os.getpid()))
    topic="/image_combine_raw"
    try:
        until=time.monotonic()+7
        out=[]
        sub=None
        while time.monotonic()<until:
            if sub is None:
                types=dict(node.get_topic_names_and_types()).get(topic,[])
                if types:
                    sub=node.create_subscription(get_message(types[0]),topic,out.append,qos_profile_sensor_data)
            rclpy.spin_once(node,timeout_sec=.15)
            if out:
                m=out[-1]
                width=int(m.width)
                rows=int(m.height)
                stride=int(getattr(m,"step",width) or width)
                if width!=1280 or rows<1088 or stride<width:
                    raise ValueError("Unexpected frame dimensions")
                data=np.frombuffer(m.data,np.uint8)
                if stride>=3*width and data.size>=stride*1088:
                    top=data[:stride*1088].reshape(1088,stride)[:,:width*3].reshape(1088,width,3)
                    top=cv2.cvtColor(top,cv2.COLOR_BGR2GRAY)
                else:
                    top=data[:stride*1088].reshape(1088,stride)[:,:width]
                # Y plane, upper eye, same clockwise rotation as the tested camera.
                upright=cv2.rotate(top,cv2.ROTATE_90_CLOCKWISE)
                if wide:
                    return upright[140:1260,170:918].copy()
                return upright[420:1160,310:778].copy()
        raise RuntimeError("No compatible image on "+topic)
    finally:
        node.destroy_node()
        rclpy.shutdown()


def features(image):
    points,des=cv2.ORB_create(nfeatures=1300,fastThreshold=12).detectAndCompute(image,None)
    if des is None or len(points)<20:
        raise ValueError("Too few features. Center the label, move closer and avoid reflections.")
    return np.float32([p.pt for p in points]),des


def consistent(ref,sample,moving=False):
    a,d=ref
    b,e=sample
    matches=cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d,e,k=2)
    good={}
    for pair in matches:
        if len(pair)!=2:
            continue
        m,n=pair
        if m.distance>54 or m.distance>=.74*n.distance:
            continue
        dx,dy=b[m.trainIdx]-a[m.queryIdx]
        # Registration requires moving the bottle to the right in the image.
        # Either sign works with a mirrored camera. Suppress fixed background.
        if moving and not (16<abs(dx)<185 and abs(dy)<65):
            continue
        if m.trainIdx not in good or m.distance<good[m.trainIdx].distance:
            good[m.trainIdx]=m
    if len(good)<12:
        return []
    i=np.int32([m.queryIdx for m in good.values()])
    j=np.int32([m.trainIdx for m in good.values()])
    mat,mask=cv2.estimateAffinePartial2D(a[i],b[j],method=cv2.RANSAC,ransacReprojThreshold=3.0)
    if mat is None or not .55<=np.linalg.norm(mat[0,:2])<=1.9:
        return []
    idx=i[mask.ravel()!=0]
    if len(idx)<12 or len(idx)<.50*len(i) or min(np.ptp(a[idx],axis=0))<35:
        return []
    return idx


def register(name):
    if name not in CATALOG or name in ('酱油','醋'):
        raise ValueError("Please use a specific label from the list.")
    input("只放一瓶，正标靠近镜头，居中略偏左，保持不动，按回车。")
    first=features(capture())
    input("保持摄像头和背景不动，瓶子水平平移约两厘米，标签仍在中央，按回车。")
    second=features(capture())
    idx=consistent(first,second,True)
    if len(idx)<24:
        raise ValueError("有效移动特征不足。请调整距离和光线，重新登记。旧模板未改。")
    ROOT.mkdir(exist_ok=True,parents=True)
    file=ROOT/(name+".npz")
    if file.exists() and input("已有同名记录，输入 YES 才替换。")!="YES":
        return
    temp=file.with_suffix(".tmp.npz")
    np.savez_compressed(temp,xy=first[0][idx],des=first[1][idx])
    os.replace(temp,file)
    print("REGISTERED",name,len(idx),"请移开瓶子测试空背景，再放回测试 match。")


def match(sample):
    scores=[]
    for f in ROOT.glob("*.npz"):
        if f.stem not in CATALOG:
            continue
        try:
            with np.load(f,allow_pickle=False) as z:
                count=len(consistent((z["xy"],z["des"]),sample))
            scores.append((count,f.stem))
        except (ValueError,OSError,KeyError,cv2.error):
            continue
    scores.sort(reverse=True)
    if not scores or scores[0][0]<12 or (len(scores)>1 and scores[0][0]<1.6*scores[1][0]):
        return ""
    return scores[0][1]


def selftest():
    im=np.random.default_rng(42).integers(0,256,(520,440),dtype=np.uint8)
    a=features(im)
    b=features(np.roll(im,38,axis=1))
    idx=consistent(a,b,True)
    assert len(idx)>=24 and not len(consistent(a,a,True))
    assert len(consistent((a[0][idx],a[1][idx]),b))>=12
    print("XC163_ORB_SYNTHETIC_OK")


if __name__=="__main__":
    if sys.argv[1:]==["selftest"]:
        selftest()
    elif sys.argv[1:]==["match"]:
        from xc_photo import inspect_frame
        frame=capture(wide=True)
        other=""
        if any(f.stem in CATALOG for f in ROOT.glob("*.npz")):
            try:
                other=match(features(frame[280:1020,140:608]))
            except ValueError:
                pass
        photo=inspect_frame(frame)
        if photo and other and other!="香醋":
            print("XC_BOTTLE=")
        elif photo:
            print("XC_PHOTO_MATCH=1")
            print("XC_BOTTLE=香醋")
        else:
            print("XC_BOTTLE="+other)
    elif len(sys.argv)==3 and sys.argv[1]=="register":
        register(canonical(sys.argv[2]))
    else:
        sys.exit("Use selftest | match | register <name>  "+", ".join(CATALOG))
