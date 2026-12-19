#!/usr/bin/env bash
# Xiaochu RDK X5 / C 1.0. Standalone launcher, install next to camera_service.sh.
set -e
cd -- "$(dirname -- "$0")"
exec /usr/bin/python3 -B - "$@" <<'XC_DEMO_PY'
import fcntl, json, os, signal, socket, subprocess, sys, tempfile, time
from pathlib import Path

ROOT = Path.cwd()
CAM = ROOT/'camera_service.sh'
VIS = ROOT/'tools/vision_service.sh'
SETUP = Path('/opt/tros/humble/setup.bash')
RUN = ROOT/'runtime'
SOCK = RUN/'vision.sock'
STATE = RUN/'xc_demo_c.json'
LOG = ROOT/'logs/xc_demo_camera.log'
BOOT = Path('/proc/sys/kernel/random/boot_id')
LAUNCH = 'mipi_cam_dual_channel.launch.py'
ROS = ['ros2','launch','mipi_cam',LAUNCH,'mipi_image_width:=1280','mipi_image_height:=1088']
ENV = dict(os.environ)
ENV.pop('DEEPSEEK_API_KEY',None)
ENV.pop('BASH_ENV',None)
ENV.pop('ENV',None)
ENV['PYTHONUNBUFFERED']='1'

def need(ok,msg):
    if not ok:
        raise RuntimeError(msg)

def check():
    for path in (CAM,VIS,SETUP,ROOT/'src/condiment_reader/vision_service.py',BOOT):
        need(path.is_file(),'Missing '+str(path))
    for path in (CAM,VIS):
        subprocess.run(['bash','-n',str(path)],check=True,env=ENV)
    prefix=subprocess.check_output(['bash','-c','source "$1" >/dev/null && ros2 pkg prefix mipi_cam','check',str(SETUP)],timeout=25,env=ENV,text=True).strip().splitlines()[-1]
    share=Path(prefix)/'share/mipi_cam'
    need((share/'launch'/LAUNCH).is_file() or any(share.rglob(LAUNCH)), 'Missing ROS launch file under '+str(share))
    print('CHECK_OK. Verify start/stop support in both project scripts before first use.')

def request(action,timeout=2):
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        s.connect(str(SOCK))
        s.sendall((json.dumps({'action':action})+'\n').encode())
        buf=b''
        while b'\n' not in buf:
            b=s.recv(8192)
            if not b:
                break
            buf+=b
            need(len(buf)<1024*1024,'Oversized vision response')
        obj=json.loads(buf.split(b'\n',1)[0].decode())
        need(isinstance(obj,dict),'Unexpected vision response')
        return obj

def ready():
    try:
        r=request('ping',1.5)
        return r.get('ok') is True and r.get('camera_ready') is True
    except (OSError,ValueError,RuntimeError):
        return False

def probe():
    need(ready(),'Vision ping failed or camera not ready')
    for i in [1,2]:
        r=request('identify',35)
        print('identify',i,{k:r.get(k) for k in ('ok','matched','name_zh','capture_age_ms','elapsed_ms','full_shape','error')})
        need(r.get('ok') is True,'identify failed')
        if r.get('full_shape'):
            need(r['full_shape'][:2]==[1088,1280],'Unexpected image shape')
        if i==1:
            time.sleep(1)
    print('PROBE_OK. An empty scene may return matched=False.')

def scan():
    d={k:[] for k in ('cam','codec','web','vis','launch','voice')}
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():
            continue
        try:
            a=(p/'cmdline').read_bytes().decode(errors='replace').strip('\x00').split('\x00')
            name=os.path.basename(a[0])
            comm=(p/'comm').read_text().strip()
        except (OSError,IndexError):
            continue
        pid=int(p.name)
        if name=='mipi_cam' or comm=='mipi_cam':
            d['cam'].append(pid)
        if name.startswith('hobot_codec') or comm.startswith('hobot_codec'):
            d['codec'].append(pid)
        if name in ('websocket','hobot_websocket') or comm in ('websocket','hobot_websocket'):
            d['web'].append(pid)
        if LAUNCH in a and 'launch' in a:
            d['launch'].append(pid)
        for k,fn in [('vis','vision_service.py'),('voice','voice_assistant.py')]:
            if any(os.path.basename(v)==fn for v in a[:5]):
                d[k].append(pid)
    return d

def kind(d):
    if not any(d[k] for k in ('cam','codec','web','vis','launch')):
        return 'OFF'
    if len(d['cam'])==len(d['vis'])==1 and len(d['launch'])<=1:
        if not d['codec'] and not d['web']:
            return 'C'
        if len(d['codec'])==len(d['web'])==1:
            return 'A'
    return 'PARTIAL'

def status():
    d=scan()
    k=kind(d)
    ok=ready()
    print('Mode:',k,'processes:',d,'camera_ready:',ok,'managed:',STATE.exists())
    for z in sorted(Path('/sys/class/thermal').glob('thermal_zone*')):
        try:
            print((z/'type').read_text().strip(),round(int((z/'temp').read_text())/1000,1),'C')
        except (OSError,ValueError):
            pass
    if ok and k in ('A','C'):
        print(k+'_READY')
    return k,ok

def service(script,action):
    print(script.name,action,flush=True)
    subprocess.run(['bash',str(script),action],stdin=subprocess.DEVNULL,env=ENV,check=True,timeout=100)

def wait_for(fn,seconds,why):
    end=time.monotonic()+seconds
    while True:
        if fn():
            return
        need(time.monotonic()<end,why)
        time.sleep(0.7)

def inactive():
    return kind(scan())=='OFF' and not ready()

def identity(pid):
    try:
        fields=Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()
        if fields[0]=='Z':
            return None
        return [BOOT.read_text().strip(),pid,int(fields[19]),os.getpgid(pid)]
    except (OSError,IndexError,ValueError):
        return None

def save(st):
    with tempfile.NamedTemporaryFile('w',dir=RUN,delete=False) as t:
        json.dump(st,t)
    os.replace(t.name,STATE)

def owns(st):
    pid=st['pid']
    return type(pid) is int and pid>1 and st['id'] and st['id'][-1]==pid and identity(pid)==st['id']

def stop_c():
    if not STATE.exists():
        need(inactive(),'Unmanaged services. Use project stop commands only after checking ownership.')
        print('Already stopped')
        return
    st=json.loads(STATE.read_text())
    need(st.get('root')==str(ROOT),'State belongs to a different project')
    if inactive() and not owns(st):
        STATE.unlink()
        print('Cleared inactive C state')
        return
    d=scan()
    need(not d['codec'] and not d['web'],'Preview active. Inspect services before stopping C.')
    if st.get('vision'):
        v=st.get('vision_id')
        if d['vis']:
            need(len(d['vis'])==1 and v and identity(d['vis'][0])==v,'Vision PID changed. Check project service manually.')
            service(VIS,'stop')
            wait_for(lambda:not scan()['vis'],15,'Vision process still present')
        st['vision']=False
        save(st)
    if owns(st):
        pid=st['pid']
        print('Stopping owned ROS launcher',pid)
        try:
            os.kill(pid,signal.SIGINT)
        except ProcessLookupError:
            pass
        for _ in range(40):
            if not owns(st):
                break
            time.sleep(0.3)
        if owns(st):
            os.killpg(pid,signal.SIGTERM)
    wait_for(lambda:not owns(st) and inactive(),18,'Camera remains. Check logs and PIDs. No unrelated process was killed.')
    STATE.unlink()
    print('C_STOPPED')

def start_c():
    k,ok=status()
    if k=='C' and ok and STATE.exists():
        need(owns(json.loads(STATE.read_text())),'Stale C state')
        print('Already running')
        return
    need(inactive(),'Camera or vision in use. For verified preview A use from-preview.')
    if STATE.exists():
        stop_c()
    LOG.parent.mkdir(exist_ok=True)
    with LOG.open('a') as log:
        p=subprocess.Popen(['bash','-c','source "$1" >/dev/null || exit 1; shift; exec "$@"','camera',str(SETUP)]+ROS,
                           stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                           start_new_session=True,env=ENV)
    st={'root':str(ROOT),'pid':p.pid,'id':identity(p.pid),'vision':False}
    try:
        need(owns(st),'Camera failed to launch. See '+str(LOG))
        save(st)
        def one_cam():
            need(p.poll() is None,'Camera launch exited. See '+str(LOG))
            d=scan()
            need(not d['codec'] and not d['web'] and not d['vis'] and len(d['cam'])<=1,'Unexpected concurrent services')
            return len(d['cam'])==1
        wait_for(one_cam,35,'mipi_cam not found. See '+str(LOG))
        time.sleep(2)
        need(one_cam(),'Camera process disappeared')
        st['vision']=True
        save(st)
        try:
            service(VIS,'start')
            wait_for(lambda:kind(scan())=='C' and ready(),65,'Vision did not become ready in raw mode')
        finally:
            vp=scan()['vis']
            st['vision_id']=identity(vp[0]) if len(vp)==1 else None
            save(st)
        need(owns(st) and st['vision_id'],'Camera or vision changed during startup')
        need(status()==('C',True),'Unexpected service state')
    except BaseException:
        if STATE.exists():
            stop_c()
        elif p.poll() is None:
            p.send_signal(signal.SIGINT)
        raise

def preview():
    if STATE.exists():
        stop_c()
    if kind(scan())=='A' and ready():
        print('A_READY')
        return
    need(inactive(),'Cannot start preview over existing camera services')
    service(CAM,'start')
    wait_for(lambda:len(scan()['cam'])==1,30,'Preview camera failed')
    if not scan()['vis'] and not ready():
        service(VIS,'start')
    wait_for(lambda:kind(scan())=='A' and ready(),65,'Check original preview services')
    status()

def from_preview():
    k,ok=status()
    if k=='C' and STATE.exists():
        start_c()
        return
    need(k=='A' and ok and not STATE.exists(),'Expected verified original A with both services running')
    service(VIS,'stop')
    wait_for(lambda:not scan()['vis'],15,'Vision not stopped')
    service(CAM,'stop')
    wait_for(inactive,25,'Original services still running, no new camera started')
    try:
        start_c()
    except Exception:
        if inactive():
            print('C failed. Restoring preview A.')
            preview()
        raise

def archive():
    folder=ROOT/'output'/time.strftime('demo_c_%Y%m%d_%H%M%S')
    folder.mkdir(parents=True,exist_ok=False)
    lines=['# 小厨演示模式 C','', '以下数据来自 2026 年 12 月 16 日的中文语音对照实验。每组预热一次，正式测量三次。合成耗时为整段语音的中位数，不代表开口延迟。','',
           '|模式|合成秒数|RTF|CPU 峰温 °C|','|---|---:|---:|---:|',
           '|A 全部服务|15.346|1.498|85.9|','|B 仅语音|5.114|0.507|76.5|','|C 原始相机与视觉|9.983|0.971|81.3|','',
           'C 组相较 A 组整段合成耗时减少约 35%。采样未发现温控降频。','',
           '以下为本次归档结果。脚本仅复制可用的原始 JSON，不会重建缺失数据。']
    found=0
    src=Path('/tmp/cook_tts_bench')
    for name in 'ABC':
        f=src/(name+'.json')
        try:
            need(not src.is_symlink() and f.is_file() and not f.is_symlink(),'missing or symlink')
            need(f.stat().st_size<=5*1024*1024,'unexpected size')
            data=f.read_bytes()
            obj=json.loads(data)
            need(obj.get('group')==name and len(obj.get('rows',[]))==3,'unrecognized format')
            (folder/f.name).write_bytes(data)
            found+=1
            lines.append('- '+f.name+' 已复制')
        except (OSError,ValueError,TypeError,RuntimeError,AttributeError) as e:
            lines.append('- '+f.name+' 未复制，'+str(e))
    (folder/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Archived',found,'of 3 JSON files and report in',folder)

def selftest():
    from unittest.mock import patch
    z={k:[] for k in ('cam','codec','web','vis','launch','voice')}
    c=dict(z,cam=[123],vis=[222],launch=[122])
    a=dict(c,codec=[333],web=[444])
    for d,want in [(z,'OFF'),(c,'C'),(a,'A'),(dict(c,cam=[1,2]),'PARTIAL'),
                   (dict(c,web=[444]),'PARTIAL'),(dict(z,vis=[222]),'PARTIAL')]:
        need(kind(d)==want,'mode test failed')
    need(not owns({'pid':1,'id':[0,1]}),'PID guard')
    with patch.dict(globals(),{'request':lambda *args:{'ok':True,'camera_ready':False}}):
        need(not ready(),'ping accepted missing camera')
    with patch.dict(globals(),{'request':lambda *args:{'ok':True,'camera_ready':True}}):
        need(ready(),'ping rejected live camera')
    events=[]
    with tempfile.TemporaryDirectory() as td:
        st=Path(td)/'state'
        def fake_service(script,action):
            events.append((script.name,action))
        def fake_start():
            events.append('start_c')
        with patch.dict(globals(),{'STATE':st,'status':lambda:('A',True),
                'scan':lambda:z,'ready':lambda:False,'service':fake_service,'start_c':fake_start}):
            from_preview()
            need(events==[(VIS.name,'stop'),(CAM.name,'stop'),'start_c'],'order test')
        with patch.dict(globals(),{'STATE':st,'status':lambda:('A',True),
                'scan':lambda:a,'ready':lambda:True,'service':fake_service}):
            try:
                start_c()
            except RuntimeError as err:
                need('in use' in str(err),'unexpected exception')
            else:
                raise RuntimeError('duplicate startup accepted')
    print('SELFTEST_OK. Simulated only, no camera accessed.')

def main():
    op=sys.argv[1] if len(sys.argv)==2 else ''
    if op=='selftest':
        selftest()
        return
    need(op in ('check','start','stop','status','from-preview','preview','probe','archive'),
         'Usage: bash demo_mode.sh check|selftest|start|status|probe|stop|from-preview|preview|archive')
    if op=='status':
        status()
        return
    if op=='check':
        check()
        status()
        return
    need(CAM.is_file() and VIS.is_file(),'Install demo_mode.sh in the project root first')
    RUN.mkdir(exist_ok=True)
    with (RUN/'xc_demo_c.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if op=='archive':
            archive()
            return
        need(not scan()['voice'],'Exit the voice assistant before switching or probing')
        if op=='probe':
            probe()
            return
        if op!='stop':
            check()
        {'start':start_c,'stop':stop_c,'from-preview':from_preview,'preview':preview}[op]()

if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        print('ERROR:',exc,file=sys.stderr)
        sys.exit(1)
XC_DEMO_PY
