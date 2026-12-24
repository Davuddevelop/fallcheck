"""How docs/why.md was measured: break a Go2 policy that walks, one way at a time, and see whether `why` finds it.

    python examples/go2/setup.py && python examples/go2/break_it.py [new|old]     (a minute or two)
"""
import os
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

from multiprocessing import Pool

import yaml

from fallcheck.why import find_why
HERE = os.path.dirname(os.path.abspath(__file__))
def ident(d,m): pass
def order(names):
    def f(d,m):
        o=d['action']['joints']; d['action']['joints']={n:o[n] for n in names}
    return f
L=['FL','FR','RL','RR']; P=['hip','thigh','calf']
def by(legs,typ): return [f'{l}_{p}_joint' for p in P for l in legs] if typ else [f'{l}_{p}_joint' for l in legs for p in P]
def scale(term,s):
    def f(d,m):
        for t in d['observation']:
            if t['term']==term: t['scale']=s
    return f
def swap(a,b):
    def f(d,m):
        o=d['observation']; i=[t['term'] for t in o]; x,y=i.index(a),i.index(b); o[x],o[y]=o[y],o[x]
    return f
def ascale(s): return lambda d,m: d['action'].update(scale=s)
def kp(f_):
    def f(d,m):
        for p in m.iter('position'):
            if p.get('kp'): p.set('kp',str(float(p.get('kp'))*f_))
    return f
def kv(f_):
    def f(d,m):
        for p in m.iter('position'):
            if p.get('kv'): p.set('kv',str(float(p.get('kv'))*f_))
    return f
def jd(v):
    def f(d,m):
        for j in m.iter('joint'):
            if j.get('damping') is not None: j.set('damping',str(v))
    return f
F={'nothing':(ident,None),
 'legs FR,FL,RR,RL':(order(by(['FR','FL','RR','RL'],0)),'joint order'),
 'legs FL,FR,RR,RL':(order(by(['FL','FR','RR','RL'],0)),'joint order'),
 'grouped by type':(order(by(L,1)),'joint order'),
 'gravity sign':(scale('projected_gravity',-1.0),'sign'),
 'ang vel unscaled/0.25':(None,'observation scale'),
 'joint vel scale wrong':(None,'observation scale'),
 'gravity and command swapped':(swap('projected_gravity','command'),'observation order'),
 'ang vel and gravity swapped':(swap('base_ang_vel','projected_gravity'),'observation order'),
 'action scale x4':(ascale(None),'action scale'),
 'kp x 4':(kp(4),'motor gains'),'kp x 0.25':(kp(.25),'motor gains'),'kv x 4':(kv(4),'motor gains'),
 'joint damping left in (2)':(jd(2),'joint friction')}
def job(a):
    v,name=a
    f,kind=F[name]; robot=f'{HERE}/third_party/menagerie/unitree_go2'
    doc=yaml.safe_load(open(f'{HERE}/obs_{v}.yaml')); tree=ET.parse(f'{robot}/fallcheck_{v}.xml')
    tree.getroot().find('compiler').set('meshdir',f'{robot}/assets')
    if name.startswith('ang vel uns'): f=scale('base_ang_vel',0.2 if v=='old' else 1.0)
    if name.startswith('joint vel'): f=scale('joint_vel',0.05 if v=='old' else 1.0)
    if name.startswith('action scale'): f=ascale(2.0 if v=='old' else 1.0)
    f(doc,tree)
    with tempfile.TemporaryDirectory() as t:
        yaml.safe_dump(doc,open(t+'/o.yaml','w'),sort_keys=False); tree.write(t+'/m.xml')
        t0=time.time(); r=find_why(t+'/m.xml',f'{HERE}/third_party/{v}/policy.onnx',t+'/o.yaml')
    ks=[x['kind'] for x in r['fixes']]
    rank=ks.index(kind)+1 if kind in ks else None
    return v,name,r['as_is']['walks'],round(r['as_is']['up_s'],2),kind,rank,len(ks),(r['fixes'][0]['change'][:90] if ks else ''),round(time.time()-t0,1)
if __name__=='__main__':
    print('version | what was broken | still walks | s up | kind | rank of the real fix | changes that work | first listed | s')
    with Pool() as p:
        for r in p.imap(job,[(v,n) for v in (sys.argv[1:] or ('new','old')) for n in F]): print(*r,sep=' | ',flush=True)
