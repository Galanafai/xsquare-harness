"""Reusable check: can the core enter the body at all?  (run on any new export)"""
import sys, math, tempfile, numpy as np
from pathlib import Path
sys.path.insert(0,'.')
import mujoco as mj
from demos.demo_2_snapfit_carrot.experiments.v11.vla import sim_robot as sr

def check(design="v17"):
    usd=sr.resolve_usd(None)
    r=sr.Robot(usd,Path(tempfile.mkdtemp()),place=("blue","orange"),design=design,part_y=.09,
               home_y=.17,table=0.0,home_x=.22,home_z=.42,home_pitch=45.,part_x=.28)
    d,m=r.data,r.model
    jb=m.joint('blue_free').qposadr[0]; jo=m.joint('orange_free').qposadr[0]
    bp=d.body('blue').xpos.copy().astype(float)
    d.qpos[jb:jb+3]=bp; d.qpos[jb+3:jb+7]=[1,0,0,0]
    def hit():
        for i in range(d.ncon):
            c=d.contact[i]
            a=m.body(m.geom_bodyid[c.geom1]).name; b=m.body(m.geom_bodyid[c.geom2]).name
            if {a,b}=={"blue","orange"}: return True
        return False
    half={'x':0.0218,'y':0.0663,'z':0.0065}; body_half={'x':0.030,'y':0.075,'z':0.0128}
    out={}
    for axis,sign in ((0,1),(0,-1),(1,1),(1,-1),(2,1),(2,-1)):
        name='xyz'[axis]+('+' if sign>0 else '-')
        start=body_half['xyz'[axis]]+half['xyz'[axis]]+0.008
        clear=0.0
        for step in np.arange(0,0.16,0.003):
            off=bp.copy(); off[axis]+=sign*(start-step)
            d.qpos[jo:jo+3]=off; d.qpos[jo+3:jo+7]=[1,0,0,0]
            mj.mj_forward(m,d)
            if hit(): break
            clear=step
        out[name]=round(clear*1000,1)
    return out
if __name__=='__main__':
    print('clear travel before contact, by entry face (mm):', check(sys.argv[1] if len(sys.argv)>1 else 'v17'))
