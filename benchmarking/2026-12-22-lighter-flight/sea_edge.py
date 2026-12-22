"""The sea's table past an open field's edge, against real facets traced: TWP-ICE."""
import sys, argparse
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(R/"benchmarking/2026-12-21-overnight"),str(R),str(R/"tools"),str(R/"benchmarking/2026-12-18-witness-perf")]
import tier_profile as tp, tier_error as te, soar_bench
from cloudyview import scene
from cloudyview.soar import seasky
from cloudyview.soar.lightmarch import LightMarcher
from cloudyview.soar.uniforms import ViewState
a=argparse.Namespace(demos=R/"web/soar/demos",demo="twpice",lights=R/"temp/lighter-flight/lab-lights",photons=10_000_000,view=[])
spec=tp.views_of(a); field,baker,light,liquid,ice,voxels,_=tp.witness_setup(a,spec)
print("extent",field.bmin,field.bmax,"periodic",field.periodic, {k:v["position"] for k,v in spec["views"].items()})
w=soar_bench.flight_presets()["low"]["witness"]; sun=spec["sun"]
m=LightMarcher(baker,light,liquid=liquid,ice=ice,tau_divisor=tp.grid_divisor(w["grid"],voxels))
c=[(field.bmin[i]+field.bmax[i])/2 for i in (0,1)]; L=field.bmax[0]-field.bmin[0]; z=field.bmin[2]
V=dict(spec["views"]); V.pop("under")
def at(x,h,az,el): return dict(position=(field.bmin[0]+x*L,c[1],h),azimuth=az,elevation=el)
V|={"edge_out":at(1.0,1500,90,-20),"half_back":at(1.5,1500,270,-15),"far_back":at(2.2,2500,270,-12),"half_side":at(1.4,1500,0,-20)}
tables={}
for name,mg,n in (("m0",0.0,48),("m.25",.25,60),("m.5",.5,72),("m1",1.0,96)):
    seasky.OPEN_MARGIN,seasky.OPEN_PLACES=mg,n
    tables[name]=seasky.SeaSky(m); print(name,"filled in",round(tables[name].seconds,2),"s",tables[name].places**2*528*8/1e6,"MB")
def pic(view,sea,n):
    tot=0;d=0
    for s in range(n):
        r=m.render(view,seed=s,sub=1,step_voxels=w["stepVoxels"],on_step_voxels=w["onStepVoxels"],near_voxels=w["nearVoxels"],sea=sea,wind_speed=scene.DEFAULT_WIND_SPEED,air_dtau=w["airDtau"],air_dz=w["airDz"],lod_degrees=w["lodDegrees"],close_at=w["closeAt"],sun_disc=False)
        tot=tot+r.radiance.astype(np.float64); d=d+r.depth
    return tot/n,d/n
S=np.asarray(light.sun_irradiance,np.float64); out=[]
for vn,v in V.items():
    view=ViewState(camera_position=v["position"],azimuth=v["azimuth"],elevation=v["elevation"],fov=100.,output_size=(480,270),render_size=(480,270),sun_azimuth=sun["azimuth"],sun_elevation=sun["elevation"])
    m.sea_sky=tables["m.5"]; ref,dep=pic(view,"guided",256); ref2,_=pic(view,"traced",256)
    ex=te.exposure_for(ref*np.pi/S); show=lambda x:te.levels(np.maximum(x,0),S,ex)
    h,wd=270,480; f=.5*wd/np.tan(np.radians(50)); e=np.radians(v["elevation"]); rise=np.sin(e)*f+np.cos(e)*(.5*h-np.arange(h)-.5)
    sea=(dep<.02)&np.repeat(rise[:,None]<0,wd,axis=1)
    row=[show(ref)]; lab=f"{vn:10s} sea {sea.mean():.2f} traced/guided {ref2[sea].mean()/ref[sea].mean()-1:+.4f}"
    for n,t in tables.items():
        m.sea_sky=t; p,_=pic(view,"table",128); dl=show(p)[sea]-show(ref)[sea]
        lab+=f" | {n} {100*(p[sea].mean()/ref[sea].mean()-1):+.2f}% rms {np.sqrt((dl**2).mean()):.2f}"
        row.append(show(p))
    print(lab,flush=True); out.append(np.hstack([row[0],row[3],128+8*(row[3]-row[0])]))
from PIL import Image
Image.fromarray(np.clip(np.vstack(out),0,255).astype(np.uint8)).save(R/"temp/lighter-flight/sea-edge.png")
