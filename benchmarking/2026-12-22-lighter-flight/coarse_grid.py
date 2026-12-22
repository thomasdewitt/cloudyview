"""Cloud shadows on a grid of 2 and of 4 voxels a side: the march's time and the picture's drift, Low."""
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
w=soar_bench.flight_presets()["low"]["witness"]; print(tp.adapter_info()["device"],w)
for demo in sys.argv[1:]:
    a=argparse.Namespace(demos=R/"web/soar/demos",demo=demo,lights=R/"temp/lighter-flight/lab-lights",photons=10_000_000,view=[])
    spec=tp.views_of(a); field,baker,light,liquid,ice,voxels,_=tp.witness_setup(a,spec); sun=spec["sun"]
    M={}
    for d in (2,4):
        M[d]=LightMarcher(baker,light,liquid=liquid,ice=ice,tau_divisor=d); M[d].sea_sky=seasky.SeaSky(M[d])
    kw=dict(sub=1,step_voxels=w["stepVoxels"],on_step_voxels=w["onStepVoxels"],near_voxels=w["nearVoxels"],sea="table",wind_speed=scene.DEFAULT_WIND_SPEED,air_dtau=w["airDtau"],air_dz=w["airDz"],lod_degrees=w["lodDegrees"],close_at=w["closeAt"])
    for vn,v in spec["views"].items():
        view=ViewState(camera_position=v["position"],azimuth=v["azimuth"],elevation=v["elevation"],fov=100.,output_size=(480,270),render_size=(480,270),sun_azimuth=sun["azimuth"],sun_elevation=sun["elevation"])
        ms={2:[],4:[]}
        for d in M: tp.tight_ms(M[d],view,2,**kw)
        for _ in range(4):
            for d in M: ms[d].append(tp.tight_ms(M[d],view,8,**kw))
        S=np.asarray(light.sun_irradiance,np.float64); P={d:np.mean([M[d].render(view,seed=s,**kw).radiance.astype(np.float64) for s in range(32)],axis=0) for d in M}
        ex=te.exposure_for(P[2]*np.pi/S); L=[te.levels(np.maximum(P[d],0),S,ex) for d in (2,4)]
        print(f"{demo:11s}{vn:8s} {min(ms[2]):7.2f} -> {min(ms[4]):7.2f} ms ({min(ms[4])/min(ms[2]):.2f})  rms {np.sqrt(((L[1]-L[0])**2).mean()):.2f} levels, mean {100*(P[4].mean()/P[2].mean()-1):+.2f}%",flush=True)
