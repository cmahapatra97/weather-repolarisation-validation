from pathlib import Path
import numpy as np, subprocess, struct, os, time
root=Path(__file__).resolve().parent
names='sKr sKs sK1 sCaL sto sNa sNaL sox dT ROS BCL ct Ko qNa qCaL qto qKr qKs qg qpump qrel kNaL kCaL kleak gNaL0 qgKr'.split()
idx={k:i for i,k in enumerate(names)}
nom=np.zeros(32);nom[:26]=[1,1,1,1,1,1,1,1,0,0,1000,1,5.4,2.0,2.2,3,3,3,1.4,2,2,3,.4,2,.0075,0]
s_init=np.array([.0165,.473,.0174,.00165,.749,.6788,3.288e-5,.7026,.9526,.9942,.999998,2.347e-8,.000153,.8978,4.272,.00042,10.132,-85.423,138.52,0.,.5])
def run(x,s0,beats,dt,tag):
    x=np.atleast_2d(x).astype('<f8');n=len(x)
    inp=root/(tag+'.bin');out=root/(tag+'.out')
    with inp.open('wb') as f:f.write(struct.pack('<i',n));f.write(np.asarray(s0,dtype='<f8').tobytes());f.write(x.tobytes())
    t=time.perf_counter(); print('start',tag,n,beats,dt,flush=True)
    subprocess.run([str(root/'TP06.exe'),str(inp),str(out),str(beats),str(dt),str(min(6,os.cpu_count() or 1))],check=True)
    vals=np.fromfile(out,dtype='<f8');assert len(vals)==n*45
    return vals[:n*24].reshape(n,24),vals[n*24:].reshape(n,21),time.perf_counter()-t
if __name__=='__main__':
    p=nom.copy();p[13:25]=[2.5,2.5,2.5,3,3,1.4,2,2,2,.3,2,.002]
    o,s,t=run(p,s_init,200,.02,'state_recovery');np.save(root/'state_M_regenerated.npy',s[0]);print('recovered',o[0,[0,3,4,5,6,7,9,10,12,17]],flush=True)
    x=np.tile(nom,(4,1));x[:,8]=[0,1,0,3];x[:,9]=[0,0,.035,0];x[3,10]=1000
    o,s,t=run(x,s[0],60,.04,'nominal_check');np.savez(root/'nominal_check.npz',x=x,o=o,s=s,seconds=t);print('nominal',o[:,[0,3,4,5,10,12]],flush=True)
