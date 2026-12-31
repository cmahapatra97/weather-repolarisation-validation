from global_uq import *
state=np.load(root/'state_M_regenerated.npy')
# Exact archived truncated normal inference prior has sKr SD 0.40, versus 0.35 in initial pilot.
u=qmc.Sobol(18,scramble=True,seed=76121).random_base2(7)
bounds=np.array(list(PAR.values()));st=qmc.scale(u[:,:13],bounds[:,0],bounds[:,1])
sd2=sd.copy();sd2[0]=.4
pats=np.exp(truncnorm.ppf(u[:,13:],np.log(lo)/sd2,np.log(hi)/sd2,scale=sd2))
conditions=[(0.,0.),(0.,.035),(1.,.15),(1.,.185)]
o,s,t=run(construct(st,pats,conditions),state,60,.04,'uq_primary60');o=o.reshape(4,len(st),24)
np.savez(root/'uq_primary60.npz',out=o,structural=st,patients=pats,conditions=conditions,elapsed=t);summarize(o,'uq_primary60',st,pats)
# Larger stress conditions from archived uncertainty analysis, 64 nested draws; independently inspect failures.
st=st[:64];pats=pats[:64];conditions=[(0.,0.),(0.,1.5),(2.5,0.),(2.5,1.5)]
o,s,t=run(construct(st,pats,conditions),state,60,.04,'uq_stress60');o=o.reshape(4,len(st),24)
np.savez(root/'uq_stress60.npz',out=o,structural=st,patients=pats,conditions=conditions,elapsed=t);summarize(o,'uq_stress60',st,pats)
