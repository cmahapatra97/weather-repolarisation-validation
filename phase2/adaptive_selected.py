from adaptive_verification import *
r=Path(__file__).resolve().parents[1]/'original/results'
z=np.load(r/'train.npz');out=z['out'];sel=np.array([297,461,2380,3350,3701,389,154])
near=np.where((out[:,10]==0)&(out[:,12]==0))[0]
sel=np.r_[sel,near[np.argsort(abs(out[near,0]-500))[:3]]]
x=np.tile(nom,(len(sel),1));x[:,[0,1,3,6,7]]=z['th'][sel];x[:,8]=z['dT'][sel];x[:,9]=z['ros'][sel];x[:,10]=60000/(60+8.5*x[:,8])
s0=np.load(root/'state_M_regenerated.npy');o,s,t=run(x,s0,60,.04,'verify_selected_cond')
rows=[]
for i,j in enumerate(sel):
    for dt in [.04,.02,.01,.005]:
        oo,ss,t=run(x[i],s[i],1,dt,'selected_fixed_'+str(i)+'_'+str(dt))
        v=oo[0,[0,1,2,3,4,5,10,12]]
        rows.append([int(j),out[j,0],out[j,10],out[j,12],'fixed_RL_Euler',dt,np.nan,*v,t,'ok'])
    for method,rtol in [('BDF',1e-8),('Radau',1e-7)]:
        try:
            v,ss,t,nfev=adaptive(x[i],s[i],method,rtol,rtol*1e-2)
            rows.append([int(j),out[j,0],out[j,10],out[j,12],method,.005,rtol,*v,t,'ok'])
        except Exception as e:
            rows.append([int(j),out[j,0],out[j,10],out[j,12],method,.005,rtol,*([np.nan]*9),str(e)])
    pd.DataFrame(rows,columns=['archive_index','archive_APD','archive_ead','archive_fail','method','sample_dt_ms','rtol','APD90','APD50','APD30','rest','peak','dVdt','ead','fail','wall_s','status']).to_csv(root/'adaptive_selected.csv',index=False)
    print('archive row',int(j),'done',flush=True)
