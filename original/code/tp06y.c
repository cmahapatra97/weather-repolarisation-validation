
// tp06x.c : ten Tusscher-Panfilov 2006 human ventricular myocyte (CellML/gotran form) extended with
// late INa (ORd-type kinetics), channel-specific Q10 temperature scaling and an oxidative-stress (ROS) coupling.
#include <math.h>
#include <string.h>
#include <stdlib.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#define NS 21
#define NIN 32
#define NOUT 24
enum {XR1=0,XR2,XS,GM,GH,GJ,GD,GF,GF2,FCS,GS,GR,CAI,RPR,CASR,CASS,NAI,VM,KI,ML,HL};

typedef struct {
  double gKr,gKs,gK1,gNa,gNaL,gbna,gCaL,gbca,gto,gpK;
  double PNaK,KNaCa,gpCa,Vup,Vrel,Vleak,Vxfer;
  double fNa,fCaL,fto,fKr,fKs;
  double Ko,T; int endo;
} Par;

static void derive(const double *in, Par *p){
  double dT=in[8], ros=in[9]*in[7];
  int ct=(int)(in[11]+0.5);
  double qg=pow(in[18],dT*0.1), qp=pow(in[19],dT*0.1), qr=pow(in[20],dT*0.1);
  double gKs0=(ct==1)?0.098:0.392, gto0=(ct==2)?0.073:0.294;
  p->gKr=0.153*in[0]*(in[25]>0.0?pow(in[25],dT*0.1):qg); p->gKs=gKs0*in[1]*qg; p->gK1=5.405*in[2]*qg;
  p->gCaL=0.0398*in[3]*qg*(1.0+in[22]*ros);
  p->gto=gto0*in[4]*qg; p->gNa=14.838*in[5]*qg;
  p->gNaL=in[24]*in[6]*qg*(1.0+in[21]*ros);
  p->gbna=0.00029*qg; p->gbca=0.000592*qg; p->gpK=0.0146*qg;
  p->PNaK=2.724*qp; p->KNaCa=1000.0*qp; p->gpCa=0.1238*qp; p->Vup=0.006375*qp;
  p->Vrel=0.102*qr; p->Vleak=0.00036*qr*(1.0+in[23]*ros); p->Vxfer=0.0038*qr;
  p->fNa=pow(in[13],dT*0.1); p->fCaL=pow(in[14],dT*0.1); p->fto=pow(in[15],dT*0.1);
  p->fKr=pow(in[16],dT*0.1); p->fKs=pow(in[17],dT*0.1);
  p->Ko=in[12]; p->T=310.0+dT; p->endo=(ct==2);
}

#define GATE(ix,inf,tau) { double _i=(inf), _t=(tau); s[ix]=_i-(_i-s[ix])*exp(-dt/_t); }

static inline void step(const Par *p, double *s, double dt, double istim){
  const double R=8.314,F=96.485,T=p->T,RT=R*T,FRT=F/RT;
  const double Nao=140.0,Cao=2.0,Cm=185.0,Vc=16404.0,Vsr=1094.0,Vss=54.68;
  double V=s[VM],Cai=s[CAI],Nai=s[NAI],Ki=s[KI],Cass=s[CASS],Casr=s[CASR],Ko=p->Ko;
  double EK=(RT/F)*log(Ko/Ki), ENa=(RT/F)*log(Nao/Nai);
  double EKs=(RT/F)*log((Ko+Nao*0.03)/(0.03*Nai+Ki)), ECa=0.5*(RT/F)*log(Cao/Cai);
  double aK1=0.1/(1.0+6.14421235332821e-06*exp(0.06*(V-EK)));
  double bK1=(0.36787944117144233*exp(0.1*(V-EK))+3.0606040200802673*exp(0.0002*(V-EK)))/(1.0+exp(0.5*(EK-V)));
  double xK1=aK1/(aK1+bK1), sq=sqrt(Ko);
  double iK1=0.4303314829119352*p->gK1*sq*(V-EK)*xK1;
  double iKr=0.4303314829119352*p->gKr*sq*(V-EK)*s[XR1]*s[XR2];
  double iKs=p->gKs*s[XS]*s[XS]*(V-EKs);
  double iNa=p->gNa*s[GM]*s[GM]*s[GM]*(V-ENa)*s[GH]*s[GJ];
  double iNaL=p->gNaL*s[ML]*s[HL]*(V-ENa);
  double ibNa=p->gbna*(V-ENa);
  double x2=F*(2.0*V-30.0)/RT, ex=exp(x2), dv=V-15.0, ratio;
  if(fabs(dv)<1e-7) ratio=RT/(2.0*F); else ratio=dv/(ex-1.0);
  double iCaL=4.0*p->gCaL*F*F*ratio*(-Cao+0.25*Cass*ex)*s[GD]*s[GF]*s[GF2]*s[FCS]/RT;
  double ibCa=p->gbca*(V-ECa);
  double ito=p->gto*(V-EK)*s[GR]*s[GS];
  double iNaK=Ko*p->PNaK*Nai/((40.0+Nai)*(1.0+Ko)*(1.0+0.0353*exp(-FRT*V)+0.1245*exp(-0.1*FRT*V)));
  double e1=exp(F*0.35*V/RT), e2=exp(F*(0.35-1.0)*V/RT);
  double iNaCa=p->KNaCa*(Cao*Nai*Nai*Nai*e1-2.5*Nao*Nao*Nao*Cai*e2)/((1.0+0.1*e2)*(Cao+1.38)*(87.5*87.5*87.5+Nao*Nao*Nao));
  double ipCa=p->gpCa*Cai/(0.0005+Cai);
  double ipK=p->gpK*(V-EK)/(1.0+65.40521574193832*exp(-0.16722408026755853*V));
  double iup=p->Vup/(1.0+(0.00025*0.00025)/(Cai*Cai));
  double ileak=p->Vleak*(Casr-Cai), ixfer=p->Vxfer*(Cass-Cai);
  double kcasr=2.5-(2.5-1.0)/(1.0+(1.5*1.5)/(Casr*Casr));
  double dCai=(Vsr*(-iup+ileak)/Vc+Cm*(-ibCa-ipCa+2.0*iNaCa)/(2.0*F*Vc)+ixfer)
              /(1.0+0.2*0.001/((0.001+Cai)*(0.001+Cai)));
  double k1=0.15/kcasr,k2=0.045*kcasr;
  double Oo=Cass*Cass*s[RPR]*k1/(0.06+Cass*Cass*k1);
  double dRp=0.005*(1.0-s[RPR])-Cass*s[RPR]*k2;
  double irel=p->Vrel*(Casr-Cass)*Oo;
  double dCasr=(-ileak-irel+iup)/(1.0+10.0*0.3/((0.3+Casr)*(0.3+Casr)));
  double dCass=(Vsr*irel/Vss-Vc*ixfer/Vss-Cm*iCaL/(2.0*F*Vss))/(1.0+0.4*0.00025/((0.00025+Cass)*(0.00025+Cass)));
  double dNai=Cm*(-iNa-iNaL-ibNa-3.0*iNaCa-3.0*iNaK)/(F*Vc);
  double dV=-(iCaL+iK1+iKr+iKs+iNa+iNaL+iNaCa+iNaK+ibCa+ibNa+ipCa+ipK+ito)-istim;
  double dKi=Cm*(-iK1-iKr-iKs-istim-ipK-ito+2.0*iNaK)/(F*Vc);
  // gates (Rush-Larsen), time constants divided by Q10 factors
  double xr1i=1.0/(1.0+exp(-26.0/7.0-V/7.0)), axr1=450.0/(1.0+exp(-4.5-V/10.0)), bxr1=6.0/(1.0+13.581324522578193*exp(0.08695652173913043*V));
  GATE(XR1,xr1i,axr1*bxr1/p->fKr);
  double xr2i=1.0/(1.0+exp(11.0/3.0+V/24.0)), axr2=3.0/(1.0+exp(-3.0-V/20.0)), bxr2=1.12/(1.0+exp(-3.0+V/20.0));
  GATE(XR2,xr2i,axr2*bxr2/p->fKr);
  double xsi=1.0/(1.0+exp(-5.0/14.0-V/14.0)), axs=1400.0/sqrt(1.0+exp(5.0/6.0-V/6.0)), bxs=1.0/(1.0+exp(-7.0/3.0+V/15.0));
  GATE(XS,xsi,(80.0+axs*bxs)/p->fKs);
  double mi=1.0/((1.0+0.0018422115811651339*exp(-0.1107419712070875*V))*(1.0+0.0018422115811651339*exp(-0.1107419712070875*V)));
  double am=1.0/(1.0+exp(-12.0-V/5.0)), bm=0.1/(1.0+exp(7.0+V/5.0))+0.1/(1.0+exp(-0.25+V/200.0));
  double taum=am*bm/p->fNa;
  GATE(GM,mi,taum);
  double hji=1.0/((1.0+15212.593285654404*exp(0.13458950201884254*V))*(1.0+15212.593285654404*exp(0.13458950201884254*V)));
  double ah,bh,aj,bj;
  if(V<-40.0){
    ah=4.4312679295805147e-07*exp(-0.14705882352941177*V); bh=310000.0*exp(0.3485*V)+2.7*exp(0.079*V);
    aj=(37.78+V)*(-25428.0*exp(0.2444*V)-6.948e-06*exp(-0.04391*V))/(1.0+50262745825.95399*exp(0.311*V));
    bj=0.02424*exp(-0.01052*V)/(1.0+0.003960868339904256*exp(-0.1378*V));
  } else {
    ah=0.0; bh=0.77/(0.13+0.049758141083938695*exp(-0.0900900900900901*V));
    aj=0.0; bj=0.6*exp(0.057*V)/(1.0+0.040762203978366204*exp(-0.1*V));
  }
  GATE(GH,hji,1.0/((ah+bh)*p->fNa));
  GATE(GJ,hji,1.0/((aj+bj)*p->fNa));
  GATE(ML,1.0/(1.0+exp(-(V+42.85)/5.264)),taum);
  GATE(HL,1.0/(1.0+exp((V+87.61)/7.488)),200.0/p->fNa);
  double di=1.0/(1.0+0.34415378686541237*exp(-0.13333333333333333*V));
  double ad=0.25+1.4/(1.0+exp(-35.0/13.0-V/13.0)), bd=1.4/(1.0+exp(1.0+V/5.0)), gd=1.0/(1.0+exp(2.5-V/20.0));
  GATE(GD,di,(ad*bd+gd)/p->fCaL);
  double fi=1.0/(1.0+exp(20.0/7.0+V/7.0));
  double tf=20.0+180.0/(1.0+exp(3.0+V/10.0))+200.0/(1.0+exp(1.3-V/10.0))+1102.5*exp(-((27.0+V)*(27.0+V))/225.0);
  GATE(GF,fi,tf/p->fCaL);
  double f2i=0.33+0.67/(1.0+exp(5.0+V/7.0));
  double tf2=31.0/(1.0+exp(2.5-V/10.0))+80.0/(1.0+exp(3.0+V/10.0))+562.0*exp(-((27.0+V)*(27.0+V))/240.0);
  GATE(GF2,f2i,tf2/p->fCaL);
  double fcsi=0.4+0.6/(1.0+400.0*Cass*Cass), tfcs=2.0+80.0/(1.0+400.0*Cass*Cass);
  GATE(FCS,fcsi,tfcs/p->fCaL);
  double si,ts;
  if(p->endo){ si=1.0/(1.0+exp(28.0/5.0+V/5.0)); ts=8.0+1000.0*exp(-((67.0+V)*(67.0+V))/1000.0); }
  else { si=1.0/(1.0+exp(4.0+V/5.0)); ts=3.0+5.0/(1.0+exp(-4.0+V/5.0))+85.0*exp(-((45.0+V)*(45.0+V))/320.0); }
  GATE(GS,si,ts/p->fto);
  double ri=1.0/(1.0+exp(10.0/3.0-V/6.0)), tr=0.8+9.5*exp(-((40.0+V)*(40.0+V))/1800.0);
  GATE(GR,ri,tr/p->fto);
  s[CAI]=Cai+dt*dCai; if(s[CAI]<1e-9) s[CAI]=1e-9;
  s[RPR]+=dt*dRp; s[CASR]=Casr+dt*dCasr; s[CASS]=Cass+dt*dCass; if(s[CASS]<1e-9) s[CASS]=1e-9;
  s[NAI]=Nai+dt*dNai; s[VM]=V+dt*dV; s[KI]=Ki+dt*dKi;
}

static void analyse(const double *vb,int n,double dt,double *o){
  int i10=(int)(10.0/dt), iend=n-1;
  double vrest=vb[i10-1]; int iup=i10; double dmax=-1e9;
  for(int k=i10;k<i10+(int)(6.0/dt) && k<n-1;k++){ double d=(vb[k+1]-vb[k-1])/(2.0*dt); if(d>dmax){dmax=d;iup=k;} }
  int ipk=i10; double vpk=-1e9;
  for(int k=i10;k<i10+(int)(120.0/dt) && k<n;k++) if(vb[k]>vpk){vpk=vb[k];ipk=k;}
  double amp=vpk-vrest; double apd[3]; double fr[3]={0.3,0.5,0.9};
  for(int q=0;q<3;q++){ double thr=vpk-fr[q]*amp; int k=iend; while(k>ipk && vb[k]<=thr) k--; apd[q]=(k-iup)*dt; }
  int ead=0,tead=-1; double eamp=0.0;
  int i0=iup+(int)(100.0/dt); double m=1e9;
  for(int k=i0;k<n;k+=1){ double v=vb[k]; if(v<m) m=v; else if(v-m>=3.0 && m>vrest+10.0){ ead=1; if(tead<0) tead=(int)((k-iup)*dt); if(v-m>eamp) eamp=v-m; } }
  int fail=0; if(vb[iend]>-60.0) fail=1; if(amp<60.0) fail=2;
  o[0]=apd[2]; o[1]=apd[1]; o[2]=apd[0]; o[3]=vrest; o[4]=vpk; o[5]=dmax;
  o[10]=ead; o[11]=eamp; o[12]=fail; o[14]=apd[2]-apd[0]; o[15]=tead;
}

void sim_one(const double *in,const double *s0,int nbeats,double dt0,double *out,double *sout,double *vtr,double *ctr,double *blog){
  Par p; derive(in,&p);
  double bcl=in[10]; int n=(int)(bcl/dt0+0.5); double dt=bcl/n;
  int i10=(int)(10.0/dt), i11=(int)(11.0/dt);
  double s[NS]; memcpy(s,s0,sizeof(double)*NS);
  double *vb=(double*)malloc(sizeof(double)*n); double *cb=(double*)malloc(sizeof(double)*n);
  double mcur[NOUT],mprev[NOUT]; memset(mcur,0,sizeof(mcur)); memset(mprev,0,sizeof(mprev));
  for(int b=0;b<nbeats;b++){
    double camax=0,camin=1e9,casrmax=0,cassmax=0;
    for(int k=0;k<n;k++){
      double ist=(k>=i10&&k<=i11)?-52.0:0.0;
      step(&p,s,dt,ist); vb[k]=s[VM]; cb[k]=s[CAI];
      if(s[CAI]>camax)camax=s[CAI]; if(s[CAI]<camin)camin=s[CAI]; if(s[CASR]>casrmax)casrmax=s[CASR]; if(s[CASS]>cassmax)cassmax=s[CASS];
    }
    memcpy(mprev,mcur,sizeof(mcur)); memset(mcur,0,sizeof(mcur));
    analyse(vb,n,dt,mcur);
    mcur[6]=camax*1000.0; mcur[7]=camin*1000.0; mcur[8]=casrmax; mcur[9]=s[NAI]; mcur[17]=s[KI]; mcur[20]=cassmax*1000.0;
    mcur[13]=(b>0)?(mcur[0]-mprev[0]):0.0; mcur[16]=mcur[10]+((b>0)?mprev[10]:0.0);
    if(blog) memcpy(blog+b*NOUT,mcur,sizeof(mcur));
  }
  memcpy(out,mcur,sizeof(mcur));
  if(sout) memcpy(sout,s,sizeof(double)*NS);
  if(vtr){ int nm=(int)(bcl); for(int i=0;i<nm;i++){ int k=(int)((i+1)/dt+0.5)-1; if(k<0)k=0; if(k>=n)k=n-1; vtr[i]=vb[k]; if(ctr) ctr[i]=cb[k]; } }
  free(vb); free(cb);
}

void run_batch(int nsamp,const double *in,const double *s0,int nbeats,double dt,double *out,double *sout){
  #pragma omp parallel for schedule(dynamic,1)
  for(int i=0;i<nsamp;i++) sim_one(in+(long)i*NIN,s0,nbeats,dt,out+(long)i*NOUT,sout?sout+(long)i*NS:NULL,NULL,NULL,NULL);
}
