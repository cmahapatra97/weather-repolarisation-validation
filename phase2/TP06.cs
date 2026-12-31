using System;using System.IO;using System.Globalization;using System.Threading.Tasks;using System.Diagnostics;
class TP06 {
const int XR1=0,XR2=1,XS=2,GM=3,GH=4,GJ=5,GD=6,GF=7,GF2=8,FCS=9,GS=10,GR=11,CAI=12,RPR=13,CASR=14,CASS=15,NAI=16,VM=17,KI=18,ML=19,HL=20;
struct Par {
  public double gKr,gKs,gK1,gNa,gNaL,gbna,gCaL,gbca,gto,gpK;
  public double PNaK,KNaCa,gpCa,Vup,Vrel,Vleak,Vxfer;
  public double fNa,fCaL,fto,fKr,fKs;
  public double Ko,T; public bool endo;
}
static Par Derive(double[] input){
  Par p=new Par();
  double dT=input[8], ros=input[9]*input[7];
  int ct=(int)(input[11]+0.5);
  double qg=Math.Pow(input[18],dT*0.1), qp=Math.Pow(input[19],dT*0.1), qr=Math.Pow(input[20],dT*0.1);
  double gKs0=(ct==1)?0.098:0.392, gto0=(ct==2)?0.073:0.294;
  p.gKr=0.153*input[0]*(input[25]>0.0?Math.Pow(input[25],dT*0.1):qg); p.gKs=gKs0*input[1]*qg; p.gK1=5.405*input[2]*qg;
  p.gCaL=0.0398*input[3]*qg*(1.0+input[22]*ros);
  p.gto=gto0*input[4]*qg; p.gNa=14.838*input[5]*qg;
  p.gNaL=input[24]*input[6]*qg*(1.0+input[21]*ros);
  p.gbna=0.00029*qg; p.gbca=0.000592*qg; p.gpK=0.0146*qg;
  p.PNaK=2.724*qp; p.KNaCa=1000.0*qp; p.gpCa=0.1238*qp; p.Vup=0.006375*qp;
  p.Vrel=0.102*qr; p.Vleak=0.00036*qr*(1.0+input[23]*ros); p.Vxfer=0.0038*qr;
  p.fNa=Math.Pow(input[13],dT*0.1); p.fCaL=Math.Pow(input[14],dT*0.1); p.fto=Math.Pow(input[15],dT*0.1);
  p.fKr=Math.Pow(input[16],dT*0.1); p.fKs=Math.Pow(input[17],dT*0.1);
  p.Ko=input[12]; p.T=310.0+dT; p.endo=(ct==2);
return p;
}
static void Step(Par p, double[] s, double dt, double istim){
  double R=8.314,F=96.485,T=p.T,RT=R*T,FRT=F/RT;
  const double Nao=140.0,Cao=2.0,Cm=185.0,Vc=16404.0,Vsr=1094.0,Vss=54.68;
  double V=s[VM],Cai=s[CAI],Nai=s[NAI],Ki=s[KI],Cass=s[CASS],Casr=s[CASR],Ko=p.Ko;
  double EK=(RT/F)*Math.Log(Ko/Ki), ENa=(RT/F)*Math.Log(Nao/Nai);
  double EKs=(RT/F)*Math.Log((Ko+Nao*0.03)/(0.03*Nai+Ki)), ECa=0.5*(RT/F)*Math.Log(Cao/Cai);
  double aK1=0.1/(1.0+6.14421235332821e-06*Math.Exp(0.06*(V-EK)));
  double bK1=(0.36787944117144233*Math.Exp(0.1*(V-EK))+3.0606040200802673*Math.Exp(0.0002*(V-EK)))/(1.0+Math.Exp(0.5*(EK-V)));
  double xK1=aK1/(aK1+bK1), sq=Math.Sqrt(Ko);
  double iK1=0.4303314829119352*p.gK1*sq*(V-EK)*xK1;
  double iKr=0.4303314829119352*p.gKr*sq*(V-EK)*s[XR1]*s[XR2];
  double iKs=p.gKs*s[XS]*s[XS]*(V-EKs);
  double iNa=p.gNa*s[GM]*s[GM]*s[GM]*(V-ENa)*s[GH]*s[GJ];
  double iNaL=p.gNaL*s[ML]*s[HL]*(V-ENa);
  double ibNa=p.gbna*(V-ENa);
  double x2=F*(2.0*V-30.0)/RT, ex=Math.Exp(x2), dv=V-15.0, ratio;
  if(Math.Abs(dv)<1e-7) ratio=RT/(2.0*F); else ratio=dv/(ex-1.0);
  double iCaL=4.0*p.gCaL*F*F*ratio*(-Cao+0.25*Cass*ex)*s[GD]*s[GF]*s[GF2]*s[FCS]/RT;
  double ibCa=p.gbca*(V-ECa);
  double ito=p.gto*(V-EK)*s[GR]*s[GS];
  double iNaK=Ko*p.PNaK*Nai/((40.0+Nai)*(1.0+Ko)*(1.0+0.0353*Math.Exp(-FRT*V)+0.1245*Math.Exp(-0.1*FRT*V)));
  double e1=Math.Exp(F*0.35*V/RT), e2=Math.Exp(F*(0.35-1.0)*V/RT);
  double iNaCa=p.KNaCa*(Cao*Nai*Nai*Nai*e1-2.5*Nao*Nao*Nao*Cai*e2)/((1.0+0.1*e2)*(Cao+1.38)*(87.5*87.5*87.5+Nao*Nao*Nao));
  double ipCa=p.gpCa*Cai/(0.0005+Cai);
  double ipK=p.gpK*(V-EK)/(1.0+65.40521574193832*Math.Exp(-0.16722408026755853*V));
  double iup=p.Vup/(1.0+(0.00025*0.00025)/(Cai*Cai));
  double ileak=p.Vleak*(Casr-Cai), ixfer=p.Vxfer*(Cass-Cai);
  double kcasr=2.5-(2.5-1.0)/(1.0+(1.5*1.5)/(Casr*Casr));
  double dCai=(Vsr*(-iup+ileak)/Vc+Cm*(-ibCa-ipCa+2.0*iNaCa)/(2.0*F*Vc)+ixfer)
              /(1.0+0.2*0.001/((0.001+Cai)*(0.001+Cai)));
  double k1=0.15/kcasr,k2=0.045*kcasr;
  double Oo=Cass*Cass*s[RPR]*k1/(0.06+Cass*Cass*k1);
  double dRp=0.005*(1.0-s[RPR])-Cass*s[RPR]*k2;
  double irel=p.Vrel*(Casr-Cass)*Oo;
  double dCasr=(-ileak-irel+iup)/(1.0+10.0*0.3/((0.3+Casr)*(0.3+Casr)));
  double dCass=(Vsr*irel/Vss-Vc*ixfer/Vss-Cm*iCaL/(2.0*F*Vss))/(1.0+0.4*0.00025/((0.00025+Cass)*(0.00025+Cass)));
  double dNai=Cm*(-iNa-iNaL-ibNa-3.0*iNaCa-3.0*iNaK)/(F*Vc);
  double dV=-(iCaL+iK1+iKr+iKs+iNa+iNaL+iNaCa+iNaK+ibCa+ibNa+ipCa+ipK+ito)-istim;
  double dKi=Cm*(-iK1-iKr-iKs-istim-ipK-ito+2.0*iNaK)/(F*Vc);
  // gates (Rush-Larsen), time constants divided by Q10 factors
  double xr1i=1.0/(1.0+Math.Exp(-26.0/7.0-V/7.0)), axr1=450.0/(1.0+Math.Exp(-4.5-V/10.0)), bxr1=6.0/(1.0+13.581324522578193*Math.Exp(0.08695652173913043*V));
  Gate(s,XR1,xr1i,axr1*bxr1/p.fKr,dt);
  double xr2i=1.0/(1.0+Math.Exp(11.0/3.0+V/24.0)), axr2=3.0/(1.0+Math.Exp(-3.0-V/20.0)), bxr2=1.12/(1.0+Math.Exp(-3.0+V/20.0));
  Gate(s,XR2,xr2i,axr2*bxr2/p.fKr,dt);
  double xsi=1.0/(1.0+Math.Exp(-5.0/14.0-V/14.0)), axs=1400.0/Math.Sqrt(1.0+Math.Exp(5.0/6.0-V/6.0)), bxs=1.0/(1.0+Math.Exp(-7.0/3.0+V/15.0));
  Gate(s,XS,xsi,(80.0+axs*bxs)/p.fKs,dt);
  double mi=1.0/((1.0+0.0018422115811651339*Math.Exp(-0.1107419712070875*V))*(1.0+0.0018422115811651339*Math.Exp(-0.1107419712070875*V)));
  double am=1.0/(1.0+Math.Exp(-12.0-V/5.0)), bm=0.1/(1.0+Math.Exp(7.0+V/5.0))+0.1/(1.0+Math.Exp(-0.25+V/200.0));
  double taum=am*bm/p.fNa;
  Gate(s,GM,mi,taum,dt);
  double hji=1.0/((1.0+15212.593285654404*Math.Exp(0.13458950201884254*V))*(1.0+15212.593285654404*Math.Exp(0.13458950201884254*V)));
  double ah,bh,aj,bj;
  if(V<-40.0){
    ah=4.4312679295805147e-07*Math.Exp(-0.14705882352941177*V); bh=310000.0*Math.Exp(0.3485*V)+2.7*Math.Exp(0.079*V);
    aj=(37.78+V)*(-25428.0*Math.Exp(0.2444*V)-6.948e-06*Math.Exp(-0.04391*V))/(1.0+50262745825.95399*Math.Exp(0.311*V));
    bj=0.02424*Math.Exp(-0.01052*V)/(1.0+0.003960868339904256*Math.Exp(-0.1378*V));
  } else {
    ah=0.0; bh=0.77/(0.13+0.049758141083938695*Math.Exp(-0.0900900900900901*V));
    aj=0.0; bj=0.6*Math.Exp(0.057*V)/(1.0+0.040762203978366204*Math.Exp(-0.1*V));
  }
  Gate(s,GH,hji,1.0/((ah+bh)*p.fNa),dt);
  Gate(s,GJ,hji,1.0/((aj+bj)*p.fNa),dt);
  Gate(s,ML,1.0/(1.0+Math.Exp(-(V+42.85)/5.264)),taum,dt);
  Gate(s,HL,1.0/(1.0+Math.Exp((V+87.61)/7.488)),200.0/p.fNa,dt);
  double di=1.0/(1.0+0.34415378686541237*Math.Exp(-0.13333333333333333*V));
  double ad=0.25+1.4/(1.0+Math.Exp(-35.0/13.0-V/13.0)), bd=1.4/(1.0+Math.Exp(1.0+V/5.0)), gd=1.0/(1.0+Math.Exp(2.5-V/20.0));
  Gate(s,GD,di,(ad*bd+gd)/p.fCaL,dt);
  double fi=1.0/(1.0+Math.Exp(20.0/7.0+V/7.0));
  double tf=20.0+180.0/(1.0+Math.Exp(3.0+V/10.0))+200.0/(1.0+Math.Exp(1.3-V/10.0))+1102.5*Math.Exp(-((27.0+V)*(27.0+V))/225.0);
  Gate(s,GF,fi,tf/p.fCaL,dt);
  double f2i=0.33+0.67/(1.0+Math.Exp(5.0+V/7.0));
  double tf2=31.0/(1.0+Math.Exp(2.5-V/10.0))+80.0/(1.0+Math.Exp(3.0+V/10.0))+562.0*Math.Exp(-((27.0+V)*(27.0+V))/240.0);
  Gate(s,GF2,f2i,tf2/p.fCaL,dt);
  double fcsi=0.4+0.6/(1.0+400.0*Cass*Cass), tfcs=2.0+80.0/(1.0+400.0*Cass*Cass);
  Gate(s,FCS,fcsi,tfcs/p.fCaL,dt);
  double si,ts;
  if(p.endo){ si=1.0/(1.0+Math.Exp(28.0/5.0+V/5.0)); ts=8.0+1000.0*Math.Exp(-((67.0+V)*(67.0+V))/1000.0); }
  else { si=1.0/(1.0+Math.Exp(4.0+V/5.0)); ts=3.0+5.0/(1.0+Math.Exp(-4.0+V/5.0))+85.0*Math.Exp(-((45.0+V)*(45.0+V))/320.0); }
  Gate(s,GS,si,ts/p.fto,dt);
  double ri=1.0/(1.0+Math.Exp(10.0/3.0-V/6.0)), tr=0.8+9.5*Math.Exp(-((40.0+V)*(40.0+V))/1800.0);
  Gate(s,GR,ri,tr/p.fto,dt);
  s[CAI]=Cai+dt*dCai; if(s[CAI]<1e-9) s[CAI]=1e-9;
  s[RPR]+=dt*dRp; s[CASR]=Casr+dt*dCasr; s[CASS]=Cass+dt*dCass; if(s[CASS]<1e-9) s[CASS]=1e-9;
  s[NAI]=Nai+dt*dNai; s[VM]=V+dt*dV; s[KI]=Ki+dt*dKi;
}

static void Analyse(double[] vb,int n,double dt,double[] o){
  int i10=(int)(10.0/dt), iend=n-1;
  double vrest=vb[i10-1]; int iup=i10; double dmax=-1e9;
  for(int k=i10;k<i10+(int)(6.0/dt) && k<n-1;k++){ double d=(vb[k+1]-vb[k-1])/(2.0*dt); if(d>dmax){dmax=d;iup=k;} }
  int ipk=i10; double vpk=-1e9;
  for(int k=i10;k<i10+(int)(120.0/dt) && k<n;k++) if(vb[k]>vpk){vpk=vb[k];ipk=k;}
  double amp=vpk-vrest; double[] apd=new double[3]; double[] fr={0.3,0.5,0.9};
  for(int q=0;q<3;q++){ double thr=vpk-fr[q]*amp; int k=iend; while(k>ipk && vb[k]<=thr) k--; apd[q]=(k-iup)*dt; }
  int ead=0,tead=-1; double eamp=0.0;
  int i0=iup+(int)(100.0/dt); double m=1e9;
  for(int k=i0;k<n;k+=1){ double v=vb[k]; if(v<m) m=v; else if(v-m>=3.0 && m>vrest+10.0){ ead=1; if(tead<0) tead=(int)((k-iup)*dt); if(v-m>eamp) eamp=v-m; } }
  int fail=0; if(vb[iend]>-60.0) fail=1; if(amp<60.0) fail=2;
  o[0]=apd[2]; o[1]=apd[1]; o[2]=apd[0]; o[3]=vrest; o[4]=vpk; o[5]=dmax;
  o[10]=ead; o[11]=eamp; o[12]=fail; o[14]=apd[2]-apd[0]; o[15]=tead;
}


static void Gate(double[] s,int ix,double inf,double tau,double dt) {
    s[ix]=inf-(inf-s[ix])*Math.Exp(-dt/tau);
}
static double[] Sim(double[] input,double[] s0,int nbeats,double dt0,out double[] s) {
    Par p=Derive(input); double bcl=input[10]; int n=(int)(bcl/dt0+0.5); double dt=bcl/n;
    int i10=(int)(10.0/dt),i11=(int)(11.0/dt);
    s=(double[])s0.Clone(); double[] vb=new double[n]; double[] o=new double[24]; double prev=0, preEad=0;
    for (int b=0;b<nbeats;b++){
      double camax=0,camin=1e9,casrmax=0,cassmax=0;
      for (int k=0;k<n;k++){
         Step(p,s,dt,k>=i10&&k<=i11?-52.0:0.0); vb[k]=s[VM];
         if(s[CAI]>camax)camax=s[CAI];if(s[CAI]<camin)camin=s[CAI];
         if(s[CASR]>casrmax) casrmax=s[CASR]; if(s[CASS]>cassmax)cassmax=s[CASS];
      }
      Array.Clear(o,0,o.Length); Analyse(vb,n,dt,o);
      o[6]=camax*1000;o[7]=camin*1000;o[8]=casrmax;o[9]=s[NAI];o[17]=s[KI];o[20]=cassmax*1000;
      o[13]=b>0?o[0]-prev:0;o[16]=o[10]+(b>0?preEad:0);
      prev=o[0];preEad=o[10];
      if(Double.IsNaN(s[VM])||Double.IsInfinity(s[VM])) {for(int i=0;i<o.Length;i++)o[i]=Double.NaN; break;}
    }
    return o;
}
static void Main(string[] args){
    int nbeats=int.Parse(args[2],CultureInfo.InvariantCulture);double dt=double.Parse(args[3],CultureInfo.InvariantCulture);
    int workers=int.Parse(args[4]); double[] s0=new double[21]; double[][] xx;
    using(BinaryReader r=new BinaryReader(File.OpenRead(args[0]))){
      int n=r.ReadInt32(); for(int j=0;j<21;j++)s0[j]=r.ReadDouble();xx=new double[n][];
      for(int i=0;i<n;i++){xx[i]=new double[32];for(int j=0;j<32;j++)xx[i][j]=r.ReadDouble();}
    }
    double[][] oo=new double[xx.Length][], ss=new double[xx.Length][];
    var sw=Stopwatch.StartNew(); Parallel.For(0,xx.Length,new ParallelOptions{MaxDegreeOfParallelism=workers}, i=>{oo[i]=Sim(xx[i],s0,nbeats,dt,out ss[i]);});
    using(BinaryWriter w=new BinaryWriter(File.Create(args[1]))){foreach(var row in oo)foreach(double v in row)w.Write(v);foreach(var row in ss)foreach(double v in row)w.Write(v);}
    Console.WriteLine("Completed "+xx.Length+" runs in "+sw.Elapsed.TotalSeconds.ToString("F3",CultureInfo.InvariantCulture)+" s");
}
}
