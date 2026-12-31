"""Translate the archive's C equations mechanically into C# for Windows without a C compiler."""
from pathlib import Path
import re
root=Path(__file__).resolve().parent
src=(root.parent/'original/code/tp06y.c').read_text(encoding='utf-8')
fields=re.search(r'typedef struct \{(.*?)\} Par;',src,re.S).group(1).replace('int endo','bool endo')
fields=re.sub(r'\b(double|bool) ',r'public \1 ',fields)
enum=re.search(r'enum \{(.*?)\};',src).group(1).split(',')
consts=','.join(x.split('=')[0]+'='+str(i) for i,x in enumerate(enum))
derive=src[src.index('static void derive'):src.index('#define GATE')]
derive=derive.replace('static void derive(const double *in, Par *p)', 'static Par Derive(double[] input)').replace('{\n  double dT','{\n  Par p=new Par();\n  double dT',1).replace('in[','input[').replace('p->','p.')
derive=derive.rstrip()[:-1]+'return p;\n}\n'
step=src[src.index('static inline void step'):src.index('static void analyse')]
step=step.replace('const double R=','double R=').replace('static inline void step(const Par *p, double *s, double dt, double istim)','static void Step(Par p, double[] s, double dt, double istim)').replace('p->','p.').replace('GATE(', 'Gate(s,')
step=re.sub(r'Gate\((.*?)\);',r'Gate(\1,dt);',step)
def mathfunc(s):
    for fn,cap in [('pow','Pow'),('exp','Exp'),('log','Log'),('sqrt','Sqrt'),('fabs','Abs')]:
        s=re.sub(r'\b'+fn+r'\(', 'Math.'+cap+'(',s)
    return s
ana=src[src.index('static void analyse'):src.index('void sim_one')]
ana=ana.replace('static void analyse(const double *vb,int n,double dt,double *o)','static void Analyse(double[] vb,int n,double dt,double[] o)').replace('double apd[3]; double fr[3]={0.3,0.5,0.9};','double[] apd=new double[3]; double[] fr={0.3,0.5,0.9};')
body=r'''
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
'''
code='using System;using System.IO;using System.Globalization;using System.Threading.Tasks;using System.Diagnostics;\nclass TP06 {\nconst int '+consts+';\nstruct Par {'+fields+'}\n'+mathfunc(derive)+mathfunc(step)+ana+body+'}\n'
(root/'TP06.cs').write_text(code,encoding='utf-8')

