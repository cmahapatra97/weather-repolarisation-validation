from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import pandas as pd
import numpy as np
from run_revision import OUT,ROOT
F=ROOT/"figures_new"; F.mkdir(exist_ok=True)
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"svg.fonttype":"none","pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
def save(fig,name):
    fig.savefig(F/(name+".pdf"),bbox_inches="tight")
    fig.savefig(F/(name+".svg"),bbox_inches="tight")
    fig.savefig(F/(name+".png"),dpi=180,bbox_inches="tight");plt.close(fig)
labels={"quadratic_ridge":"Quadratic ridge","gradient_boosting":"Gradient boosting","gaussian_process":"Gaussian process","tanh_MLP":"Tanh MLP"}
cols=["#59798b","#b56835","#5f8d54","#294b9b"]
b=pd.read_csv(OUT/"emulator_benchmark.csv")
fig,ax=plt.subplots(1,3,figsize=(12,3.7),layout="constrained")
for (m,lab),c in zip(labels.items(),cols):
    d=b[(b.model==m)&(b.design=="nested")&(b.test=="box")]
    ax[0].plot(d.train_n,d.mae_ms,"o-",label=lab,color=c)
    x=b[(b.model==m)&(b.train_n==2048)]
    ax[1].plot(x.test,x.near_mae_ms,"o-",label=lab,color=c)
    c1=float(x[x.test=="box"].coverage.iloc[0]);c2=float(x[x.test=="population"].coverage.iloc[0])
    c3=float(b[(b.model==m)&(b.test=="high_joint")].coverage.iloc[0])
    ax[2].plot(["Box","Population","Held joint"],[c1,c2,c3],"o-",color=c,label=lab)
ax[0].set(xlabel="Valid training simulations",ylabel="MAE (ms)",title="A  Learning curve")
ax[1].set(ylabel="MAE within 450–550 ms (ms)",title="B  Near-threshold error")
ax[2].axhline(.9,color="black",ls="--",lw=1);ax[2].set(ylim=(0,1.04),ylabel="Empirical coverage",title="C  90% intervals")
ax[0].legend(frameon=False,fontsize=8);save(fig,"fig2_emulator_benchmarks")

v=pd.read_csv(OUT/"exposure_scale_audit.csv")
fig,ax=plt.subplots(1,2,figsize=(9,4),layout="constrained")
names=["Nominal","No HR link","Extreme IKr","Low K+"]
ax[0].barh(names,v.heat_ms,color=cols[0]);ax[0].axvline(0,color="black",lw=.8);ax[0].set(xlabel="Mean paired APD90 change (ms)",title="A  Cell heat contrast (+1 °C)")
ax[1].scatter(v.implied_heat_rr,names,color=cols[3],label="Model, PM-calibrated");ax[1].axvspan(1.02,1.06,color="#e8a86b",alpha=.35,label="Yang heat RR 95% CI")
ax[1].axvline(1,color="black",ls="--",lw=.8);ax[1].set(xlabel="Relative risk (distinct heat contrasts)",title="B  Illustrative risk-link check");ax[1].legend(frameon=False,fontsize=8)
save(fig,"fig1_validation_audit")

d=pd.concat([pd.read_csv(OUT/"decision_reanalysis.csv"),pd.read_csv(OUT/"gradient_boost_decision.csv")])
dn={"pers":"Personalized","pop":"Population","nopoll":"No pollution","lr":"Logistic","lr_base":"Logistic + baseline","gradient_boost_lagged":"Boosting + lags"}
fig,ax=plt.subplots(1,2,figsize=(10,4),layout="constrained")
for m,c in zip(["pers","lr_base","gradient_boost_lagged"],[cols[3],cols[0],cols[1]]):
    r=d[d.method==m].iloc[0]
    ax[0].plot(["Observed 23.2%","1%","0.1%"],[r.average_precision,r["ap_at_0.01"],r["ap_at_0.001"]],"o-",label=dn[m],color=c)
    q=pd.read_csv(OUT/("qini_"+m+".csv"))
    ax[1].plot(q.fraction,q.excess_over_random,label=dn[m],color=c)
ax[0].set(ylabel="Average precision",ylim=(0,1),title="A  Illustrative prevalence shifts")
ax[1].axhline(0,color="black",lw=.8,ls="--");ax[1].set(xlabel="Fraction flagged",ylabel="Net events above random",title="B  Paired simulated benefit")
ax[0].legend(frameon=False,fontsize=8);ax[1].legend(frameon=False,fontsize=8);save(fig,"fig3_decisions")

fig,ax=plt.subplots(figsize=(11,4));ax.set_xlim(0,11);ax.set_ylim(0,4);ax.axis("off")
boxes=[(.2,2.35,2.3,1,"Weather and air quality\nScenario or forecast"),(2.9,2.35,2.3,1,"Exposure map\nΔT, oxidative driver"),(5.6,2.35,2.3,1,"Cell simulator\nAPD90, EAD, failure"),(8.3,2.35,2.3,1,"Validation gates\nUnits, endpoints,\nuncertainty"),(2.9,.55,2.3,1,"Independent splits\nTraining and calibration"),(5.6,.55,2.3,1,"Emulator benchmarks\nError and coverage"),(8.3,.55,2.3,1,"Decision stress tests\nRisk versus benefit")]
for x,y,w,h,t in boxes:
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.06",fc="#eef4f8",ec="#54758b",lw=1.2));ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=10)
for a,c in [((2.5,2.85),(2.9,2.85)),((5.2,2.85),(5.6,2.85)),((7.9,2.85),(8.3,2.85)),((6.75,2.35),(6.75,1.55)),((5.2,1.05),(5.6,1.05)),((7.9,1.05),(8.3,1.05))]:
    ax.annotate("",xy=c,xytext=a,arrowprops=dict(arrowstyle="->",color="#364c5c",lw=1.4))
ax.text(5.5,3.75,"Research-only weather-driven repolarisation pipeline",ha="center",fontweight="bold",fontsize=14)
save(fig,"fig4_workflow")

fig,ax=plt.subplots(figsize=(10,3.7));ax.set_xlim(0,10);ax.set_ylim(0,3.7);ax.axis("off")
for x,y,w,h,t in [(0.2,1.45,2.2,1.1,"Archived inputs\nNPZ, C source, notebook"),(2.8,1.45,2.2,1.1,"Deterministic scripts\nBenchmark, audit,\nextensions"),(5.4,1.45,2.2,1.1,"Computed evidence\nCSV, prediction arrays"),(8,1.45,1.75,1.1,"Vector figures\nPDF and SVG"),(2.8,.1,2.2,.8,"Regression tests\nInvariance and checks")]:
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.05",fc="#eef4f8",ec="#54758b"));ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=9)
for x in (2.4,5.0,7.6):ax.annotate("",xy=(x+.4,2),xytext=(x,2),arrowprops=dict(arrowstyle="->",lw=1.4))
ax.annotate("",xy=(3.9,1.45),xytext=(3.9,.9),arrowprops=dict(arrowstyle="->",lw=1.4))
ax.text(5,3.45,"Reanalysis software architecture (archive-derived only)",ha="center",fontweight="bold",fontsize=13)
ax.text(5,3.02,"Full simulator rebuild and release remain a separate verification gate",ha="center",fontsize=10)
save(fig,"fig5_architecture")
