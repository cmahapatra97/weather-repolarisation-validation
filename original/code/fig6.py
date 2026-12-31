
import os, json, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
try:  # load Claude Science's figure helpers
    exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py", "rb").read())
except (KeyError, OSError):
    print("figure helpers not loaded")
    apply_figure_style = set_frame = panel_letter = goodness_arrow = check_figure = render_check = panel_crops = lambda *a, **k: {}
apply_figure_style(sizes=(9, 8, 7))
F = json.load(open('forecast_eval.json')); A = json.load(open('alert_benefit.json'))
LEADS = [0, 1, 2, 3, 4, 5]
GREY, BLUE, T1, T2 = '#6B6B6B', '#1F5FA8', '#0B3F3B', '#4E9188'; LG = '#8A8A8A'
STY = {'pers': dict(c=T1, ls='-', m='o', lw=1.8, z=5, lab='Personalised twin'),
       'lr_base': dict(c=BLUE, ls='-', m='s', lw=1.2, z=4, lab='Regression with baseline measurement'),
       'nopoll': dict(c=T2, ls='--', m='^', lw=1.2, z=3, lab='Twin without pollution'),
       'pop': dict(c=GREY, ls=':', m='o', lw=1.2, z=2, lab='Population twin'),
       'lr': dict(c=LG, ls='-.', m='D', lw=1.2, z=1, lab='Regression, forecast only')}
order = ['pers', 'lr_base', 'nopoll', 'pop', 'lr']
fig = plt.figure(figsize=(7.2, 5.6))
gt = fig.add_gridspec(1, 2, left=0.085, right=0.99, top=0.86, bottom=0.57, wspace=0.30)
gb = fig.add_gridspec(1, 2, left=0.215, right=0.99, top=0.40, bottom=0.10, width_ratios=[1.45, 1], wspace=0.46)
axa = fig.add_subplot(gt[0, 0]); axb = fig.add_subplot(gt[0, 1]); axc = fig.add_subplot(gb[0, 0]); axd = fig.add_subplot(gb[0, 1])
def series(met): return {m: np.array([F['pooled'][str(L)][m][met] for L in LEADS]) for m in order}
auc = series('auc'); bss = series('bss')
for ax, d, yl, key in ((axa, auc, 'Area under ROC curve', 'auc_ci'), (axb, bss, 'Brier skill score', 'bss_ci')):
    for m in order:
        s = STY[m]; ax.plot(LEADS, d[m], color=s['c'], ls=s['ls'], marker=s['m'], ms=3.2, lw=s['lw'], zorder=s['z'])
    ci = np.array([F['pooled'][str(L)]['pers'][key] for L in LEADS]); ax.fill_between(LEADS, ci[:, 0], ci[:, 1], color=T1, alpha=0.15, lw=0, zorder=0)
    ax.set_xlabel('Forecast lead (days)'); ax.set_ylabel(yl); ax.set_xticks(LEADS); ax.margins(x=0.04)
axa.set_ylim(0.70, 1.0); axb.set_ylim(-0.35, 1.0); axb.axhline(0, color=GREY, lw=0.6, zorder=0)
axa.set_title('Ranking of patients by risk', loc='left'); axb.set_title('Accuracy of probabilities vs base rate', loc='left')
goodness_arrow(axb, 'higher = better', loc='upper left', axis='y')
rows = [('twin_risk', 'Risk, twin', T1, 'o'), ('twin_benefit', 'Benefit, twin', T1, 'D'), ('lr_base_risk', 'Risk, regression', BLUE, 's'), ('lr_base_benefit', 'Benefit, regression', BLUE, 'D')]
ytick, ylab, y0 = [], [], 0.0
for kind, ttl in (('heat_smoke', 'Heat and smoke'), ('cold_smog', 'Cold and smog')):
    r = A[kind]['res']['0.1']
    for j, (key, lab, col, mk) in enumerate(rows):
        y = y0 - j; v = r[key]['per100']; lo, hi = r[key]['ci']
        axc.plot([lo, hi], [y, y], color=col, lw=1.2, zorder=2); axc.plot(v, y, marker=mk, color=col, mfc=(col if key.endswith('risk') else 'white'), mec=col, ms=4.5, zorder=3, ls='none')
        ytick.append(y); ylab.append(lab)
    axc.plot([r['random']['per100']] * 2, [y0 + 0.4, y0 - 3.4], color=GREY, lw=1.0, ls='--', zorder=1); axc.plot([r['oracle']['per100']] * 2, [y0 + 0.4, y0 - 3.4], color='k', lw=1.0, ls=':', zorder=1)
    axc.text(0.02, y0 + 0.8, ttl, transform=axc.get_yaxis_transform(), ha='left', va='center', fontsize=8, fontweight='bold')
    y0 -= 5.4
axc.set_yticks(ytick); axc.set_yticklabels(ylab); axc.set_xlim(-3, 104); axc.set_ylim(-9.4, 1.6)
axc.set_xlabel('Events averted per 100 alerts (pollution exposure halved)')
axc.set_title('Alerts on 10% of patient-times, one day ahead', loc='left', pad=14)
h = [Line2D([], [], color=GREY, ls='--', lw=1.0, label='random alerts'), Line2D([], [], color='k', ls=':', lw=1.0, label='perfect ranking')]
axc.legend(handles=h, loc='lower right', bbox_to_anchor=(1.0, 1.0), ncol=2, fontsize=7, handlelength=2.0, borderaxespad=0.1)
xs = [0, 1, 2.8, 3.8]; obs = [A['heat_smoke']['obs_rate_base'], A['heat_smoke']['obs_rate_cf'], A['cold_smog']['obs_rate_base'], A['cold_smog']['obs_rate_cf']]
prd = [A['heat_smoke']['twin_p_mean_base'], A['heat_smoke']['twin_p_mean_cf'], A['cold_smog']['twin_p_mean_base'], A['cold_smog']['twin_p_mean_cf']]
axd.plot(xs, np.array(obs) * 100, 'o', color=BLUE, ms=5, ls='none', zorder=3); axd.plot(xs, np.array(prd) * 100, 'D', mfc='white', mec=T1, mew=1.2, ms=5, ls='none', zorder=4)
axd.set_xticks(xs); axd.set_xticklabels(['as is', 'halved', 'as is', 'halved']); axd.set_ylim(-2, 48); axd.set_xlim(-0.6, 4.4)
axd.set_ylabel('Patient-times with an event (%)'); axd.set_title('Predicted vs simulated effect', loc='left', pad=14)
axd.text(0.5, -0.20, 'Heat and smoke', transform=axd.get_xaxis_transform(), ha='center', va='top', fontsize=7); axd.text(3.3, -0.20, 'Cold and smog', transform=axd.get_xaxis_transform(), ha='center', va='top', fontsize=7)
axd.legend(handles=[Line2D([], [], marker='o', color=BLUE, ls='none', ms=5, label='simulated'), Line2D([], [], marker='D', mfc='white', mec=T1, mew=1.2, ls='none', ms=5, label='twin forecast')], loc='upper right', fontsize=7, handletextpad=0.2, borderaxespad=0.1)
hh = [Line2D([], [], color=STY[m]['c'], ls=STY[m]['ls'], marker=STY[m]['m'], ms=3.2, lw=STY[m]['lw'], label=STY[m]['lab']) for m in order]
fig.legend(handles=hh, loc='upper center', ncol=3, bbox_to_anchor=(0.54, 1.0), fontsize=7, columnspacing=1.2, handlelength=2.2)
panel_letter(axa, 'a', dx=-0.17); panel_letter(axb, 'b', dx=-0.17); panel_letter(axc, 'c', dx=-0.50); panel_letter(axd, 'd', dx=-0.36)
# Shows: Fig 6: forecast skill vs lead (lines), alerts on 10% of patient-times (dots, intervals) and predicted vs simulated event rate. In cold-and-smog the twin's risk ranking averted 0.9 events per 100 alerts, its benefit ranking 80.0.
# Methods: 1. Scored 1,152 patient-times per episode (48 virtual patients) against simulated events for five forecasting methods, pooled over two episodes (a, b); the band is the patient-cluster bootstrap 95% interval of the personalised twin.
# Methods: 2. Counted events averted when the top-ranked 10% of patient-times at lead 1 get a mitigation that halves pollution exposure, by simulating each patient-time again with halved ROS (c); intervals are patient-cluster bootstrap 95%.
# Methods: 3. Benefit ranking = predicted event probability minus the probability with halved pollution (twin: emulator with posterior draws; regression: PM2.5 feature halved).
# Methods: 4. Compared the twin's mean predicted event rate, with and without halved pollution, with the simulated rate (d).
# Changed: panel letter d and the group headers in c moved clear of the axis label and spine.
fig.savefig('fig6_forecast_decisions.png'); plt.close(fig)
check_figure(fig, 'fig6_forecast_decisions.png', final_width_in=7.2, min_pt=7)
