"""
Heritage Shield - build data/platform.json from the real result files.
Run:  python build_platform_data.py --csv-dir <folder with the CSV files>
Inputs (all produced by the Earth Engine scripts):
  HS3_rain_catalog_fixed.csv, HS3_multi_E*.csv, HS3_placebo_P*.csv,
  HS3_s1_dates.csv, HS3_s1_dates_placebo.csv
Every number on the platform comes from here. Nothing is typed by hand except the
coherence values (copied from the project report) and the site descriptions.
"""
import argparse, glob, json, re, datetime as dt
import numpy as np, pandas as pd
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument('--csv-dir', default='.')
ap.add_argument('--out', default='data/platform.json')
a = ap.parse_args()
D = a.csv_dir.rstrip('/') + '/'

# ---------------------------------------------------------------- sites
WKT = {
 'QATTARA':     [[55.7496,24.2677],[55.7457,24.2648],[55.7529,24.2609]],
 'ALAIN_OASIS': [[55.7600,24.2180],[55.7680,24.2180],[55.7680,24.2100]],
 'FAHIDI':      [[55.3003,25.2635],[55.3023,25.2635],[55.3023,25.2615]],
 'OPEN_ALAIN':  [[55.6800,24.2800],[55.6830,24.2800],[55.6830,24.2770]],
 'OPEN_DUBAI':  [[55.2850,25.2500],[55.2880,25.2500],[55.2880,25.2470]],
 'CTRL_DESERT': [[55.7100,24.3250],[55.7150,24.3250],[55.7150,24.3200]],
 'CTRL_URBAN':  [[55.7640,24.2240],[55.7670,24.2240],[55.7670,24.2210]],
}
EV = {'E01':('2017-01-23','2017-01-24'),'E02':('2020-01-09','2020-01-14'),'E03':('2020-03-21','2020-03-22'),
      'E04':('2021-10-03','2021-10-04'),'E05':('2023-01-25','2023-01-27'),'E06':('2024-02-11','2024-02-12'),
      'E07':('2024-03-04','2024-03-09'),'E08':('2024-04-15','2024-04-17'),'E09':('2025-12-18','2025-12-19'),
      'E10':('2026-03-21','2026-03-27')}
FLAG = {'E07':'compound'}
LAG_USED = ['E02','E03','E06','E08','E09','E10']

rain = pd.read_csv(D+'HS3_rain_catalog_fixed.csv', parse_dates=['date']).pivot(index='date', columns='site', values='rain_mm')

def load(pat):
    df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(D+pat))], ignore_index=True).replace(-9999, np.nan)
    s1 = df[(df.sensor=='S1')&(df.n_before>0)&(df.n_after>0)].copy()
    s1['dVV'] = s1.VV_a - s1.VV_b; s1['dVH'] = s1.VH_a - s1.VH_b
    s1 = s1.dropna(subset=['dVV'])
    c = s1[s1.site=='CTRL_DESERT'].set_index(['event','win','orbit'])[['dVV','dVH']].add_prefix('c_')
    s1 = s1.join(c, on=['event','win','orbit'])
    s1['xVV'] = s1.dVV - s1.c_dVV; s1['xVH'] = s1.dVH - s1.c_dVH
    return df, s1
dfR, R1 = load('HS3_multi_E*.csv'); dfP, P1 = load('HS3_placebo_P*.csv')

# ---------------------------------------------------------------- events
events = []
for k,(s,e) in EV.items():
    events.append(dict(id=k, start=s, end=e,
        alain_mm=round(float(rain.loc[s:e,'OPEN_ALAIN'].sum()),1),
        dubai_mm=round(float(rain.loc[s:e,'OPEN_DUBAI'].sum()),1),
        flag=FLAG.get(k,'clean'), in_timing_analysis=(k in LAG_USED)))

# ---------------------------------------------------------------- window-based OPEN_ALAIN vs control
site='OPEN_ALAIN'
rv = R1[R1.site==site].groupby('event').xVV.mean(); pv = P1[P1.site==site].groupby('event').xVV.mean()
rh = R1[R1.site==site].groupby('event').xVH.mean(); ph = P1[P1.site==site].groupby('event').xVH.mean()
def tests(r,p): return dict(mwu=float(stats.mannwhitneyu(r,p).pvalue), welch=float(stats.ttest_ind(r,p,equal_var=False).pvalue))
window = dict(
  rain=[dict(id=i, x=round(float(v),2)) for i,v in rv.items()],
  placebo=[dict(id=i, x=round(float(v),2)) for i,v in pv.items()],
  rain_mean=round(float(rv.mean()),2), placebo_mean=round(float(pv.mean()),2), placebo_sd=round(float(pv.std()),2),
  placebo_max=round(float(pv.max()),2), vv=tests(rv,pv), vh=tests(rh,ph), n_rain=len(rv), n_placebo=len(pv))

# ---------------------------------------------------------------- timing (per image)
rcat = rain['OPEN_ALAIN']
def lag_real(t):
    r = rcat.loc[:pd.Timestamp(t).normalize()]; r = r[r>=2]
    return int((pd.Timestamp(t).normalize()-r.index[-1]).days)
def build_img(csv):
    d = pd.read_csv(D+csv).replace(-9999, np.nan); d['t'] = pd.to_datetime(d.date)
    o = d[d.site=='OPEN_ALAIN']; c = d[d.site=='CTRL_DESERT'].set_index(['event','t','orbit']).VV.rename('VV_ctrl')
    return o.join(c, on=['event','t','orbit']).dropna(subset=['VV','VV_ctrl']).copy()
def process(o, EVS, real):
    rows = []
    for (ev,orb,pf),g in o.groupby(['event','orbit','platform']):
        st,en = map(pd.Timestamp, EVS[ev]); before = g[g.t<st].sort_values('t')
        if real: before = before[[lag_real(x)>=7 for x in before.t]]
        if before.empty: continue
        b = before.iloc[-1]
        for _,r in g[g.t>=st].iterrows():
            lag = lag_real(r.t) if real else int((r.t.normalize()-en.normalize()).days)
            rows.append(dict(event=ev, lag=lag, dOpen=r.VV-b.VV, dCtrl=r.VV_ctrl-b.VV_ctrl,
                             dDiff=(r.VV-r.VV_ctrl)-(b.VV-b.VV_ctrl)))
    return pd.DataFrame(rows)
PE = {}
for m in re.finditer(r"id: '(P\d+)', start: '([\d-]+)', end: '([\d-]+)'", open('hs_s1_dates_placebo.js').read() if glob.glob('hs_s1_dates_placebo.js') else ''):
    PE[m.group(1)] = (m.group(2), m.group(3))
timing = None
try:
    Rr = process(build_img('HS3_s1_dates.csv').query("event!='E07'"), EV, True)
    Pp = process(build_img('HS3_s1_dates_placebo.csv'), PE, False)
    Rr['g']='rain'; Pp['g']='dry'
    A = pd.concat([Rr,Pp]); A = A[(A.lag>=0)&(A.lag<=13)].copy()
    A['bin'] = pd.cut(A.lag,[-1,1,4,8,13],labels=['0-1','2-4','5-8','9-13'])
    bins = []
    for b in ['0-1','2-4','5-8','9-13']:
        x = A[(A.bin==b)&(A.g=='rain')].dDiff; y = A[(A.bin==b)&(A.g=='dry')].dDiff
        bins.append(dict(bin=b, rain_mean=round(float(x.mean()),2), rain_n=int(len(x)), dry_mean=round(float(y.mean()),2),
                         dry_n=int(len(y)), p=round(float(stats.mannwhitneyu(x,y).pvalue),3)))
    W = A[A.lag<=8].groupby(['g','event'])[['dOpen','dCtrl','dDiff']].mean().reset_index()
    prim = []
    for m,lab in [('dOpen','open_raw'),('dCtrl','control_raw'),('dDiff','difference')]:
        x = W[W.g=='rain'][m]; y = W[W.g=='dry'][m]
        prim.append(dict(metric=lab, rain_mean=round(float(x.mean()),2), dry_mean=round(float(y.mean()),2),
                         n_rain=int(len(x)), n_dry=int(len(y)), mwu=round(float(stats.mannwhitneyu(x,y).pvalue),4),
                         welch=round(float(stats.ttest_ind(x,y,equal_var=False).pvalue),4)))
    timing = dict(bins=bins, primary=prim, dry_sd=round(float(W[W.g=='dry'].dDiff.std()),2))
except Exception as ex:
    timing = dict(error=str(ex))

# ---------------------------------------------------------------- raw VV response by site (windows)
def rawload(df):
    s = df[(df.sensor=='S1')&(df.n_before>0)&(df.n_after>0)].copy(); s['dVV'] = s.VV_a-s.VV_b; return s.dropna(subset=['dVV'])
Rr_ = rawload(dfR); Rr_ = Rr_[Rr_.event!='E07']; Pr_ = rawload(dfP)
site_resp = []
for s in ['OPEN_ALAIN','CTRL_DESERT','ALAIN_OASIS','QATTARA','CTRL_URBAN','FAHIDI','OPEN_DUBAI']:
    r = Rr_[Rr_.site==s].groupby('event').dVV.mean(); p = Pr_[Pr_.site==s].groupby('event').dVV.mean()
    site_resp.append(dict(site=s, rain_mean=round(float(r.mean()),2), n_rain=int(len(r)), positive=int((r>0).sum()),
                          dry_mean=round(float(p.mean()),2), n_dry=int(len(p)), p=round(float(stats.mannwhitneyu(r,p).pvalue),3)))

# ---------------------------------------------------------------- baselines (pre-rain medians over all runs)
alld = pd.concat([dfR,dfP], ignore_index=True)
s2b = alld[(alld.sensor=='S2')&(alld.n_before>0)].groupby('site')[['B11_b','NDVI_b']].median()
s1b = alld[(alld.sensor=='S1')&(alld.n_before>0)].groupby('site')[['VV_b']].median()
baselines = [dict(site=s, vv=round(float(s1b.loc[s,'VV_b']),2), b11=round(float(s2b.loc[s,'B11_b']),3), ndvi=round(float(s2b.loc[s,'NDVI_b']),3)) for s in WKT]

out = dict(
  meta=dict(version='v1', generated=dt.date.today().isoformat(), period='2017-01-01 to 2026-10-31',
            note='All figures computed from the project CSV files by build_platform_data.py. No simulated values.'),
  sites=[dict(id=k, polygon=v, centroid=[round(float(np.mean([p[1] for p in v])),5), round(float(np.mean([p[0] for p in v])),5)]) for k,v in WKT.items()],
  events=events, window=window, timing=timing, site_response=site_resp, baselines=baselines,
  coherence=dict(
    qattara_pairs=[dict(pair='2018-04-08..04-20',inside=0.35,urban=0.75),dict(pair='2018-08-18..08-30',inside=0.46,urban=0.81),
                   dict(pair='2018-11-10..11-22',inside=0.41,urban=0.80),dict(pair='2019-02-02..02-14',inside=0.44,urban=0.80),
                   dict(pair='2019-06-26..07-08',inside=0.38,urban=0.76),dict(pair='2019-10-12..10-24',inside=0.47,urban=0.78)],
    fahidi_pairs=[dict(pair='2025-01-13..01-25',box=0.94,wide=0.81),dict(pair='2026-06-08..07-02',box=0.90,wide=0.74),
                  dict(pair='2026-10-18..11-05',box=0.92,wide=0.78)],
    source='project report, sections 5.3 and 5.4'))
import os; os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
json.dump(out, open(a.out,'w',encoding='utf-8'), ensure_ascii=False, indent=1)
# re-embed the data into index.html (so the page also works when opened by double-click)
tpl = 'index.template.html'
if os.path.exists(tpl):
    html = open(tpl, encoding='utf-8').read().replace('/*EMBEDDED_DATA*/', json.dumps(out, ensure_ascii=False).replace('</','<\\/'))
    open('index.html','w',encoding='utf-8').write(html); print('rebuilt index.html')
print('wrote', a.out, '| window VV:', window['rain_mean'], 'vs', window['placebo_mean'], '| timing:', 'ok' if 'bins' in timing else timing)
