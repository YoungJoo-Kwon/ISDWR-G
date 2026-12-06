import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).parent
c=json.loads((p/'config.json').read_text()); dt=c['simulation']['dt_hours']; folder=p/'results'/c['team']['allocation']
rows=list(csv.DictReader((folder/'individual.csv').open(encoding='utf-8-sig'))); out=[]
fig,ax=plt.subplots(figsize=(10,5)); fig2,ax2=plt.subplots(figsize=(10,5))
for m in c['members']:
 r=[z for z in rows if z['member']==m['id']]; t=np.array([float(z['hour']) for z in r]); w=np.array([float(z['rate']) for z in r]); work=np.array([float(z['work']) for z in r]); h=np.diff(t); wh=np.sum(work[:-1]*h); P=float(r[-1]['P']); out.append(dict(member=m['id'],role=m['role'],Wmax=m['Wmax'],alpha_S=m['alpha_S'],work_hours=wh,mean_work_rate=P/wh,utilization=P/wh/m['Wmax'],cumulative=P,peak_B=max(float(z['B']) for z in r),end_B=float(r[-1]['B'])))
 days=np.arange(c['simulation']['days']); daily=np.array([np.sum(w[:-1][(t[:-1]>=d*24)&(t[:-1]<(d+1)*24)]*h[(t[:-1]>=d*24)&(t[:-1]<(d+1)*24)]) for d in days]); hours=np.array([np.sum(work[:-1][(t[:-1]>=d*24)&(t[:-1]<(d+1)*24)]*h[(t[:-1]>=d*24)&(t[:-1]<(d+1)*24)]) for d in days]); avg=np.divide(daily,hours,out=np.full_like(daily,np.nan),where=hours>0); ax.plot(days[hours>0]+1,avg[hours>0],marker='.',label=m['id']); ax2.plot(days+1,np.cumsum(daily),label=m['id'])
for f,a,y,name in [(fig,ax,'Mean work-hour rate','daily_rates.png'),(fig2,ax2,'Cumulative output','cumulative.png')]:
 a.set(xlabel='Simulation day',ylabel=y);a.legend(ncol=5);a.grid(alpha=.2);f.tight_layout();f.savefig(p/'results'/name,dpi=150);plt.close(f)
with (p/'results'/'member_summary.csv').open('w',newline='') as f:
 wr=csv.DictWriter(f,fieldnames=list(out[0]));wr.writeheader();wr.writerows(out)
print(*out,sep='\n');print('total',sum(z['cumulative'] for z in out),'hours',out[0]['work_hours'])
