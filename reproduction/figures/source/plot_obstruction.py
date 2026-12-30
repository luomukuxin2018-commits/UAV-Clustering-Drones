"""Figure 8. Frozen original-policy outputs only, 30-step non-overlapping means."""
from pathlib import Path
import numpy as np
import gzip,json,csv
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
here=Path(__file__).resolve().parents[1]
src=here.parent/'R1_闭环与400架压力_本地补实验_20261221'
with (src/'stress_windows.csv').open(encoding='utf-8-sig') as stream: rows=list(csv.DictReader(stream))
data={}
for arm in ['TRrs','LRc']:
    for mode in ['base','strong']:
        vals=[]
        sub=[r for r in rows if r['arm']==arm and r['motion']=='M2' and r['profile']==mode and r['phase']=='on']
        assert len(sub)==len(set(r['case'] for r in sub))==6
        for r in sub:
            f=src/'stress_raw'/r['case']/(arm+'_'+mode+'.json.gz')
            v=np.array(json.loads(gzip.decompress(f.read_bytes()))['served'])/4
            assert abs(v[300:900].mean()-float(r['A']))<1e-7
            vals.append(v.reshape(40,30).mean(axis=1))
        data[arm,mode]=(np.mean(vals,axis=0),np.mean([float(r['migration']) for r in sub]))
colors={'TRrs':'#BD4A12','LRc':'#245F8C'}
plt.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','axes.linewidth':.7,'font.size':9.7,
                    'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#737f88',
                    'xtick.color':'#283541','ytick.color':'#283541','text.color':'#152d3c'})
(here/'figures').mkdir(exist_ok=True)
for lang in ('en',):
    zh=lang=='zh'
    font=FontProperties(family='DejaVu Sans',size=10.7)
    fig,(a,b)=plt.subplots(1,2,figsize=(8,3.32),gridspec_kw={'width_ratios':[2.09,1]})
    fig.subplots_adjust(left=.058,right=.985,top=.72,bottom=.185,wspace=.195)
    for ax in (a,b):
        ax.set_axisbelow(True)
        ax.grid(axis='y',lw=.55,color='#D6E3EB')
        ax.tick_params(length=3,pad=3)
    a.axvspan(300,900,lw=0,facecolor='#EAF0F4',zorder=-1)
    for i,(k,c) in enumerate(colors.items()):
        a.plot(np.arange(15.5,1200,30),data[k,'base'][0],lw=1.28,ls=(0,(4,2.5)),color=c)
        a.plot(np.arange(15.5,1200,30),data[k,'strong'][0],lw=1.98,color=c,marker='o' if i==0 else 's',ms=3.1)
        xs=np.arange(2)+.175*(2*i-1)
        m=[data[k,h][1] for h in ('base','strong')]
        b.bar(xs,m,width=.30,color=c)
        for xx,val in zip(xs,m):
            b.text(xx,val+.15,f'{val:.2f}',color=c,fontsize=10.0,fontweight="bold",ha='center')
    a.set_xlim(0,1200)
    a.set_ylim(40,103)
    for edge in (300,900):a.axvline(edge,color='#95AFC1',lw=.7,ls=(0,(2,2)),zorder=0)
    a.text(600,45.3,'屏障开启时段' if zh else 'Barrier interval',ha='center',color='#425D71',fontproperties=font,fontsize=9.4)
    a.set_yticks([40,55,70,85,100])
    a.set_xticks([0,300,600,900,1200])
    a.set_xlabel('时间（秒）' if zh else 'Time (s)',fontproperties=font,labelpad=1)
    a.set_title('(a)  合格率随时间变化（%）' if zh else '(a)  Compliance over time (%)',fontproperties=font,loc='left',pad=7,fontweight='bold')
    b.set_title('(b)  平均迁移量（架/步）' if zh else '(b)  Migrations per step',fontproperties=font,loc='left',pad=7,fontweight='bold')
    b.set_xticks([0,1],['无屏障','有屏障'] if zh else ['No barriers','Barriers'],fontproperties=font)
    b.set_ylim(0,9.7)
    b.set_yticks([0,2,4,6,8])
    b.set_xlim(-.5,1.5)
    handles=[Line2D([],[],lw=1.9,marker=m,markersize=4,color=c,label=k) for (k,c),m in zip(colors.items(),['o','s'])]
    handles+=[Line2D([],[],color='#343e48',lw=1.4,ls='--',label='无屏障' if zh else 'No barriers'),
              Line2D([],[],color='#343e48',lw=1.8,label='第 301–900 步有屏障' if zh else 'Barriers at steps 301–900')]
    fig.legend(handles=handles,ncol=4,loc='upper center',frameon=False,prop=font,columnspacing=1.8,handletextpad=.6)
    fig.savefig(here/'figures'/('fig8_'+lang+'.pdf'),metadata={'CreationDate':None})
    plt.close(fig)
(here/'source/obstruction_values.json').write_text(json.dumps({k+'-'+c:[arr.tolist(),m] for (k,c),(arr,m) in data.items()},indent=1))
print('Minimum plotted compliance',min(min(y[0]) for y in data.values()))
