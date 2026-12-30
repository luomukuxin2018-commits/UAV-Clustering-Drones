"""Original 2-D scenario diagram: constrained clustering and regional maintenance.

The worked example is a hand-constructed graph, not an experimental result.
Reference figures inform visual organization only; all artwork is original.
"""
from pathlib import Path
import importlib.util
import json
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.path import Path as MPath
from matplotlib.patches import PathPatch, Polygon, Circle, FancyBboxPatch, FancyArrowPatch, Arc
from matplotlib.transforms import Affine2D

HERE=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'sans-serif','font.size':8,'svg.fonttype':'none',
                     'pdf.fonttype':42,'mathtext.fontset':'dejavusans','axes.unicode_minus':False})
INK='#112D42';MUTED='#455F72';RED='#B52622';REGION='#8D5A30'
COL=['#14618B','#B64A13','#047564']
FILL=['#E8F3F9','#FDEFE4','#E6F5F1']
OUTLINE=['#70A5C0','#D8925F','#68AE9F']
POS={1:(100,115),2:(45,65),3:(45,165),4:(135,50),5:(165,160),6:(230,130),
     7:(355,115),8:(285,95),9:(320,45),10:(420,60),11:(415,170),12:(350,220),
     13:(240,415),14:(300,350),15:(165,360),16:(155,450),17:(300,465),18:(360,440)}
EDGES=[(1,2),(1,3),(1,4),(1,5),(5,6),(7,8),(7,9),(7,10),(7,11),(11,12),
       (13,14),(13,15),(13,16),(13,17),(17,18),(6,8),(12,14)]
OLD=[set(range(1,7)),set(range(7,13)),set(range(13,19))]
NEW=[set(range(1,6)),set(range(6,13)),set(range(13,19))]
HEADS=[1,7,13]
FAIL=(5,6)
B1=[(13,55),(110,8),(169,14),(202,70),(254,100),(260,148),(205,185),(132,208),(30,200),(11,130)]
B1_NEW=[(13,55),(110,8),(169,14),(197,80),(195,174),(170,205),(80,208),(25,185),(11,130)]
B2=[(270,50),(320,8),(425,13),(461,65),(459,180),(386,252),(323,254),(283,199),(267,147)]
B2_NEW=[(270,50),(320,8),(425,13),(461,65),(459,180),(386,252),(323,254),
        (283,199),(232,174),(209,145),(209,111),(247,83)]
B3=[(129,336),(195,320),(294,316),(334,350),(395,410),(391,470),(310,505),(170,496),(123,460),(119,392)]

def smooth(points):
    p=np.array(points,float);v=[p[0]];c=[MPath.MOVETO]
    for i in range(len(p)):
        a,b,d,e=p[(i-1)%len(p)],p[i],p[(i+1)%len(p)],p[(i+2)%len(p)]
        v.extend([b+(d-a)/6,d-(e-b)/6,d]);c.extend([MPath.CURVE4]*3)
    v.append(p[0]);c.append(MPath.CLOSEPOLY)
    return MPath(v,c)

def txt(ax,x,y,s,fs=8,color=INK,ha='center',weight='normal',**kwargs):
    return ax.text(x,y,s,fontsize=fs,color=color,ha=ha,va='center',weight=weight,zorder=30,**kwargs)

def line(ax,p,q,color,lw=.65,dash=None,gap=18,z=4):
    p=np.array(p,float);q=np.array(q,float);u=(q-p)/np.linalg.norm(q-p)
    a=p+u*gap;b=q-u*gap
    ax.plot([a[0],b[0]],[a[1],b[1]],color=color,lw=lw,ls=dash or '-',
            solid_capstyle='round',dash_capstyle='round',zorder=z)

def uav(ax,x,y,col,head=False,scale=1,angle=0):
    """Flat fixed-wing UAV silhouette, legible at journal panel scale."""
    tr=Affine2D().scale(scale).rotate_deg(angle).translate(x,y)+ax.transData
    points=[(0,-23),(3.4,-18),(4.2,-6),(24,5),(24,9),(4,4),(3.4,15),(10,20),
            (10,23),(0,19),(-10,23),(-10,20),(-3.4,15),(-4,4),(-24,9),(-24,5),
            (-4.2,-6),(-3.4,-18)]
    ax.add_patch(Polygon(points,closed=True,transform=tr,fc=col if head else '#FFFFFF',
                         ec=col,lw=.97 if head else .80,joinstyle='round',zorder=12))
    ax.add_patch(Polygon([(-1.4,-14),(1.4,-14),(1.7,-5),(-1.7,-5)],closed=True,
                         transform=tr,fc='white' if head else col,ec='none',zorder=13))
    if head:
        ax.add_patch(Circle((14,-18),3.2,transform=tr,fc=col,ec='none',zorder=13))

def metrics(groups,edges):
    result=[]
    for members,head in zip(groups,HEADS):
        g={u:set() for u in members}
        for u,v in edges:
            if u in members and v in members:g[u].add(v);g[v].add(u)
        sums={};radii={}
        for r in members:
            d={r:0};q=[r]
            for u in q:
                for v in g[u]:
                    if v not in d:d[v]=d[u]+1;q.append(v)
            sums[r]=sum(d.values()) if len(d)==len(members) else math.inf
            radii[r]=max(d.values()) if len(d)==len(members) else math.inf
        eligible=[u for u in members if radii[u]<=2]
        chosen=min(eligible,key=lambda u:(sums[u],u)) if eligible else None
        result.append({'members':sorted(members),'size':len(members),'head':head,
                       'radius':radii[head] if math.isfinite(radii[head]) else None,
                       'sum_hops':sums[head] if math.isfinite(sums[head]) else None,
                       'legal':5<=len(members)<=7 and radii[head]<=2,'selected_head':chosen})
    return result

def validate():
    after_edges=[e for e in EDGES if e!=FAIL]
    result={'parameters':{'L':5,'U':7,'H':2},'initial':metrics(OLD,EDGES),
            'damaged':metrics(OLD,after_edges),'repaired':metrics(NEW,after_edges),
            'failed_edge':FAIL,'migration_count':1,'changed_UAV':6,
            'coordinate_invariant':True,'added_radio_links':[]}
    assert all(x['legal'] and x['head']==x['selected_head'] for x in result['initial'])
    assert not result['damaged'][0]['legal']
    assert all(x['legal'] for x in result['damaged'][1:])
    assert all(x['legal'] and x['head']==x['selected_head'] for x in result['repaired'])
    (HERE/'topology_validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')

def draw_panel(ax,offset,stage,zh):
    ox,oy=offset
    def p(node):x,y=POS[node];return (ox+x,oy+y)
    groups=NEW if stage==2 else OLD
    boundaries=[B1_NEW,B2_NEW,B3] if stage==2 else [B1,B2,B3]
    if stage==1:
        ax.add_patch(FancyBboxPatch((ox-3,oy-8),495,306,boxstyle='round,pad=0,rounding_size=12',
                                   ec=REGION,fc='#FFFDFA',lw=.85,ls=(0,(4,3)),zorder=0))
        txt(ax,ox+246,oy-34,r'$\Omega=C_1\cup C_2$',8.5,color=REGION)
    for j,b in enumerate(boundaries):
        patch=PathPatch(smooth(b),fc=FILL[j],ec=OUTLINE[j],lw=.65,zorder=1,
                        transform=Affine2D().translate(ox,oy)+ax.transData)
        ax.add_patch(patch)
    group_of={u:j for j,g in enumerate(groups) for u in g}
    for u,v in EDGES:
        if stage>0 and (u,v)==FAIL:continue
        j,k=group_of[u],group_of[v]
        if j==k:
            color=COL[j];lw=.88
            if stage==0 and (u,v) in [(1,5),(5,6)]:lw=1.42
            if stage==2 and (u,v) in [(6,8),(7,8)]:lw=1.42
            line(ax,p(u),p(v),color,lw=lw,gap=20)
        else:line(ax,p(u),p(v),'#576A7A',lw=.7,dash=(0,(3,2.7)),gap=20)
    if stage==1:
        a=np.array(p(5));b=np.array(p(6));mid=(a+b)/2;u=(b-a)/np.linalg.norm(b-a)
        line(ax,a,mid-u*9,RED,lw=1.0,gap=0)
        line(ax,mid+u*9,b,RED,lw=1.0,gap=0)
        ax.plot([mid[0]-7,mid[0]+7],[mid[1]-7,mid[1]+7],color=RED,lw=1.1,zorder=9)
        ax.plot([mid[0]-7,mid[0]+7],[mid[1]+7,mid[1]-7],color=RED,lw=1.1,zorder=9)
        txt(ax,ox+89,oy+276,'受损' if zh else 'Damaged',7.4,color=RED)
    # The halo follows the same UAV across the three snapshots.
    vx,vy=p(6)
    ax.add_patch(Circle((vx,vy),23,fc="white",ec=COL[group_of[6]],lw=.85,ls=(0,(2,1)),zorder=3))
    for u in range(1,19):
        j=group_of[u];x,y=p(u)
        uav(ax,x,y,COL[j],head=u in HEADS,scale=.82 if u in HEADS else .68,
            angle={2:-12,3:-5,4:10,5:-10,6:6,8:-8,9:8,10:10,11:-4,12:4,
                   14:8,15:-8,16:-4,17:10,18:10}.get(u,0))
    for j,h in enumerate(HEADS):
        hx,hy=p(h)
        txt(ax,hx+(20 if j==1 else 0),hy+32,rf'$h_{j+1}$',8,color=COL[j])
    vx,vy=p(6)
    txt(ax,vx+6,vy+33,r'$v$',8.6,color=group_of[6] and COL[1] or COL[0],weight='bold')
    if stage==0:
        txt(ax,ox+175,oy+100,'2 跳' if zh else '2 hops',7.0,color=COL[0],
            bbox=dict(fc=FILL[0],ec='none',pad=.6))
    if stage==2:
        txt(ax,ox+222,oy+224,r'$v: C_1\rightarrow C_2$',7.6,color=COL[1])
    for j,(x,y) in enumerate([(89,241),(405,277),(242,533)]):
        s=rf'$C_{j+1}$'+('：' if zh else ': ')+str(len(groups[j]))+(' 架' if zh else ' UAVs')
        txt(ax,ox+x,oy+y,s,8.25,color=COL[j],weight="bold")
    if stage>0:
        txt(ax,ox+240,oy+566,'成员与簇头均不变' if zh else 'Membership and head unchanged',7.1,color=MUTED)

def ground_station(ax,x,y):
    # A small line-art laptop denotes the single ground-station controller.
    ax.add_patch(FancyBboxPatch((x-23,y-19),46,30,boxstyle='round,pad=0,rounding_size=2',
                              fc='white',ec=INK,lw=.7,zorder=5))
    ax.add_patch(Polygon([(x-23,y+11),(x+23,y+11),(x+30,y+20),(x-30,y+20)],
                         fc='#E7EDF1',ec=INK,lw=.7,zorder=5))
    for xx,yy in [(-13,-10),(9,-11),(-3,3)]:
        ax.add_patch(Circle((x+xx,y+yy),2.3,fc=COL[0],ec='none',zorder=6))
    line(ax,(x-13,y-10),(x+9,y-11),MUTED,.6,gap=0,z=5)
    line(ax,(x-13,y-10),(x-3,y+3),MUTED,.6,gap=0,z=5)
    line(ax,(x-3,y+3),(x+9,y-11),MUTED,.6,gap=0,z=5)

def draw(lang):
    zh=lang=='zh'
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','Arial'] if zh else ['Arial','DejaVu Sans']
    fig=plt.figure(figsize=(180/25.4,105/25.4),facecolor='white')
    ax=fig.add_axes([0,0,1,1]);ax.set_xlim(0,1668);ax.set_ylim(973,0);ax.axis('off')
    xs=[28,578,1128]
    titles=['初始分簇','链路断开','区域修复后'] if zh else ['Initial clustering','Link break','After regional repair']
    subtitles=['三个簇均满足约束','受损簇与相邻簇组成区域','延迟后复查并安装'] if zh else [
        'All three clusters are legal','Repair region and failed link','Rechecked at installation']
    for i,x in enumerate(xs):
        txt(ax,x+240,36,f'({chr(97+i)})  '+titles[i],9.7,weight='bold')
        txt(ax,x+240,80,subtitles[i],7.7,color=MUTED)
        draw_panel(ax,(x,162),i,zh)
    # Small transition arrows; the full computation/install timing is stated below.
    for x in [550,1100]:
        ax.add_patch(FancyArrowPatch((x-17,408),(x+17,408),arrowstyle='-|>',
                                    mutation_scale=11,lw=1.3,color='#344E62',zorder=20))
    # Compact shared explanatory strip, outside the three air-network scenes.
    ax.add_patch(FancyBboxPatch((36,774),1596,126,boxstyle='round,pad=0,rounding_size=12',fc='#F2F6F9',ec='none',zorder=0))
    line(ax,(48,773),(1620,773),'#D9E1E6',.6,gap=0)
    txt(ax,60,818,'示例约束' if zh else 'Illustrative constraints',8.0,ha='left',weight='bold')
    txt(ax,60,861,r'$L=5,\quad U=7,\quad H=2$',8.8,ha='left')
    ground_station(ax,590,833)
    txt(ax,642,807,'控制器计算区域修复' if zh else 'The ground station computes a regional repair',8,ha='left',weight='bold')
    txt(ax,642,850,'计算延迟之后，全部新簇在当前拓扑上满足约束才安装。' if zh else
        'After the delay, install the repair only if every new cluster is legal on the current graph.',7.55 if zh else 7.15,ha='left')
    # Role and edge legend. Node v is a persistent identity across all panels.
    uav(ax,113,930,INK,scale=.66);txt(ax,146,930,'成员' if zh else 'Member',7.5,ha='left')
    uav(ax,345,930,COL[0],head=True,scale=.66);txt(ax,378,930,'簇头' if zh else 'Head',7.5,ha='left')
    line(ax,(624,930),(674,930),COL[0],.8,gap=0);txt(ax,690,930,'簇内链路' if zh else 'Intra-cluster link',7.5,ha='left')
    line(ax,(1020,930),(1070,930),'#576A7A',.75,(0,(3,2.7)),gap=0);txt(ax,1086,930,'簇间链路' if zh else 'Inter-cluster link',7.5,ha='left')
    ax.plot([1453,1467],[923,937],color=RED,lw=1);ax.plot([1453,1467],[937,923],color=RED,lw=1)
    txt(ax,1483,930,'断开的链路' if zh else 'Broken link',7.5,ha='left')
    base=HERE.parent/'figures'/f'fig5-3_{lang}.pdf'
    fig.savefig(base,facecolor='white',metadata={'CreationDate':None})
    plt.close(fig)
if __name__=='__main__':
    validate()
    (HERE.parent/'figures').mkdir(exist_ok=True)
    draw('en')
