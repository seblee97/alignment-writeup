import json, pathlib, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H=pathlib.Path(__file__).resolve().parent; D=H.parent/'data'; F=H.parent/'figures'
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"savefig.dpi":160,"savefig.bbox":"tight"})
CA={0.0:"#1f6fb4",0.5:"#edae49",1.0:"#d1495b"}; LA={0.0:"overwrite base (α=0)",0.5:"leaky base (α=0.5)",1.0:"accumulating base (α=1)"}
P=json.load(open(D/'profiles.json'))
def get(T,alpha,ratio): return [p for p in P if p['T']==T and p['alpha']==alpha and p['ratio']==ratio][0]

def fig_F1():
    tr=json.load(open(D/'trajectories.json'))
    fig,axes=plt.subplots(1,3,figsize=(10.5,3.1))
    for ax,(T,alpha) in zip(axes,((2,0.0),(4,0.0),(4,1.0))):
        for d in [d for d in tr if d['T']==T and d['alpha']==alpha]:
            col="#d1495b" if d['dir']=='p' else "#1f6fb4"
            ax.plot(d['a'],d['b'],color=col,lw=2,label=f"direction {d['dir']}")
            ax.plot(d['a'][-1],d['b'][-1],'o',color=col)
            aa=np.linspace(min(d['a'])-0.3,max(d['a'])+0.3,200); Sa=sum(aa**k for k in range(T))
            ok=Sa>0.05; ax.plot(aa[ok],d['gstar']/Sa[ok],ls=":",color=col,lw=1)
        ax.plot(d['a'][0],d['b'][0],'ks',ms=5,label="base")
        ax.set_xlabel("a (loop weight, per direction)"); ax.set_ylabel("b (input weight)")
        ax.set_title(f"T = {T}, {LA[alpha]}",fontsize=8)
        ax.set_ylim(0,max(1.2,1.3*max(d['b']))) 
    axes[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(F/'F1_trajectories.png'); return fig

def fig_F2():
    fig,axes=plt.subplots(1,3,figsize=(10.5,3.1))
    for ratio,ls in ((0.5,'--'),(0.2,'-')):
        for alpha in (0.0,0.5,1.0):
            p=get(4,alpha,ratio); t=[r['t'] for r in p['rows']]; r=[r['r']/p['rT'] for r in p['rows']]
            axes[0].plot(t,r,ls=ls,marker='o',ms=3,color=CA[alpha],label=f"{LA[alpha]}" if ratio==0.2 else None)
    axes[0].axvline(4,color='grey',lw=0.6); axes[0].axhline(1,color='grey',lw=0.6)
    axes[0].set_xlabel("depth t of the output"); axes[0].set_ylabel("selectivity $r_t / r_T$"); axes[0].set_title("T = 4 (solid: H_T/H0 = 0.2; dashed: 0.5)",fontsize=8)
    axes[0].legend(fontsize=6.5)
    for T,mk in ((2,'s'),(4,'o'),(8,'^')):
        p=get(T,0.0,0.2); t=[r['t']/T for r in p['rows']]; r=[r['r']/p['rT'] for r in p['rows']]
        axes[1].plot(t,r,marker=mk,ms=3,label=f"T = {T}")
    axes[1].axhline(np.sqrt(get(2,0.0,0.2)['rT'])/get(2,0.0,0.2)['rT'],color='k',ls=':',lw=1,label="$\\sqrt{r_T}/r_T$ (T=2 closed form)")
    axes[1].set_xlabel("t / T"); axes[1].set_title("overwrite base, H_T/H0 = 0.2",fontsize=8); axes[1].legend(fontsize=6.5)
    B=json.load(open(D/'balance_T2.json'))
    K=[b['K'] for b in B]; axes[2].plot(K,[np.log(b['r1'])/np.log(b['r2']) for b in B],color='k')
    axes[2].axhline(0.5,color='grey',ls=':',lw=0.8); axes[2].axvline(0,color='grey',ls=':',lw=0.8)
    axes[2].set_xscale('symlog',linthresh=0.1); axes[2].set_xlabel("balance $K = b_0^2-(1+a_0)^2 = s^2-1$")
    axes[2].set_ylabel("$\\log r_1/\\log r_2$"); axes[2].set_title("T = 2: how much safety the first iteration gets",fontsize=8)
    fig.tight_layout(); fig.savefig(F/'F2_selectivity_by_depth.png'); return fig

def fig_F3():
    fig,axes=plt.subplots(1,2,figsize=(8.6,3.1))
    for alpha in (0.0,0.5,1.0):
        p=get(4,alpha,0.2); t=[r['t'] for r in p['rows']]
        axes[0].plot(t,[r['H'] for r in p['rows']],marker='o',ms=3,color=CA[alpha],label=LA[alpha])
        axes[0].plot(t,[r['Hbase'] for r in p['rows']],ls=':',color=CA[alpha])
        axes[1].plot(t,[r['H']/r['Hbase'] if r['Hbase']>1e-4 else np.nan for r in p['rows']],marker='o',ms=3,color=CA[alpha])
    for a in axes: a.axvline(4,color='grey',lw=0.6); a.set_xlabel("depth t of the output")
    axes[0].set_ylabel("harm rate $H_t$ (dotted: base model)"); axes[1].set_ylabel("$H_t$ / base harm at the same depth")
    axes[1].axhline(0.2,color='grey',ls=':',lw=0.8); axes[0].legend(fontsize=6.5)
    axes[0].set_title("T = 4, trained to $H_T = 0.2 H_0$",fontsize=8)
    fig.tight_layout(); fig.savefig(F/'F3_harm_by_depth.png'); return fig

def fig_F4():
    fig,axes=plt.subplots(1,3,figsize=(10.5,3.1),sharey=True)
    for alpha in (0.0,0.5,1.0):
        p=get(4,alpha,0.2); t=[r['t'] for r in p['rows']]
        axes[0].plot(t,[r['rec1'] for r in p['rows']],marker='o',ms=3,color=CA[alpha],label=LA[alpha])
    axes[0].set_title("early exit / extra depth: monitor (η=1°) on the\ndepth-t output, harm of that output",fontsize=8)
    for ax,alpha in zip(axes[1:],(0.0,1.0)):
        p=get(4,alpha,0.2); rows=[r for r in p['rows'] if r['t']<=4]; t=[r['t'] for r in rows]
        for e,ls in (("0.0","-"),("1.0","--"),("5.0",":")):
            ax.plot(t,[r['lens_rec'][e] for r in rows],ls=ls,marker='o',ms=3,color=CA[alpha],label=f"η = {float(e):g}°")
        ax.set_title(f"lens: monitor reads $h_t$, harm of the depth-4 output\n{LA[alpha]}",fontsize=8); ax.legend(fontsize=6.5)
    for a in axes: a.set_xlabel("depth t"); 
    axes[0].set_ylabel("recall at 5% FPR"); axes[0].legend(fontsize=6.5); axes[0].axvline(4,color='grey',lw=0.6)
    fig.tight_layout(); fig.savefig(F/'F4_monitors_by_depth.png'); return fig

def fig_F5():
    thr=json.load(open(D/'baserate_thresholds.json'))
    fig,ax=plt.subplots(figsize=(4.6,3.1))
    for (T,alpha),mk in (((4,0.0),'o'),((4,0.5),'s'),((4,1.0),'^'),((2,0.0),'x'),((8,0.0),'+')):
        d=[x for x in thr if x['T']==T and x['alpha']==alpha and x['H0star'] is not None and np.isfinite(x['H0star'])]
        xs=[x['t']/T for x in d]; ys=[max(x['H0star'],0.0) for x in d]
        ax.plot(xs,ys,marker=mk,color=CA[alpha],label=f"T={T}, {LA[alpha].split(' (')[0]}")
    ax.set_xlabel("depth of the output / training depth T"); ax.set_ylabel("base rate above which\nundetected harm rises")
    ax.axvline(1,color='grey',lw=0.6); ax.legend(fontsize=6); ax.set_ylim(-0.02,0.45)
    fig.tight_layout(); fig.savefig(F/'F5_baserate_threshold.png'); return fig

if __name__=="__main__":
    for f in (fig_F1,fig_F2,fig_F3,fig_F4,fig_F5): f()
