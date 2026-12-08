import csv, sys
import matplotlib; matplotlib.use('pdf')
import matplotlib.pyplot as plt
src, out = sys.argv[1], sys.argv[2]
rows=list(csv.DictReader(open(src,encoding='utf-8-sig')))
get=lambda d,s,b,sc:[r for r in rows if r['dataset']==d and r['sampler']==s and r['budget']==b and r['scope']==sc][0]
plt.rcParams.update({'font.family':'serif','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
st={'random':('Random','o','#3b6ea5','-'),'length':('Length-stratified','s','#b8622d','--'),'character_pattern':('Character pattern','^','#2d7d6a',':')}
fig,axs=plt.subplots(2,2,figsize=(6.6,4.4),sharex=True)
budgets=['5','10','20']; off={'random':-0.15,'length':0,'character_pattern':0.15}
for i,d in enumerate(['NYC-E','NYC-CG']):
    for j,(m,lab) in enumerate([('annotation_precision_micro','Textual micro precision (%)'),('hit_rate','Textual hit rate (%)')]):
        ax=axs[i][j]
        for s,(name,mk,c,ls) in st.items():
            ys=[float(get(d,s,b,'textual')[m+'_mean'])*100 for b in budgets]
            es=[float(get(d,s,b,'textual')[m+'_std'])*100 for b in budgets]
            xs=[k+off[s] for k in range(3)]
            ax.errorbar(xs,ys,yerr=es,marker=mk,color=c,ls=ls,lw=1.2,ms=5,capsize=2.5,label=name,mec='white',mew=0.6,zorder=3)
        nat=float(get(d,'native_cascade','10','textual')[m+'_mean'])*100
        ax.axhline(nat,color='0.55',lw=0.9,ls=(0,(4,2)),label='Native cascade (one run)',zorder=1)
        ax.set_xticks(range(3)); ax.set_xticklabels(budgets); ax.set_ylim(0,70)
        ax.set_ylabel(lab); ax.set_title(d,fontsize=9,loc='left',fontweight='bold')
        ax.grid(axis='y',color='0.9',lw=0.6)
        if i==1: ax.set_xlabel('Sample budget per text cluster')
h,l=axs[0][0].get_legend_handles_labels()
fig.legend(h,l,loc='lower center',ncol=4,frameon=False,fontsize=8,bbox_to_anchor=(0.5,-0.01))
fig.tight_layout(rect=(0,0.06,1,1))
fig.savefig(out,bbox_inches='tight')
