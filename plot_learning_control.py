"""Recreate the V4 comparison figure (requires matplotlib)."""
import gzip,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
def read(name):
    with gzip.open(ROOT/'results'/'learning_control'/f'{name}.json.gz','rt') as f:
        return json.load(f)['aggregate']
s,t=read('adaptive_full'),read('planning_full')
fig,axes=plt.subplots(1,2,figsize=(11,5.8),layout='constrained')
for ax,d,names,labels,title in [
    (axes[0],s,['shuffled_context','frozen_context','adaptive_context','uniform','ucb'],
     ['Shuffled contextual','Frozen contextual','Adaptive contextual','Uniform','UCB'],'Historical reward learning'),
    (axes[1],t,['plan_frozen','plan_adaptive','plan_supported','greedy_surface','oracle_dev','oracle_test'],
     ['Frozen planner','Adaptive planner','Supported planner','Greedy surface','Validation oracle*','Test oracle*'],'Remaining-budget planning')]:
    vals=[100*d[k]['final'] if 'final' in d[k] else 100*d[k]['test_curve'][-1] for k in names]
    bars=ax.barh(labels,vals,color=['#8c9ba3' if 'oracle' not in k else '#e0e0e0' for k in names],edgecolor='#333333',linewidth=.5)
    for b,v in zip(bars,vals):ax.text(v+.35,b.get_y()+b.get_height()/2,f'{v:.2f}',va='center',fontsize=9)
    ax.set_xlim(0,57);ax.set_xlabel('Final balanced accuracy (%)');ax.set_title(title,loc='left',fontweight='bold',fontsize=11)
    ax.invert_yaxis();ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
fig.suptitle('MonTree: 12 fold-seeds; 216 training labels + 288 validation labels per policy',fontsize=11)
fig.supxlabel('* Retrospective diagnostics, not eligible policies.',fontsize=9)
fig.savefig(ROOT/'figures'/'learning_control_v4.png',dpi=170)
