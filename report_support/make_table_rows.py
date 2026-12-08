import csv, sys
src=sys.argv[1]; outdir=sys.argv[2]
rows=list(csv.DictReader(open(src,encoding='utf-8-sig')))
def g(d,s,b,sc): return [r for r in rows if r['dataset']==d and r['sampler']==s and r['budget']==b and r['scope']==sc][0]
N={'random':'Random','length':'Length-stratified','character_pattern':'Character pattern'}
def pm(r,m,sd=True):
    v=float(r[m+'_mean'])*100
    s=r[m+'_std']
    return f"{v:.2f} $\\pm$ {float(s)*100:.2f}" if sd and s else f"{v:.2f}"
# main pooled table
L=[]
for s in ['random','length','character_pattern']:
    for b in ['5','10','20']:
        r=g('ALL',s,b,'overall')
        L.append(f"{N[s] if b=='5' else ''} & {b} & {pm(r,'column_coverage')} & {pm(r,'annotation_precision_micro')} & {pm(r,'hit_rate')} & {float(r['predicted_types_mean']):.1f} & {float(r['total_tokens_mean']):,.0f} & {float(r['llm_calls_mean']):.1f} & {float(r['elapsed_seconds_mean']):.1f} \\\\")
    L.append('\\addlinespace')
r=g('ALL','native_cascade','10','overall')
L.append(f"Native cascade & -- & {pm(r,'column_coverage',False)} & {pm(r,'annotation_precision_micro',False)} & {pm(r,'hit_rate',False)} & {float(r['predicted_types_mean']):.0f} & {float(r['total_tokens_mean']):,.0f} & {float(r['llm_calls_mean']):.0f} & {float(r['elapsed_seconds_mean']):.1f} \\\\")
open(outdir+'/main_pooled_rows.tex','w').write('\n'.join(L)+'\n')
# per-dataset appendix table
L=[]
for d in ['NYC-E','NYC-CG']:
    L.append(f"\\multicolumn{{8}}{{@{{}}l}}{{\\emph{{{d}}}}} \\\\")
    for s in ['random','length','character_pattern']:
        for b in ['5','10','20']:
            o=g(d,s,b,'overall'); t=g(d,s,b,'textual'); n=g(d,s,b,'numerical')
            L.append(f"{N[s] if b=='5' else ''} & {b} & {pm(o,'column_coverage')} & {pm(o,'annotation_precision_micro')} & {pm(o,'hit_rate')} & {pm(t,'annotation_precision_micro')} & {pm(t,'hit_rate')} & {pm(n,'hit_rate')} \\\\")
    o=g(d,'native_cascade','10','overall'); t=g(d,'native_cascade','10','textual'); n=g(d,'native_cascade','10','numerical')
    L.append(f"Native cascade & -- & {pm(o,'column_coverage',False)} & {pm(o,'annotation_precision_micro',False)} & {pm(o,'hit_rate',False)} & {pm(t,'annotation_precision_micro',False)} & {pm(t,'hit_rate',False)} & {pm(n,'hit_rate',False)} \\\\")
    if d=='NYC-E': L.append('\\midrule')
open(outdir+'/per_dataset_rows.tex','w').write('\n'.join(L)+'\n')
