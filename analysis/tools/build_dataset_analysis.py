#!/usr/bin/env python3
"""Dataset-stratified rerendering of existing figures and Tables VI/VII.

All calculations use saved predictions, three separate human labels, and
repeat-1 restoration metrics. No prompt is reselected within a dataset.
"""
import json
import sys
from pathlib import Path
import warnings
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parent
sys.path.insert(0, str(ROOT / 'scripts'))
from analyze_disagreement_aware_metrics import load_annotations, DEFAULT_ANNOTATIONS, DISTORTIONS, annotation_matrix
from assessment_best_prompts import MODEL_SOURCES
from paper_prompt_sensitivity import load_all_prompt_predictions, PROMPTS as AP, CORE_METRICS, metrics_for_split
from build_restoration_extension import MODELS, PROMPTS as RP, METRICS, load_results, sha256

OUT = PAPER / 'generated/dataset_analysis'
DATASETS = ['KAUSTics', 'Sea-Undistort']
AM = [s.label for s in MODEL_SOURCES]
AL = ['BAGEL', 'InternVL-U', 'MammothModa2', 'S1-Omni', 'SenseNova-U1']
DL = ['Caustics', 'Refraction', 'Sun glint', 'Turbidity', 'Light absorption']
NBOOT = 1000
SEED = 20260816

def save(fig, name):
    for ext in ['pdf', 'png']:
        fig.savefig(PAPER / 'figures' / (name + '.' + ext), dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)

def tone(color, dataset):
    rgb = np.asarray(color[:3])
    return .74 * rgb if dataset == DATASETS[0] else .67 * rgb + .33

def dataset_legend(fig, y=.015):
    fig.legend(handles=[Patch(facecolor='.36', label='KAUSTics (dark)'),
                        Patch(facecolor='.78', label='Sea-Undistort (light)')],
               loc='lower center', bbox_to_anchor=(.5,y), ncol=2, frameon=False,
               fontsize=7, handlelength=1.1, columnspacing=1.3)

def read_sources():
    manifests = [ROOT/'experiments/prompt_selection_dev.csv', ROOT/'experiments/final_benchmark.csv']
    frame = pd.concat([pd.read_csv(p) for p in manifests], ignore_index=True)
    assert len(frame) == 1000 and frame.image_id.nunique() == 1000
    frame['dataset'] = frame.source.map({'KAUSTics':'KAUSTics','Sea_Undistort':'Sea-Undistort'})
    assert frame.dataset.notna().all(), frame.source.unique()
    assert frame.dataset.value_counts().to_dict() == {'KAUSTics':600,'Sea-Undistort':400}
    frame[['image_id','dataset','image_path']].to_csv(OUT/'image_dataset_map.csv', index=False)
    return frame.set_index('image_id').dataset.to_dict(), manifests

def div(a,b):
    return np.divide(a,b,out=np.full(np.broadcast_shapes(np.shape(a),np.shape(b)),np.nan),where=np.asarray(b)!=0)

def macro(a):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(a,axis=0)

def assessment(mapping):
    ann, con, raters = load_annotations(DEFAULT_ANNOTATIONS)
    pred = load_all_prompt_predictions(1000)
    ann['dataset'] = ann.image_id.map(mapping)
    con['dataset'] = con.image_id.map(mapping)
    pred['dataset'] = pred.image_id.map(mapping)
    # Verify pooled computations against the exact existing manuscript values.
    _, pooled = metrics_for_split(pred,ann,con,raters,sorted(mapping),'pooled')
    old = pd.read_csv(ROOT/'results/paper_metrics/prompt_sensitivity/data/all1000_metrics_overall.csv')
    np.testing.assert_allclose(pooled.set_index(['model','prompt_id'])[list(CORE_METRICS)].sort_index(),
        old.set_index(['model','prompt_id'])[list(CORE_METRICS)].sort_index(),rtol=0,atol=5.1e-7,equal_nan=True)
    all_overall=[]; all_dist=[]; intervals=[]
    for ds_i, ds in enumerate(DATASETS):
        ids = sorted(k for k,v in mapping.items() if v == ds)
        bydist, overall = metrics_for_split(pred,ann,con,raters,ids,ds)
        bydist['dataset']=ds; overall['dataset']=ds
        for metric in CORE_METRICS:
            counts=bydist.groupby(['model','prompt_id'])[metric].count()
            overall[metric+'_n_distortions']=[int(counts.loc[(r.model,r.prompt_id)]) for _,r in overall.iterrows()]
        all_dist.append(bydist); all_overall.append(overall)
        samples=np.random.default_rng(SEED+ds_i).integers(0,len(ids),(NBOOT,len(ids)))
        weights=np.stack([np.bincount(sample,minlength=len(ids)) for sample in samples]).astype(float)
        np.savez_compressed(OUT/f'assessment_bootstrap_{ds_i}.npz',indices=samples,image_ids=np.array(ids))
        humans={d:annotation_matrix(ann,d,raters,ids) for d in DISTORTIONS}
        refs={d:con.loc[con.distortion==d].set_index('image_id').reindex(ids).human_consensus_present.to_numpy(bool) for d in DISTORTIONS}
        for model in AM:
            for prompt in AP:
                distributions=[]
                for d in DISTORTIONS:
                    p=pred.loc[(pred.model==model)&(pred.prompt_id==prompt)&(pred.distortion==d)].set_index('image_id').reindex(ids).predicted_score.to_numpy()
                    h=humans[d]; hp=h>0; pp=p>0; ref=refs[d]
                    diff=np.abs(p[:,None]-h); cond=hp & ref[:,None] & pp[:,None]
                    stats=np.column_stack([(hp & pp[:,None]).sum(1),(~hp & ~pp[:,None]).sum(1),hp.sum(1),(~hp).sum(1),diff.sum(1),
                        (diff*cond).sum(1),cond.sum(1),(pp&ref),ref])
                    s=weights@stats
                    distributions.append(np.stack([.5*(div(s[:,0],s[:,2])+div(s[:,1],s[:,3])),
                        1-s[:,4]/(9*len(ids)),1-div(s[:,5],2*s[:,6]),div(s[:,7],s[:,8])]))
                dist=macro(np.stack(distributions))
                for mi, metric in enumerate(CORE_METRICS):
                    finite=dist[mi][np.isfinite(dist[mi])]
                    lo,hi=np.percentile(finite,[2.5,97.5]) if len(finite) else (np.nan,np.nan)
                    intervals.append(dict(dataset=ds,model=model,prompt_id=prompt,metric=metric,ci_lower=lo,ci_upper=hi,
                                          bootstrap_replicates=NBOOT,finite_replicates=len(finite),n_images=len(ids)))
        print('assessment complete',ds,flush=True)
    overall=pd.concat(all_overall); bydist=pd.concat(all_dist); ci=pd.DataFrame(intervals)
    overall.to_csv(OUT/'assessment_overall.csv',index=False); bydist.to_csv(OUT/'assessment_by_distortion.csv',index=False)
    ci.to_csv(OUT/'assessment_intervals.csv',index=False)
    pooled.to_csv(OUT/'assessment_pooled_validation.csv',index=False)
    return ann,con,pred,overall,ci

def assessment_plot(overall,ci):
    titles=['Presence balanced accuracy','Joint ordinal score (1−RPS)','Conditional severity (1−RPS)','Severity detection coverage']
    colors=plt.get_cmap('viridis')(np.linspace(.1,.9,5))
    fig,axes=plt.subplots(2,2,figsize=(7.16,4.5))
    for ax,metric,title in zip(axes.flat,CORE_METRICS,titles):
        for m,(model,color) in enumerate(zip(AM,colors)):
            for di,ds in enumerate(DATASETS):
                vals=overall.loc[(overall.model==model)&(overall.dataset==ds)].set_index('prompt_id').reindex(AP)[metric].to_numpy()
                bounds=ci.loc[(ci.model==model)&(ci.dataset==ds)&(ci.metric==metric)].set_index('prompt_id').reindex(AP)
                x=np.arange(4)+(m-2)*.17+(di-.5)*.075
                valid=np.isfinite(vals)
                ax.bar(x[valid],vals[valid],width=.07,color=tone(color,ds),linewidth=0)
                ax.vlines(x,bounds.ci_lower,bounds.ci_upper,color='.25',lw=.55)
                ax.scatter(x[~valid],np.full((~valid).sum(),.018),marker='x',s=12,color=tone(color,ds),zorder=5)
        ax.set_title(title,fontsize=8.5); ax.set_ylim(0,1); ax.set_xticks(range(4),['P0','P1','P2','P3']); ax.grid(axis='y',color='.9',lw=.5); ax.set_axisbelow(True)
        if ax.get_subplotspec().is_last_row(): ax.set_xlabel('Prompt')
        else: ax.tick_params(axis='x',labelbottom=False)
        if ax.get_subplotspec().is_first_col(): ax.set_ylabel('Score')
    axes[1,0].text(.02,.96,'× = no detections (undefined)',transform=axes[1,0].transAxes,fontsize=6.3,va='top',color='.3')
    fig.legend(handles=[Patch(facecolor=c,label=l) for c,l in zip(colors,AL)],loc='lower center',bbox_to_anchor=(.5,.060),ncol=5,frameon=False,fontsize=7)
    dataset_legend(fig,.005)
    fig.subplots_adjust(left=.075,right=.995,top=.93,bottom=.22,wspace=.14,hspace=.25)
    save(fig,'assessment_prompt_metrics_print')

def agreement_plot(con):
    colors=plt.get_cmap('viridis')(np.linspace(.08,.92,4))
    specs=[('label_stratum',['Unanimous','2--1 majority','No majority'],[colors[3],colors[2],colors[0]],'Four-class severity agreement'),
           ('presence_stratum',['Unanimous','2--1 split'],[colors[3],colors[0]],'Binary presence agreement')]
    fig,axes=plt.subplots(1,2,figsize=(7.16,3.25),sharey=True); records=[]
    for ax,(kind,strata,palette,title) in zip(axes,specs):
        for di,ds in enumerate(DATASETS):
            x=np.arange(5)+(di-.5)*.38; bottom=np.zeros(5)
            for st,col in zip(strata,palette):
                vals=np.array([100*(con.loc[(con.dataset==ds)&(con.distortion==d),kind]==st).mean() for d in DISTORTIONS])
                color=tone(col,ds); ax.bar(x,vals,bottom=bottom,width=.35,color=color)
                for j,v in enumerate(vals):
                    records.append(dict(dataset=ds,distortion=DISTORTIONS[j],agreement_type=kind,stratum=st,percentage=v))
                    if v>=8: ax.text(x[j],bottom[j]+v/2,f'{v:.0f}%',ha='center',va='center',fontsize=5.8,color='white' if np.mean(color)<.42 else 'black',rotation=90)
                bottom+=vals
            np.testing.assert_allclose(bottom,100)
        ax.set_xticks(range(5),DL,rotation=28,ha='right',fontsize=7); ax.set_ylim(0,100); ax.set_title(title,fontsize=8.5)
        ax.legend(handles=[Patch(facecolor=c,label=s.replace('--','–')) for s,c in zip(strata,palette)],loc='upper center',bbox_to_anchor=(.5,-.37),ncol=len(strata),fontsize=6.5,frameon=False,handlelength=1,columnspacing=.7)
        ax.grid(axis='y',color='.9',lw=.5); ax.set_axisbelow(True)
    axes[0].set_ylabel('Images within dataset (%)'); dataset_legend(fig,0)
    fig.subplots_adjust(left=.075,right=.99,top=.90,bottom=.40,wspace=.13)
    save(fig,'annotator_agreement_print'); pd.DataFrame(records).to_csv(OUT/'annotation_agreement.csv',index=False)

def reasoning_plots(mapping):
    data=pd.read_csv(ROOT/'results/paper_metrics/reasoning/data/assessment_reasoning_full.csv')
    data['dataset']=data.image_id.map(mapping); all_data=data.copy(); data=data.loc[data.salient].copy()
    fig,ax=plt.subplots(figsize=(3.48,3.1)); records=[]
    for correct,color,offset in [(True,plt.get_cmap('viridis')(.32),-.20),(False,plt.get_cmap('viridis')(.82),.20)]:
        for di,ds in enumerate(DATASETS):
            vals=[]
            for model in AM:
                g=data.loc[(data.dataset==ds)&(data.model==model)&(data.correct==correct)]
                val=100*g.has_hedge.mean(); vals.append(val)
                records.append(dict(dataset=ds,model=model,correct=correct,n=len(g),hedge_rate_pct=val))
            ax.barh(np.arange(5)+offset+(di-.5)*.18,vals,height=.17,color=tone(color,ds))
    ax.set_yticks(range(5),AL); ax.invert_yaxis(); ax.set_xlabel('Evidence with a hedge term (%)',fontsize=7.5); ax.grid(axis='x',color='.9'); ax.set_axisbelow(True)
    fig.legend(handles=[Patch(facecolor=plt.get_cmap('viridis')(.32),label='Correct'),Patch(facecolor=plt.get_cmap('viridis')(.82),label='Incorrect')],loc='lower center',bbox_to_anchor=(.5,.065),ncol=2,frameon=False,fontsize=7)
    dataset_legend(fig,0); fig.subplots_adjust(left=.30,right=.98,top=.99,bottom=.27)
    save(fig,'hedging_by_model_print'); pd.DataFrame(records).to_csv(OUT/'hedging_correctness.csv',index=False)
    words=['Baseline','slight','subtle','faint','appear','slightly','mild']; severities=['none','low','medium','high']
    colors=plt.get_cmap('viridis')(np.linspace(.12,.88,4))
    fig,ax=plt.subplots(figsize=(3.48,3.2)); records=[]
    for di,ds in enumerate(DATASETS):
        base=data.loc[data.dataset==ds]; x=np.arange(7)+(di-.5)*.39; bottom=np.zeros(7)
        for severity,col in zip(severities,colors):
            vals=[]
            for word in words:
                sub=base if word=='Baseline' else base.loc[base.evidence.fillna('').str.lower().str.contains(word,regex=False)]
                value=100*(sub.predicted_label==severity).mean(); vals.append(value)
                records.append(dict(dataset=ds,word=word,severity=severity,n=len(sub),percentage=value))
            vals=np.array(vals); color=tone(col,ds)
            ax.bar(x,vals,bottom=bottom,width=.36,color=color)
            for j,v in enumerate(vals):
                if v>=8: ax.text(x[j],bottom[j]+v/2,f'{v:.0f}%',ha='center',va='center',fontsize=5.6,color='white' if np.mean(color)<.42 else 'black',rotation=90)
            bottom+=vals
        np.testing.assert_allclose(bottom,100)
    ax.set_xticks(range(7),words,rotation=35,ha='right',fontsize=7.2); ax.set_ylim(0,100); ax.set_ylabel('Predicted severity (%)'); ax.grid(axis='y',color='.9'); ax.set_axisbelow(True)
    fig.subplots_adjust(left=.16,right=.995,top=.99,bottom=.35)
    fig.canvas.draw(); renderer=fig.canvas.get_renderer()
    legend_y=min(t.get_window_extent(renderer).y0 for t in ax.get_xticklabels())/fig.bbox.height-5/72/fig.get_figheight()
    severity_legend=fig.legend(handles=[Patch(facecolor=c,label=s.title()) for c,s in zip(colors,severities)],loc='upper center',bbox_to_anchor=(.5,legend_y),borderaxespad=0,ncol=4,frameon=False,fontsize=6.5,handlelength=1,columnspacing=.8)
    fig.canvas.draw()
    dataset_y=severity_legend.get_window_extent(renderer).y0/fig.bbox.height-3/72/fig.get_figheight()
    fig.legend(handles=[Patch(facecolor='.36',label='KAUSTics (dark)'),Patch(facecolor='.78',label='Sea-Undistort (light)')],loc='upper center',bbox_to_anchor=(.5,dataset_y),borderaxespad=0,ncol=2,frameon=False,fontsize=7,handlelength=1.1,columnspacing=1.3)
    save(fig,'hedge_severity_distribution_readable'); pd.DataFrame(records).to_csv(OUT/'hedge_severity.csv',index=False)
    # Existing evidence-length bar plot, with within-dataset medians and IQRs.
    fig,ax=plt.subplots(figsize=(3.48,2.8)); records=[]; colors=plt.get_cmap('viridis')(np.linspace(.12,.88,5))
    for di,ds in enumerate(DATASETS):
        for m,model in enumerate(AM):
            vals=all_data.loc[(all_data.model==model)&(all_data.dataset==ds),'evidence_word_count']; q=vals.quantile([.25,.5,.75]).to_numpy()
            records.append(dict(dataset=ds,model=model,n=len(vals),q25=q[0],median=q[1],q75=q[2]))
            ax.barh(m+(di-.5)*.34,q[1],height=.31,color=tone(colors[m],ds),xerr=[[q[1]-q[0]],[q[2]-q[1]]],capsize=2,error_kw={'elinewidth':.7})
    ax.set_yticks(range(5),AL); ax.invert_yaxis(); ax.set_xlabel('Evidence length, median ± IQR (words)',fontsize=7); ax.grid(axis='x',color='.9'); ax.set_axisbelow(True)
    dataset_legend(fig,0); fig.subplots_adjust(left=.30,right=.99,top=.98,bottom=.24)
    save(fig,'word_count_by_model_print'); pd.DataFrame(records).to_csv(OUT/'evidence_length.csv',index=False)

def severity_plot(ann,pred):
    records=[]; entities=['Humans',*AM]; labels=['Humans','BAGEL','InternVL-U','Mammoth','S1-Omni','SenseNova']
    colors=plt.get_cmap('viridis')(np.linspace(.08,.92,4)); sevs=['none','low','medium','high']
    fig,axes=plt.subplots(1,5,figsize=(7.16,3.5),sharey=True)
    for ax,d,title in zip(axes,DISTORTIONS,DL):
        for di,ds in enumerate(DATASETS):
            bottom=np.zeros(6); x=np.arange(6)+(di-.5)*.38
            for sv,c in zip(sevs,colors):
                vals=[]
                for entity in entities:
                    if entity=='Humans': sub=ann.loc[(ann.dataset==ds)&(ann.distortion==d),'human_label']
                    else:
                        prompt=next(s.prompt_id for s in MODEL_SOURCES if s.label==entity)
                        sub=pred.loc[(pred.dataset==ds)&(pred.distortion==d)&(pred.model==entity)&(pred.prompt_id==prompt),'predicted_label']
                    v=100*(sub==sv).mean(); vals.append(v)
                    records.append(dict(dataset=ds,entity=entity,distortion=d,severity=sv,percentage=v,n=len(sub)))
                ax.bar(x,vals,bottom=bottom,width=.35,color=tone(c,ds)); bottom+=vals
            np.testing.assert_allclose(bottom,100)
        ax.set_xticks(range(6),labels,rotation=60,ha='right',fontsize=6.2); ax.set_ylim(0,100); ax.set_title(title,fontsize=8); ax.grid(axis='y',color='.9'); ax.set_axisbelow(True)
    axes[0].set_ylabel('Labels within dataset (%)')
    fig.legend(handles=[Patch(facecolor=c,label=s.title()) for c,s in zip(colors,sevs)],loc='lower center',bbox_to_anchor=(.5,.065),ncol=4,frameon=False,fontsize=7)
    dataset_legend(fig,0); fig.subplots_adjust(left=.075,right=.995,top=.89,bottom=.38,wspace=.13)
    save(fig,'assessment_overall_severity_distributions_print'); pd.DataFrame(records).to_csv(OUT/'severity_distributions.csv',index=False)

def restoration(mapping):
    delta,frames,provenance=load_results(); rows=[]; selected=[]; bestrows=[]; cohorts=[]
    cache={}
    for model,run,cite in MODELS:
        frame=frames[model].reset_index(); frame['dataset']=frame.image_id.map(mapping); assert frame.dataset.notna().all()
        for ds in DATASETS:
            ids=tuple(sorted(frame.loc[frame.dataset==ds].image_id.unique())); n=len(ids)
            cohorts.append(dict(model=model,dataset=ds,n=n,image_ids=ids))
            if ids not in cache: cache[ids]=np.random.default_rng(20260815+len(cache)).integers(0,n,(NBOOT,n))
            samples=cache[ids]
            for prompt in RP:
                group=frame.loc[(frame.dataset==ds)&(frame.prompt_id==prompt)].set_index('image_id').reindex(ids)
                assert len(group)==n
                for metric in METRICS:
                    v=group[metric+'_improvement'].to_numpy(); assert np.isfinite(v).all()
                    lo,hi=np.percentile(v[samples].mean(axis=1),[2.5,97.5])
                    rows.append(dict(model=model,dataset=ds,prompt_id=prompt,metric=metric,n=n,value=group[metric].mean(),improvement=v.mean(),ci_lower=lo,ci_upper=hi))
            # Six distinct images per model; best prompt per image, then highest
            # SSIM gain per dataset. Tie breaks by image ID and prompt ID.
            ranked=frame.loc[frame.dataset==ds].sort_values(['ssim_improvement','image_id','prompt_id'],ascending=[False,True,True]).drop_duplicates('image_id').head(3)
            for rank,(_,r) in enumerate(ranked.iterrows(),1):
                selected.append(dict(model=model,run=run,dataset=ds,rank=rank,image_id=r.image_id,prompt_id=r.prompt_id,
                    ssim_improvement=r.ssim_improvement,restored_path=r.image_path,reference_path=r.reference_path,source_path=r.source_path))
        for metric in METRICS:
            pooled=delta.loc[delta.model==model].sort_values([metric+'_improvement','prompt_id'],ascending=[False,True]).iloc[0]
            for ds in DATASETS:
                row=next(r for r in rows if r['model']==model and r['metric']==metric and r['dataset']==ds and r['prompt_id']==pooled.prompt_id)
                bestrows.append(row.copy())
    table=pd.DataFrame(rows); best=pd.DataFrame(bestrows)
    table.to_csv(OUT/'restoration_by_dataset.csv',index=False); best.to_csv(OUT/'restoration_fixed_pooled_prompt.csv',index=False)
    pd.DataFrame(selected).to_csv(OUT/'downstream_selection.csv',index=False)
    (OUT/'restoration_cohorts.json').write_text(json.dumps(cohorts,indent=2))
    fig,axes=plt.subplots(2,2,figsize=(7.16,4.8)); colors=plt.get_cmap('viridis')(np.linspace(.10,.90,4))
    for ax,metric,title in zip(axes.flat,METRICS,['PSNR change (dB)','SSIM change','MS-SSIM change','LPIPS improvement']):
        for pi,prompt in enumerate(RP):
            for di,ds in enumerate(DATASETS):
                sub=table.loc[(table.metric==metric)&(table.prompt_id==prompt)&(table.dataset==ds)].set_index('model').reindex([m[0] for m in MODELS])
                x=np.arange(7)+(pi-1.5)*.205+(di-.5)*.095
                ax.bar(x,sub.improvement,width=.088,color=tone(colors[pi],ds),lw=0)
                ax.vlines(x,sub.ci_lower,sub.ci_upper,color='.25',lw=.5)
        ax.set_title(title,fontsize=8.5); ax.axhline(0,color='.25',lw=.6); ax.axvline(4.5,color='.5',ls=':',lw=.7)
        ax.set_xticks(range(7),[*AL,'InstructIR','PromptFix'],rotation=38,ha='right',fontsize=7.2)
        if not ax.get_subplotspec().is_last_row(): ax.tick_params(axis='x',labelbottom=False)
        ax.grid(axis='y',color='.9',lw=.5); ax.set_axisbelow(True)
    fig.subplots_adjust(left=.085,right=.995,top=.94,bottom=.22,wspace=.20,hspace=.24)
    fig.canvas.draw(); renderer=fig.canvas.get_renderer()
    legend_y=min(t.get_window_extent(renderer).y0 for ax in axes[-1] for t in ax.get_xticklabels())/fig.bbox.height-5/72/fig.get_figheight()
    handles=[Patch(facecolor=c,label=f'R{i}') for i,c in enumerate(colors)]
    handles+=[Patch(facecolor='none',edgecolor='none',label='  '),Patch(facecolor='.36',label='KAUSTics (dark)'),Patch(facecolor='.78',label='Sea-Undistort (light)')]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,legend_y),borderaxespad=0,ncol=7,frameon=False,fontsize=7,handlelength=1.1,columnspacing=1.1)
    save(fig,'restoration_changes_bootstrap')
    return best,provenance

def assessment_table(overall,ci):
    lines=[r'\begin{tabular}{llcccc}',r'\toprule',r'\textbf{Model (prompt)} & \textbf{Dataset} & \textbf{Presence BA $\uparrow$} & \textbf{Joint $1-$RPS $\uparrow$} & \textbf{Conditional $1-$RPS $\uparrow$} & \textbf{Coverage $\uparrow$} \\',r'\midrule']
    prompt_of={s.label:s.prompt_id for s in MODEL_SOURCES}
    primary=overall.loc[overall.prompt_id.eq(overall.model.map(prompt_of))]
    for m,source in enumerate(MODEL_SOURCES):
        cite=MODELS[m][2]; name=MODELS[m][0]
        for di,ds in enumerate(DATASETS):
            r=primary.loc[(primary.model==source.label)&(primary.dataset==ds)].iloc[0]; cells=[]
            for metric in CORE_METRICS:
                v=r[metric]; bounds=ci.loc[(ci.model==source.label)&(ci.dataset==ds)&(ci.prompt_id==source.prompt_id)&(ci.metric==metric)].iloc[0]
                formatted=f'{v:.3f}'
                if np.isclose(v,primary.loc[primary.dataset==ds,metric].max(),atol=1e-10,rtol=0): formatted=r'\textbf{'+formatted+'}'
                cells.append(formatted+f' [{bounds.ci_lower:.3f}, {bounds.ci_upper:.3f}]')
            label=name+r' \cite{'+cite+'} ('+source.prompt_id[:2]+')' if di==0 else ''
            lines.append(label+' & '+('K (600)' if di==0 else 'S (400)')+' & '+' & '.join(cells)+r' \\')
        if m<4: lines.append(r'\addlinespace[2pt]')
    lines += [r'\bottomrule',r'\end{tabular}']
    (OUT/'assessment_table.tex').write_text('\n'.join(lines)+'\n')

def tables(overall,ci,best):
    assessment_table(overall,ci)
    lines=[r'\begin{tabular}{llcccc}',r'\toprule',r'\textbf{Model} & \textbf{Dataset} & \textbf{PSNR (dB) $\uparrow$} & \textbf{SSIM $\uparrow$} & \textbf{MS-SSIM $\uparrow$} & \textbf{LPIPS $\downarrow$} \\',r'\midrule']
    for m,(model,_,cite) in enumerate(MODELS):
        if m==5: lines.append(r'\midrule')
        for di,ds in enumerate(DATASETS):
            cells=[]; n=None
            for metric in METRICS:
                r=best.loc[(best.model==model)&(best.dataset==ds)&(best.metric==metric)].iloc[0]; n=r.n
                val=f'{r.value:.3f}'
                candidates=best.loc[(best.dataset==ds)&(best.metric==metric),'value']
                winner=candidates.min() if metric=='lpips' else candidates.max()
                if np.isclose(r.value,winner,atol=1e-10): val=r'\textbf{'+val+'}'
                change=f'{r.improvement:+.3f}'
                cells.append(r.prompt_id[:2]+': '+val+' [$'+change+'$]')
            label=model+r' \cite{'+cite+'}' if di==0 else ''
            lines.append(label+' & '+('K' if di==0 else 'S')+f' ({n}) & '+' & '.join(cells)+r' \\')
        if m<6: lines.append(r'\addlinespace[2pt]')
    lines += [r'\bottomrule',r'\end{tabular}']
    (OUT/'restoration_table.tex').write_text('\n'.join(lines)+'\n')

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    mapping,manifests=read_sources()
    ann,con,pred,overall,ci=assessment(mapping)
    assessment_plot(overall,ci); agreement_plot(con); reasoning_plots(mapping); severity_plot(ann,pred)
    best,rest_sources=restoration(mapping); tables(overall,ci,best)
    files=[*manifests,DEFAULT_ANNOTATIONS,*[s.path for s in MODEL_SOURCES],ROOT/'results/paper_metrics/reasoning/data/assessment_reasoning_full.csv']
    metadata={'bootstrap_replicates':NBOOT,'assessment_seed':SEED,'dataset_counts':{'KAUSTics':600,'Sea-Undistort':400},
      'aggregation':'Same macro-over-distortions estimands as the paper; image bootstrap keeps all 3 raters and 5 distortions together; shared draws across models/prompts.',
      'restoration_table':'Pooled best metric-specific prompt fixed before dataset split; no within-dataset retuning.',
      'selection':'Each model: best SSIM improvement prompt per distinct image, then top 3 images in each dataset; evaluation-selected best cases, not representative.',
      'sources':[{'path':str(p.relative_to(ROOT)),'sha256':sha256(p)} for p in files],'restoration_sources':rest_sources}
    (OUT/'provenance.json').write_text(json.dumps(metadata,indent=2))
    print('Dataset analysis and figures finished',flush=True)

if __name__=='__main__': main()
