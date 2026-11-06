"""Printed-scale typography for Figures 3, 4, 6, 10, 12, 13, and 14; existing data only."""
import json
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from build_figure_revisions import ROOT,PAPER,OUT,save,style,sha256,ASSESS_MODELS,ASSESS_LABELS,DISTORTIONS,DIST_LABELS,P_PROMPTS

def source(path):
    return {'path':str(path.relative_to(ROOT)),'sha256':sha256(path)}

def agreement():
    path=ROOT/'results/paper_metrics/data/agreement_strata_counts.csv'
    data=pd.read_csv(path); colors=plt.get_cmap('viridis')(np.linspace(.08,.92,4))
    fig,axes=plt.subplots(1,2,figsize=(7.0,2.9),sharey=True)
    specs=[('four_class_label',['Unanimous','2--1 majority','No majority'],[colors[3],colors[2],colors[0]],'Four-class severity agreement'),
           ('binary_presence',['Unanimous','2--1 split'],[colors[3],colors[0]],'Binary presence agreement')]
    for ax,(kind,strata,palette,title) in zip(axes,specs):
        bottom=np.zeros(5)
        for label,color in zip(strata,palette):
            values=data.loc[(data.agreement_type==kind)&(data.stratum==label)].set_index('distortion').reindex(DISTORTIONS).percentage.to_numpy()
            ax.bar(np.arange(5),values,bottom=bottom,color=color,width=.72,alpha=.97,label=label.replace('--','–'))
            for i,(v,start) in enumerate(zip(values,bottom)):
                if v>=7: ax.text(i,start+v/2,f'{v:.0f}%',ha='center',va='center',fontsize=7.8,color='white' if np.mean(color[:3])<.4 else 'black')
            bottom+=values
        assert np.allclose(bottom,100)
        ax.set_ylim(0,100); ax.set_yticks(np.arange(0,101,20)); ax.tick_params(axis='y',labelsize=8)
        ax.set_xticks(range(5),DIST_LABELS,rotation=27,ha='right',fontsize=7.6)
        ax.set_title(title,fontsize=8.8,pad=8)
        ax.grid(axis='y',color='.9',linewidth=.5); ax.set_axisbelow(True)
        ax.legend(frameon=False,ncol=len(strata),loc='upper center',bbox_to_anchor=(.5,-.38),fontsize=7.3,handlelength=1.2,columnspacing=.85)
    axes[0].set_ylabel('Images (%)',fontsize=8.5)
    fig.subplots_adjust(left=.07,right=.985,top=.89,bottom=.35,wspace=.14)
    save(fig,'annotator_agreement_print')
    return source(path)

def assessment():
    folder=ROOT/'results/paper_metrics/prompt_sensitivity/data'
    paths=[folder/'all1000_metrics_overall.csv',folder/'all1000_bootstrap_intervals.csv']
    data,ci=[pd.read_csv(p) for p in paths]
    specs=[('presence_balanced_accuracy','Presence balanced accuracy'),('joint_rps_score','Joint ordinal score (1−RPS)'),
           ('conditional_severity_rps_score','Conditional severity (1−RPS)'),('severity_detection_coverage','Severity detection coverage')]
    colors=plt.get_cmap('viridis')(np.linspace(.10,.90,5))
    fig,axes=plt.subplots(2,2,figsize=(7.0,3.95))
    for ax,(metric,title) in zip(axes.flat,specs):
        for m,(model,label,color) in enumerate(zip(ASSESS_MODELS,ASSESS_LABELS,colors)):
            vals=data.loc[data.model==model].set_index('prompt_id').reindex(P_PROMPTS)[metric].to_numpy()
            bounds=ci.loc[(ci.model==model)&(ci.metric==metric)].set_index('prompt_id').reindex(P_PROMPTS)
            pos=np.arange(4)+(m-2)*.16; mask=np.isfinite(vals)
            errors=np.nan_to_num(np.stack([vals-bounds.ci_lower.to_numpy(),bounds.ci_upper.to_numpy()-vals]))
            ax.bar(pos[mask],vals[mask],width=.1472,color=color,label=label,yerr=errors[:,mask],error_kw={'elinewidth':.7,'capsize':1.4,'ecolor':'.3'})
            if (~mask).any(): ax.scatter(pos[~mask],np.full((~mask).sum(),.012),marker='x',s=22,color=color,linewidth=1.2,zorder=6)
        ax.set_title(title,fontsize=8.8,pad=7); ax.set_ylim(0,1)
        ax.set_xticks(range(4),['P0','P1','P2','P3'],fontsize=8); ax.tick_params(axis='y',labelsize=8)
        if ax.get_subplotspec().is_last_row():
            ax.set_xlabel('Prompt',fontsize=8.5)
        else:
            ax.tick_params(axis='x',labelbottom=False)
        if ax.get_subplotspec().is_first_col():
            ax.set_ylabel('Score',fontsize=8.5)
        ax.grid(axis='y',color='.9',linewidth=.5); ax.set_axisbelow(True)
        if metric=='presence_balanced_accuracy': ax.axhline(.5,color='.55',linestyle=':',linewidth=.8)
    axes[1,0].text(.02,.96,'× = no detections\n(conditional severity undefined)',transform=axes[1,0].transAxes,va='top',fontsize=6.8,color='.35')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',ncol=5,frameon=False,fontsize=7.6,handlelength=1.4,columnspacing=1.1)
    fig.subplots_adjust(left=.075,right=.985,top=.93,bottom=.165,wspace=.13,hspace=.23)
    save(fig,'assessment_prompt_metrics_print')
    return [source(p) for p in paths]

def reasoning(which):
    path=ROOT/'results/paper_metrics/reasoning/data'/('hedging_vs_correctness.csv' if which==6 else 'evidence_word_count_by_model.csv')
    data=pd.read_csv(path)
    fig,ax=plt.subplots(figsize=(3.48,2.55 if which==6 else 2.4))
    y=np.arange(5)
    if which==6:
        for offset,(flag,color,label) in enumerate([(True,plt.get_cmap('viridis')(.32),'Correct'),(False,plt.get_cmap('viridis')(.82),'Incorrect')]):
            values=data.loc[data.correct==flag].set_index('model').reindex(ASSESS_MODELS).hedge_rate_pct.to_numpy()
            ax.barh(y+(.5-offset)*.36,values,height=.36,color=color,label=label)
        ax.set_xlabel('Evidence containing a hedge word (%)',fontsize=8)
        fig.legend(*ax.get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False,fontsize=7.6)
    else:
        data=data.set_index('model').reindex(ASSESS_MODELS)
        ax.barh(y,data['median'],xerr=[data['median']-data.q25,data.q75-data['median']],color=plt.get_cmap('viridis')(np.linspace(.12,.88,5)),capsize=3,height=.6)
        ax.set_xlabel('Evidence length, median ± IQR (words)',fontsize=8)
    ax.set_yticks(y,['BAGEL','InternVL-U','MammothModa2','S1-Omni-Image','SenseNova-U1'],fontsize=8)
    ax.invert_yaxis(); ax.tick_params(axis='x',labelsize=8)
    ax.grid(axis='x',color='.9',linewidth=.5); ax.set_axisbelow(True)
    fig.subplots_adjust(left=.31,right=.985,top=.97,bottom=.25 if which==6 else .20)
    save(fig,'hedging_by_model_print' if which==6 else 'word_count_by_model_print')
    return source(path)

def gallery():
    original=json.loads((PAPER/'generated/restoration_extension/provenance.json').read_text())['gallery']
    fig,axes=plt.subplots(5,9,figsize=(14.4,8.1))
    titles=['Input','Reference','BAGEL','InternVL-U','Mammoth\nModa2','S1-Omni\nImage','SenseNova\nU1','InstructIR','PromptFix']
    for row,item in enumerate(original['rows']):
        for col,(path,digest) in enumerate(zip(item['paths'],item['sha256'])):
            path=ROOT/path
            assert sha256(path)==digest
            with Image.open(path) as im:
                rgb=im.convert('RGB'); rgb.thumbnail((440,440),Image.Resampling.LANCZOS)
                axes[row,col].imshow(rgb)
            axes[row,col].set_xticks([]); axes[row,col].set_yticks([])
            for spine in axes[row,col].spines.values(): spine.set_visible(False)
            if row==0: axes[row,col].set_title(titles[col],fontsize=13,fontweight='bold',pad=9)
        axes[row,0].set_ylabel(item['image_id'],fontsize=12,fontweight='bold',labelpad=7)
    fig.subplots_adjust(left=.052,right=.998,top=.905,bottom=.008,wspace=.025,hspace=.035)
    # The 14.4-inch figure prints at about 7 inches: 150 native dpi yields
    # approximately 300 dpi on paper while all labels stay vector text.
    save(fig,'restoration_seven_models_bold',raster_dpi=150)
    return original

def severity_distributions():
    path=ROOT/'results/paper_metrics/data/severity_distributions.csv'
    data=pd.read_csv(path)
    entities=['Human annotations',*ASSESS_MODELS]
    labels=['Humans','BAGEL','InternVL-U','Mammoth','S1-Omni','SenseNova']
    severities=['none','low','medium','high']
    colors=plt.get_cmap('viridis')(np.linspace(.08,.92,4))
    fig,axes=plt.subplots(1,5,figsize=(7.16,2.95),sharey=True)
    for ax,distortion,title in zip(axes,DISTORTIONS,DIST_LABELS):
        subset=data.loc[data.distortion==distortion]
        x=np.arange(len(entities)); bottom=np.zeros(len(entities))
        for severity,color in zip(severities,colors):
            values=(subset.loc[subset.severity==severity]
                    .set_index('entity').reindex(entities).proportion.to_numpy(float))
            assert np.isfinite(values).all()
            ax.bar(x,values,bottom=bottom,color=color,width=.74,label=severity.title())
            bottom+=values
        np.testing.assert_allclose(bottom,1.0,rtol=0,atol=1e-8)
        ax.set_title(title,fontsize=8.7,fontweight='bold',pad=7)
        ax.set_xticks(x,labels,rotation=55,ha='right',fontsize=6.8)
        ax.set_ylim(0,1); ax.set_yticks(np.linspace(0,1,6)); ax.tick_params(axis='y',labelsize=7.5)
        ax.grid(axis='y',color='.9',linewidth=.5); ax.set_axisbelow(True)
    axes[0].set_ylabel('Label proportion',fontsize=8.2)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4,
               bbox_to_anchor=(.5,.11),frameon=False,fontsize=7.5,handlelength=1.2,columnspacing=1.1)
    fig.subplots_adjust(left=.075,right=.995,top=.88,bottom=.39,wspace=.14)
    save(fig,'assessment_overall_severity_distributions_print')
    return source(path)

def severity_confusion_matrices():
    scripts=ROOT/'scripts'
    if str(scripts) not in sys.path:
        sys.path.insert(0,str(scripts))
    from analyze_disagreement_aware_metrics import (
        DEFAULT_ANNOTATIONS, load_annotations, load_model_predictions,
    )
    from assessment_best_prompts import MODEL_SOURCES

    annotations,_,_=load_annotations(DEFAULT_ANNOTATIONS)
    predictions=load_model_predictions(MODEL_SOURCES,expected_images=1000)
    merged=predictions.merge(
        annotations[['image_id','distortion','annotator','human_score']],
        on=['image_id','distortion'],how='inner',validate='many_to_many')
    prompt_of={item.label:item.prompt_id for item in MODEL_SOURCES}
    model_titles=['BAGEL','InternVL-U','MammothModa2','S1-Omni-Image','SenseNova-U1']
    severity_labels=['None','Low','Medium','High']

    # Slightly smaller cell values than Figure 5; retain its label hierarchy.
    width=7.16; height=6.86; left=1.02; bottom=.70; side=1.04; gap_x=.085; gap_y=.105
    grid_width=5*side+4*gap_x; grid_height=5*side+4*gap_y
    matrices={}; records=[]
    for distortion in DISTORTIONS:
        matrices[distortion]={}
        for model in ASSESS_MODELS:
            subset=merged.loc[(merged.model==model)&(merged.distortion==distortion)]
            matrix=np.zeros((4,4),dtype=float)
            for true_score in range(4):
                for pred_score in range(4):
                    matrix[true_score,pred_score]=((subset.human_score==true_score)&
                                                   (subset.predicted_score==pred_score)).sum()
            totals=matrix.sum(axis=1,keepdims=True)
            assert (totals>0).all()
            matrices[distortion][model]=matrix/totals*100

    # A confusion matrix's correct-class quantities are its diagonal entries.
    # Bold the highest unrounded diagonal rate across models for each distortion
    # and true severity; exact ties remain bold, as in Figure 5.
    bold={}
    for distortion in DISTORTIONS:
        diagonal=np.stack([np.diag(matrices[distortion][model]) for model in ASSESS_MODELS])
        bold[distortion]=np.isclose(diagonal,diagonal.max(axis=0,keepdims=True),rtol=0,atol=1e-9)

    fig=plt.figure(figsize=(width,height))
    # Restore the earlier bright palette, with only its original mild tint.
    from matplotlib.colors import ListedColormap
    palette=plt.get_cmap('viridis')(np.linspace(0,1,256))
    palette[:,:3]=.88*palette[:,:3]+.12*.12
    matrix_cmap=ListedColormap(palette)
    image=None
    for row,(distortion,dist_label) in enumerate(zip(DISTORTIONS,DIST_LABELS)):
        y=bottom+(4-row)*(side+gap_y)
        for col,(model,model_title) in enumerate(zip(ASSESS_MODELS,model_titles)):
            x=left+col*(side+gap_x)
            ax=fig.add_axes([x/width,y/height,side/width,side/height])
            matrix=matrices[distortion][model]
            image=ax.pcolormesh(np.arange(5)-.5,np.arange(5)-.5,matrix,
                                cmap=matrix_cmap,vmin=0,vmax=100,
                                shading='flat',rasterized=False)
            ax.set_ylim(3.5,-.5)
            ax.set_aspect('equal')
            for true_score in range(4):
                for pred_score in range(4):
                    is_best=bool(true_score==pred_score and bold[distortion][col,true_score])
                    ax.text(pred_score,true_score,f'{matrix[true_score,pred_score]:.0f}',
                            ha='center',va='center',fontsize=5.8,color='white',
                            fontweight='bold' if is_best else 'normal')
                    records.append({'distortion':distortion,'model':model,
                                    'prompt_id':prompt_of[model],
                                    'human_severity':severity_labels[true_score].lower(),
                                    'predicted_severity':severity_labels[pred_score].lower(),
                                    'value_pct':matrix[true_score,pred_score],
                                    'bold':is_best})
            ax.set_xticks(range(4),severity_labels if row==4 else ['']*4,
                          rotation=40,ha='right',fontsize=6.8)
            ax.set_yticks(range(4),severity_labels if col==0 else ['']*4,fontsize=6.8)
            ax.tick_params(length=0,pad=2.5)
            if row==0:
                prompt='P'+str(P_PROMPTS.index(prompt_of[model]))
                ax.set_title(f'{model_title}\n({prompt})',fontsize=7.0,
                             fontweight='bold',pad=5,linespacing=1.0)
            if col==0:
                ax.set_ylabel(dist_label,fontsize=7.2,labelpad=5,fontweight='bold')
    fig.text((left+grid_width/2)/width,.13/height,'Model Prediction',
             ha='center',va='center',fontsize=8,fontweight='bold')
    fig.text(.30/width,(bottom+grid_height/2)/height,'Human range',
             ha='center',va='center',rotation=90,fontsize=8,fontweight='bold')
    cax=fig.add_axes([(left+grid_width+.11)/width,bottom/height,.075/width,grid_height/height])
    cb=fig.colorbar(image,cax=cax,ticks=[0,20,40,60,80,100]); cb.ax.tick_params(labelsize=7)
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor('face')
    fig.savefig(PAPER/'figures/assessment_severity_confusion_matrices_print.pdf',
                format='pdf',bbox_inches='tight',facecolor='white')
    plt.close(fig)
    values_path=OUT/'figure14_values_and_bold.csv'
    values=pd.DataFrame(records)
    values.to_csv(values_path,index=False)
    matrix_rows=values.groupby(['distortion','model','human_severity']).value_pct.sum()
    np.testing.assert_allclose(matrix_rows.to_numpy(),100,rtol=0,atol=1e-8)
    return {
        'sources':[source(DEFAULT_ANNOTATIONS),*[source(item.path) for item in MODEL_SOURCES]],
        'bold_rule':'Highest unrounded diagonal (correct-class) rate across models for each distortion and human severity; exact ties retained.',
        'cell_text_color':'white','cell_font_points':5.8,'tick_font_points':6.8,
        'cell_text_outline_points':0,'matrix_alpha':1,
        'palette':'viridis, original mild 0.88 tint precomposed over gray 0.12','format':'PDF',
        'distortion_label_weight':'bold','human_range_x_inches':.30,
        'shared_axis_labels':['Model Prediction','Human range'],'shared_axis_label_weight':'bold',
        'heading_font_points':7.0,'heading_lines':2,'matrix_inches':side,
        'colorbar_height_inches':grid_height,
        'values':str(values_path.relative_to(PAPER)),
    }

def main():
    style(); OUT.mkdir(parents=True,exist_ok=True)
    data={'figure3':agreement(),'figure4':assessment(),'figure6':reasoning(6),
          'figure10':gallery(),'figure12':reasoning(12),
          'figure13':severity_distributions(),'figure14':severity_confusion_matrices()}
    data['script_sha256']=sha256(Path(__file__))
    (OUT/'typography_provenance.json').write_text(json.dumps(data,indent=2)+'\n')
    print('Typography figures generated.')

if __name__=='__main__': main()
