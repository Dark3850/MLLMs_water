#!/usr/bin/env python3
"""Rebuild the September figure revisions from existing data; no inference.

Run with the pix2pix-turbo Python environment and PyMuPDF on PYTHONPATH.
Figure outputs are generated in the analysis/figures directory.
"""
import io
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymupdf
from PIL import Image, ImageOps
from build_restoration_extension import PAPER, ROOT, MODELS, PROMPTS, METRICS, load_results, sha256

OUT = PAPER / 'generated/figure_revisions'
FIG = PAPER / 'figures'
N_BOOTSTRAP = 1000
BOOTSTRAP_SEED = 20260815
ASSESS_MODELS = ['BAGEL','InternVL-U 4B','MammothModa2','S1-Omni-Image 54B','SenseNova-U1 8B']
ASSESS_LABELS = ['BAGEL','InternVL-U','MammothModa2','S1-Omni','SenseNova-U1']
DISTORTIONS = ['caustics','refraction','sun_glint','turbidity','light_absorption']
DIST_LABELS = ['Caustics','Refraction','Sun glint','Turbidity','Light absorption']
P_PROMPTS = ['P0_direct_baseline','P1_expert_role','P2_physical_rubric','P3_decomposed_checklist']

def style():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False})

def save(fig, name, raster_dpi=300):
    """Keep plot labels/vector marks, compress only embedded photo pixels."""
    fig.savefig(FIG / (name+'.png'),dpi=300,bbox_inches='tight',facecolor='white')
    buffer = io.BytesIO()
    fig.savefig(buffer,format='pdf',dpi=raster_dpi,bbox_inches='tight',facecolor='white')
    doc = pymupdf.open(stream=buffer.getvalue(),filetype='pdf')
    seen = set()
    for page in doc:
        for info in page.get_images():
            xref = info[0]
            if xref in seen:
                continue
            seen.add(xref)
            pix = pymupdf.Pixmap(doc,xref)
            if pix.colorspace.n != 3:
                pix = pymupdf.Pixmap(pymupdf.csRGB,pix)
            im = Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
            jpeg = io.BytesIO()
            im.save(jpeg,'JPEG',quality=95,subsampling=0,optimize=True)
            page.replace_image(xref,stream=jpeg.getvalue())
    doc.save(FIG/(name+'.pdf'),garbage=4,deflate=True)
    doc.close()
    plt.close(fig)

def figure5():
    path = PAPER/'generated/best_prompt_assessment/all_prompts_by_distortion.csv'
    data = pd.read_csv(path)
    specs = [('presence_balanced_accuracy','Presence balanced\naccuracy (%)'),
             ('joint_exact_agreement','Exact severity\naccuracy (%)'),
             ('joint_rps_score','Joint ordinal\nscore (%)')]
    width=7.16; left=1.30; bottom=.72; side=1.30; gap=.09
    grid_height=3*side+2*gap
    height=bottom+grid_height+.25
    fig=plt.figure(figsize=(width,height))
    records = []
    for r,(metric,label) in enumerate(specs):
        for c,prompt in enumerate(P_PROMPTS):
            ax=fig.add_axes([(left+c*(side+gap))/width,
                             (bottom+(2-r)*(side+gap))/height,
                             side/width,side/height])
            matrix = data.loc[data.prompt_id==prompt].pivot(index='model',columns='distortion',values=metric).reindex(index=ASSESS_MODELS,columns=DISTORTIONS).to_numpy()*100
            assert np.isfinite(matrix).all()
            image=ax.imshow(matrix,cmap='viridis',vmin=0,vmax=100,aspect='equal')
            best=np.isclose(matrix,matrix.max(axis=0,keepdims=True),rtol=0,atol=1e-9)
            for i in range(5):
                for j in range(5):
                    ax.text(j,i,f'{matrix[i,j]:.0f}',ha='center',va='center',fontsize=6.2,
                            color='white',fontweight='bold' if best[i,j] else 'normal')
                    records.append(dict(metric=metric,prompt_id=prompt,model=ASSESS_MODELS[i],distortion=DISTORTIONS[j],value_pct=matrix[i,j],bold=bool(best[i,j])))
            ax.set_xticks(range(5),DIST_LABELS if r==2 else ['']*5,rotation=48,ha='right',fontsize=6.8)
            ax.set_yticks(range(5),ASSESS_LABELS if c==0 else ['']*5,fontsize=6.8)
            ax.tick_params(length=0,pad=3)
            if r==0: ax.set_title(f'P{c}',fontsize=8.7,fontweight='bold',pad=6)
            if c==0: ax.set_ylabel(label,fontsize=7.2,labelpad=5)
    cax=fig.add_axes([(left+4*side+3*gap+.10)/width,bottom/height,.075/width,grid_height/height])
    cb=fig.colorbar(image,cax=cax,ticks=[0,20,40,60,80,100]); cb.ax.tick_params(labelsize=7)
    save(fig,'assessment_prompt_distortion_heatmap_readable')
    pd.DataFrame(records).to_csv(OUT/'figure5_values_and_bold.csv',index=False)
    return {'source':str(path.relative_to(ROOT)),'sha256':sha256(path),'bold_rule':'Maximum unrounded model score within each metric/prompt/distortion column; exact ties retained.',
            'cell_text_color':'white','matrix_inches':side,'horizontal_gap_inches':gap,'vertical_gap_inches':gap,'colorbar_height_inches':grid_height,'cell_font_points':6.2}

def figure7():
    path=ROOT/'results/paper_metrics/reasoning/data/hedge_severity_association.csv'
    data=pd.read_csv(path)
    fig,ax=plt.subplots(figsize=(3.48,2.65))
    bottom=np.zeros(len(data)); x=np.arange(len(data))
    for severity,color in zip(['none','low','medium','high'],plt.get_cmap('viridis')(np.linspace(.12,.88,4))):
        values=data['pct_'+severity].to_numpy()
        ax.bar(x,values,bottom=bottom,color=color,label=severity.title(),width=.72)
        bottom+=values
    assert np.allclose(bottom,100)
    ax.set_ylim(0,100); ax.set_yticks(np.arange(0,101,20)); ax.tick_params(axis='y',labelsize=8)
    ax.set_xticks(x,['Baseline']+data.word.tolist()[1:],rotation=35,ha='right',fontsize=8)
    ax.set_ylabel('Predicted severity (%)',fontsize=8.5)
    ax.set_axisbelow(True); ax.grid(axis='y',color='.9',linewidth=.5)
    fig.legend(*ax.get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False,fontsize=7.6,handlelength=1.2,columnspacing=.9)
    fig.subplots_adjust(left=.15,right=.99,top=.975,bottom=.32)
    save(fig,'hedge_severity_distribution_readable')
    return {'source':str(path.relative_to(ROOT)),'sha256':sha256(path),'asterisks':False}

def figure8():
    delta,frames,sources=load_results()
    records=[]; cohort_samples={}; cohort_provenance=[]
    for name,run,_ in MODELS:
        frame=frames[name]
        ids=tuple(sorted(frame.index.get_level_values('image_id').unique()))
        assert len(ids)==100
        if ids not in cohort_samples:
            index=len(cohort_samples)
            samples=np.random.default_rng(BOOTSTRAP_SEED+index).integers(0,len(ids),(N_BOOTSTRAP,len(ids)))
            cohort_samples[ids]=(index,samples)
            cohort_provenance.append({'cohort_index':index,'seed':BOOTSTRAP_SEED+index,'ordered_image_ids':ids,'models':[]})
        index,samples=cohort_samples[ids]
        cohort_provenance[index]['models'].append(name)
        raw=pd.read_csv(ROOT/'results/evaluation/restoration'/run/'restoration_metrics_per_image.csv')
        source=raw.loc[raw.variant_type=='source'].set_index('image_id').reindex(ids)
        assert len(source)==100 and not source.index.duplicated().any()
        for prompt in PROMPTS:
            group=frame.xs(prompt,level='prompt_id').reindex(ids)
            for metric,direction in zip(METRICS,[1,1,1,-1]):
                paired=direction*(group[metric].to_numpy()-source[metric].to_numpy())
                np.testing.assert_allclose(paired,group[metric+'_improvement'].to_numpy(),rtol=0,atol=1e-9)
                assert np.isfinite(paired).all()
                means=paired[samples].mean(axis=1)
                lo,hi=np.percentile(means,[2.5,97.5])
                point=paired.mean()
                original=delta.loc[(delta.model==name)&(delta.prompt_id==prompt),metric+'_improvement'].item()
                assert np.isclose(point,original,rtol=0,atol=1e-9)
                records.append(dict(model=name,prompt_id=prompt,metric=metric,n=100,mean=point,ci_lower=lo,ci_upper=hi,bootstrap_replicates=N_BOOTSTRAP,cohort_index=index))
    table=pd.DataFrame(records)
    table.to_csv(OUT/'restoration_bootstrap_intervals.csv',index=False)
    np.savez_compressed(OUT/'restoration_bootstrap_indices.npz',**{f'cohort_{i}':s for i,s in cohort_samples.values()})
    fig,axes=plt.subplots(2,2,figsize=(13.5,6.2))
    colors=plt.get_cmap('viridis')(np.linspace(.10,.90,4)); x=np.arange(7)
    for ax,metric,title in zip(axes.flat,METRICS,['PSNR change (dB)','SSIM change','MS-SSIM change','LPIPS improvement']):
        for p,(prompt,color) in enumerate(zip(PROMPTS,colors)):
            rows=table.loc[(table.metric==metric)&(table.prompt_id==prompt)].set_index('model').reindex([m[0] for m in MODELS])
            pos=x+(p-1.5)*.205
            ax.bar(pos,rows['mean'],width=.20,color=color,edgecolor='white',linewidth=.4,label=f'R{p}')
            # Draw percentile bounds directly, even if skew places the mean outside a bound.
            ax.vlines(pos,rows.ci_lower,rows.ci_upper,color='.3',linewidth=.8,zorder=4)
            ax.hlines(rows.ci_lower,pos-.028,pos+.028,color='.3',linewidth=.8,zorder=4)
            ax.hlines(rows.ci_upper,pos-.028,pos+.028,color='.3',linewidth=.8,zorder=4)
        ax.axhline(0,color='.2',linewidth=.8)
        ax.axvline(4.5,color='.5',linestyle=':',linewidth=1)
        ax.set_title(title,fontsize=14)
        ax.set_xticks(x,['BAGEL','InternVL-U','MammothModa2','S1-Omni','SenseNova-U1','InstructIR','PromptFix'],rotation=25,ha='right',fontsize=11)
        if not ax.get_subplotspec().is_last_row():
            ax.tick_params(axis='x',labelbottom=False)
        ax.tick_params(axis='y',labelsize=11)
        ax.grid(axis='y',color='.88',linewidth=.7); ax.set_axisbelow(True)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False,fontsize=12)
    fig.subplots_adjust(left=.065,right=.995,top=.94,bottom=.19,hspace=.22,wspace=.13)
    save(fig,'restoration_changes_bootstrap')
    print(table.loc[(table.metric=='psnr')&table.model.isin(['InstructIR','S1-Omni-Image'])].to_string(index=False))
    return {'replicates':N_BOOTSTRAP,'interval':'Percentile 2.5%, 97.5%; ordinary image bootstrap of paired output-input changes.','cohorts':cohort_provenance,'metric_sources':sources,'repeat':1,'independent_inference_repeats':False}

def square(path,side=340):
    with Image.open(path) as im:
        # Same central-square convention as the original Figure 9 builder.
        return ImageOps.fit(im.convert('RGB'),(side,side),method=Image.Resampling.LANCZOS)

def image_axis(fig,x,y,side,width,height,image):
    ax=fig.add_axes([x/width,y/height,side/width,side/height])
    ax.imshow(image); ax.set_axis_off()
    return ax

def figure9():
    width=3.48; side=.715; gap=.04; left=.43; bottom=.23
    reference_extra_gap=.055
    height=bottom+6*side+5*gap+.21+reference_extra_gap
    fig=plt.figure(figsize=(width,height))
    image_id='0720_k'; entries=[]
    refs=[ROOT/f'data/restoration_benchmark100/images/{image_id}.png',ROOT/f'data/restoration_benchmark100/gt/{image_id}.png']
    for col,(path,title) in enumerate(zip(refs,['Input','Ground truth']),start=1):
        y=bottom+5*(side+gap)+reference_extra_gap
        image_axis(fig,left+col*(side+gap),y,side,width,height,square(path))
        fig.text((left+col*(side+gap)+side/2)/width,(y+side+.035)/height,title,ha='center',va='bottom',fontsize=7.5,fontweight='bold')
        entries.append({'role':title,'path':str(path.relative_to(ROOT)),'sha256':sha256(path)})
    ordered=[MODELS[i] for i in [1,2,3,4,0]]
    divider_y=bottom+4*(side+gap)+side+(gap+reference_extra_gap)/2
    fig.add_artist(plt.Line2D([left/width,(left+4*side+3*gap)/width],
                             [divider_y/height]*2,transform=fig.transFigure,
                             color='.78',linewidth=.4,linestyle=(0,(3,3))))
    labels={'InternVL-U':'InternVL-U','MammothModa2':'Mammoth\nModa2',
            'S1-Omni-Image':'S1-Omni\nImage','SenseNova-U1':'SenseNova\nU1','BAGEL':'BAGEL'}
    label_checks=[]
    for row,(name,run,_) in enumerate(ordered):
        y=bottom+(4-row)*(side+gap)
        label=fig.text((left-.19)/width,(y+side/2)/height,labels[name],ha='center',va='center',rotation=90,fontsize=6.8,fontweight='bold',linespacing=1.05)
        for col,prompt in enumerate(PROMPTS):
            path=ROOT/'results/restoration'/run/image_id/f'{image_id}_{prompt}.png'
            ax=image_axis(fig,left+col*(side+gap),y,side,width,height,square(path))
            if col==0: label_checks.append((label,ax))
            entries.append({'model':name,'prompt_id':prompt,'path':str(path.relative_to(ROOT)),'sha256':sha256(path)})
    for col in range(4):
        fig.text((left+col*(side+gap)+side/2)/width,(bottom-.055)/height,f'R{col}',ha='center',va='top',fontsize=8,fontweight='bold')
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for label,ax in label_checks:
        assert label.get_window_extent(renderer).x1 < ax.get_window_extent(renderer).x0, label.get_text()
    save(fig,'0720_k_restoration_single_column')
    return {'image_id':image_id,'tile_inches':side,'horizontal_gap_inches':gap,'vertical_gap_inches':gap,
            'reference_gap_inches':gap+reference_extra_gap,'entries':entries}

def figure11():
    source=json.loads((OUT/'failure_source_matches.json').read_text())
    matches={(e['original_row'],e['original_column']):e for e in source['entries']}
    # Manual descriptive categories, chosen after viewing the existing gallery.
    categories=[('Artifacts',[(1,7),(3,3)]),
                ('Hallucinations',[(4,5),(4,7)]),
                ('Text over image',[(1,2),(2,3)]),
                ('Text only',[(4,1),(4,2)]),
                ('Underwater scenarios',[(1,6),(5,8)]),
                ('Mixed',[(3,1),(4,8)])]
    width=7.16; side=1.06; gap=.045; groupgap=.22; left=.03
    rowstep=side+.53; bottom=.22; height=2*rowstep+.04
    fig=plt.figure(figsize=(width,height)); selected=[]
    for n,(category,keys) in enumerate(categories):
        r,c=divmod(n,3); x=left+c*(2*side+gap+groupgap); y=bottom+(1-r)*rowstep
        fig.text((x+side+gap/2)/width,(y+side+.065)/height,category,ha='center',va='bottom',fontsize=9,fontweight='bold')
        for j,key in enumerate(keys):
            item=matches[key]
            if item.get('selection_method') == 'Manual review of validated shared100 output':
                assert item['reviewed_category'] == category
            else:
                assert item['signature_mse']<.015,item
            path=ROOT/item['output_path']
            assert sha256(path)==item['output_sha256']
            image_axis(fig,x+j*(side+gap),y,side,width,height,square(path))
            label=item['model']+' · '+item['prompt_id'].split('_')[0]+'\n'+item['image_id']
            fig.text((x+j*(side+gap)+side/2)/width,(y-.035)/height,label,ha='center',va='top',fontsize=6.7,linespacing=1.1)
            selected.append(dict(category=category,**item))
    save(fig,'restoration_failures_categorized')
    return {'classification':'Manual, illustrative and overlapping; two examples per category. Validated shared100 MammothModa2 examples were visually reviewed against input and GT; remaining examples retained. No prevalence or automatic classification claimed.','original_gallery_sha256':source['original_gallery_sha256'],'entries':selected}

def main():
    OUT.mkdir(parents=True,exist_ok=True); style()
    provenance={'figure5':figure5(),'figure7':figure7(),'figure8':figure8(),'figure9':figure9(),'figure11':figure11()}
    provenance['script_sha256']=sha256(Path(__file__))
    (OUT/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print('Revised figures written to',FIG)

if __name__=='__main__': main()
