"""Şekil 13: bozulmalara dayanıklılık grafiği (Türkçe etiketlerle, outputs/challenges/robustness.csv dosyasından).
    python -m src.fig_robustness_tr outputs/challenges/robustness.csv outputs/challenges/fig_robustness.png
"""
import pandas as pd, sys
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
d=pd.read_csv(sys.argv[1])
names={'gaussian_noise':'Gauss gürültüsü (σ = 0,02/0,05/0,10)','rician_noise':'Rician gürültüsü (σ = 0,02/0,05/0,10)',
       'gaussian_blur':'Gauss bulanıklığı (σ = 1/2/3 piksel)','jpeg':'JPEG sıkıştırma (kalite 50/25/10)',
       'contrast':'Kontrast azaltma (0,8/0,6/0,4)','bias_field':'Yanlılık alanı (0,2/0,4/0,6)'}
runs={'convnext_tiny_tuned_s42':('ConvNeXt-T (HPO)','o','-','#1f77b4'),'mwca_net_tuned_s42':('MWCA-Net (HPO)','s','--','#ff7f0e')}
fig,axs=plt.subplots(2,3,figsize=(10,5.6),sharey=True)
for ax,(k,t) in zip(axs.flat,names.items()):
    for r,(lab,mk,ls,c) in runs.items():
        sub=d[(d.run==r)&(d.corruption==k)].sort_values('severity')
        clean=d[(d.run==r)&(d.corruption=='clean')]
        x=[0]+list(sub.severity); y=list(clean.macro_f1)+list(sub.macro_f1)
        ax.plot(x,y,marker=mk,ls=ls,color=c,label=lab)
    ax.set_title(t,fontsize=9.5); ax.set_xticks([0,1,2,3]); ax.grid(alpha=0.3)
    ax.set_xlabel('Şiddet düzeyi (0 = temiz)',fontsize=9)
for a in axs[:,0]: a.set_ylabel('Test macro F1',fontsize=9)
axs[0,0].legend(fontsize=8.5,loc='lower left')
fig.suptitle('Bozulmalara dayanıklılık (test kümesi, tohum 42)',fontsize=11)
plt.tight_layout(rect=(0,0,1,0.96)); fig.savefig(sys.argv[2],dpi=300)
