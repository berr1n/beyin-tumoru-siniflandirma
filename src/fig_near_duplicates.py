"""Ek D, Şekil D8: pHash yakın kopya çifti örnekleri.
    python -m src.fig_near_duplicates outputs/metadata.csv outputs/figures/fig_near_duplicates.png data/raw
"""
import h5py, numpy as np, csv, sys
from pathlib import Path
RAW = Path(sys.argv[3]) if len(sys.argv) > 3 else Path('data/raw')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
meta={r['id']:r for r in csv.DictReader(open(sys.argv[1]))}
TR={'meningioma':'menenjiom','glioma':'glioma','pituitary':'hipofiz'}
def load(i):
    with h5py.File(RAW.glob(f'**/{int(i)}.mat').__next__(),'r') as f:
        im=np.array(f['cjdata']['image']).T.astype(np.float32)
    lo,hi=np.percentile(im,[0.5,99.5]); return np.clip((im-lo)/(hi-lo),0,1)
pairs=[('0052','0053',0,'Aynı hasta, komşu kesit'),('0052','0071',4,'Farklı hasta, aynı sınıf'),
       ('0154','0161',4,'Farklı hasta, aynı sınıf'),('0212','0390',4,'Farklı hasta, aynı sınıf')]
fig,ax=plt.subplots(2,4,figsize=(8,4.9),gridspec_kw=dict(wspace=0.06))
for k,(a,b,h,lab) in enumerate(pairs):
    r,c=divmod(k,2)
    for j,i in enumerate((a,b)):
        m=meta[i]; x=ax[r][c*2+j]; x.imshow(load(i),cmap='gray'); x.set_xticks([]); x.set_yticks([])
        x.set_title(f"#{int(i)} · {TR[m['class']]}\nhasta {m['pid']}",fontsize=8.5)
fig.suptitle('pHash yakın kopya taraması: eşleşen çift örnekleri',fontsize=11,y=0.98)
plt.subplots_adjust(left=0.02,right=0.98,top=0.86,bottom=0.08,hspace=0.45,wspace=0.06)
for k,(a,b,h,lab) in enumerate(pairs):
    r,c=divmod(k,2); p1=ax[r][c*2].get_position(); p2=ax[r][c*2+1].get_position()
    fig.text((p1.x0+p2.x1)/2,p1.y0-0.015,f"({'abcd'[k]}) {lab}, Hamming = {h}",ha='center',va='top',fontsize=9)
fig.savefig(sys.argv[2],dpi=300)
