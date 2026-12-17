"""Exact tensor diagram for the full HybridNet default architecture."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

def draw(out, flags=None):
    flags = flags or dict(attention=True, oov_trainable=False, augment=False)
    fig,ax=plt.subplots(figsize=(9,8));ax.set_xlim(0,10);ax.set_ylim(0,10);ax.axis('off')
    def box(x,y,w,h,title,detail):
        ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=.09',facecolor='#f1f5f9',edgecolor='#17365d',linewidth=1.25));ax.text(x,y+.15,title,ha='center',va='center',fontsize=11,weight='bold',color='#17365d');ax.text(x,y-.19,detail,ha='center',va='center',fontsize=9,color='#263442')
    def arrow(a,b):ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='-|>',color='#506477',lw=1.35))
    ax.text(5,9.7,'DineAssist HybridNet'+(' v2' if flags.get('augment') else '')+' — Full Proposed Architecture',ha='center',fontsize=14,weight='bold',color='#17365d')
    box(5,8.9,5.8,.8,'Token IDs + padding mask','(B, 48) each');box(5,7.65,5.8,.8,'GloVe-100d embedding','GloVe rows frozen, typo rows trained → (B, 48, 100)' if flags.get('oov_trainable') else 'frozen, ~50k-word vocabulary → (B, 48, 100)');arrow((5,8.43),(5,8.11));
    box(2.55,6.1,4.35,1.05,'Multi-scale CNN','3 × 64 filters; kernels 3, 5, 7\n(B, 48, 192)');box(7.45,6.1,4.35,1.05,'Bidirectional LSTM','96 hidden units / direction\n(B, 48, 192)');arrow((4.4,7.18),(2.55,6.71));arrow((5.6,7.18),(7.45,6.71))
    box(5,4.65,6,.85,'Concatenate + LayerNorm','(B, 48, 384)');arrow((2.55,5.49),(4.4,5.16));arrow((7.45,5.49),(5.6,5.16));
    box(5,3.35,6,.9,'Masked additive attention + pooling' if flags.get('attention') else 'Masked mean pooling','weights (B, 48) → pooled (B, 384)' if flags.get('attention') else 'average over real tokens → (B, 384)');arrow((5,4.15),(5,3.88));
    box(5,2.05,6,.8,'Dense + ReLU + dropout (0.3)','(B, 128)');arrow((5,2.83),(5,2.52));
    box(5,.85,6,.8,'Linear classifier / softmax','logits (B, 32) → intent probabilities');arrow((5,1.58),(5,1.32));ax.text(5,.10,'Training objective: Focal Loss (γ = 2); B = batch size'+('; training data + food-mention augmentation.' if flags.get('augment') else '.'),ha='center',fontsize=9,color='#263442');fig.savefig(out,dpi=300,bbox_inches='tight',pad_inches=.12);plt.close(fig)
if __name__=='__main__':
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from src import lab4_config
    out=lab4_config.paths()['out']/'plots'/'architecture.png';out.parent.mkdir(parents=True,exist_ok=True);draw(out,lab4_config.variants()['full']);print(out)
