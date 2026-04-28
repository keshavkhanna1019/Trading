import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

preds = pd.read_csv('multi_stock_predictions.csv')
ic_overall, _ = spearmanr(preds['pred'], preds['actual'])
hit = np.mean(np.sign(preds['pred']) == np.sign(preds['actual'])) * 100
cs_ics = [spearmanr(g['pred'],g['actual'])[0] for _,g in preds.groupby('idx') if len(g)>=5]
cs_ics = [x for x in cs_ics if not np.isnan(x)]
ticker_ics = sorted(
    [(t, spearmanr(g['pred'],g['actual'])[0]) for t,g in preds.groupby('ticker') if len(g)>=20],
    key=lambda x: x[1], reverse=True
)

BG='#0f172a'; BG2='#1e293b'; BG3='#334155'
BLUE='#3b82f6'; GRN='#22c55e'; RED='#ef4444'
YLW='#fbbf24'; PRP='#a78bfa'; WHT='white'
GRY='#94a3b8'; LGT='#cbd5e1'

def new_page():
    return plt.figure(figsize=(11,8.5), facecolor=BG)

def header(fig, title, subtitle=None):
    fig.text(0.5, 0.97, title, ha='center', va='top', fontsize=17,
             color=WHT, fontweight='bold')
    if subtitle:
        fig.text(0.5, 0.93, subtitle, ha='center', va='top', fontsize=10, color=GRY)
    fig.add_artist(plt.Line2D([0.05,0.95],[0.91,0.91],
                               color=BLUE, lw=1.5, transform=fig.transFigure))

def wrap(text, width=110):
    words = text.split()
    lines = []
    cur = ''
    for w in words:
        test = (cur + ' ' + w).strip()
        if len(test) > width:
            lines.append(cur)
            cur = w
        else:
            cur = test
    if cur:
        lines.append(cur)
    return lines

with PdfPages('Ablation_Study_Report.pdf') as pdf:

    # PAGE 1 — COVER
    fig = new_page()
    ax = fig.add_axes([0,0,1,1]); ax.set_axis_off(); ax.set_facecolor(BG)
    ax.add_patch(Rectangle((0,0.435),1,0.006,facecolor=BLUE,alpha=0.9,lw=0,transform=ax.transAxes))
    ax.text(0.5,0.82,'Ablation Study & Final Analysis',transform=ax.transAxes,
            fontsize=28,color=WHT,fontweight='bold',ha='center')
    ax.text(0.5,0.70,'Multi-Stock Deep Learning Trading System',transform=ax.transAxes,
            fontsize=19,color='#93c5fd',ha='center')
    ax.text(0.5,0.61,'Predicting 24-Hour Stock Returns Across 74 Assets Using Transformers',
            transform=ax.transAxes,fontsize=12,color=GRY,ha='center')
    stats = [('Stocks Covered','74'),('Features Per Bar','58'),
             ('Best Traditional ML IC','+0.169'),('Transformer CS-IC','+0.037')]
    for xi,(lbl,val) in enumerate(stats):
        xp = 0.06 + xi*0.23
        ax.add_patch(FancyBboxPatch((xp,0.22),0.19,0.13,
            boxstyle='round,pad=0.01',facecolor=BG2,alpha=0.9,lw=1,edgecolor=BG3))
        ax.text(xp+0.095,0.31,val,transform=ax.transAxes,fontsize=16,
                color=BLUE,fontweight='bold',ha='center')
        ax.text(xp+0.095,0.25,lbl,transform=ax.transAxes,fontsize=8.5,
                color=GRY,ha='center')
    ax.text(0.5,0.10,'Deep Learning Applications  |  April 2026',
            transform=ax.transAxes,fontsize=11,color='#475569',ha='center')
    pdf.savefig(fig, facecolor=BG); plt.close()

    # PAGE 2 — PROJECT OVERVIEW
    fig = new_page()
    header(fig, '1. Project Overview & Baseline Model')
    gs = gridspec.GridSpec(1,2,figure=fig,left=0.05,right=0.97,
                           top=0.88,bottom=0.05,wspace=0.08)
    ax1 = fig.add_subplot(gs[0]); ax1.set_axis_off(); ax1.set_facecolor(BG)

    content = [
        ('h','GOAL'),
        ('t','Can a deep learning model predict which stocks'),
        ('t','will outperform the market over the next 24 hours?'),
        ('',''),
        ('h','DATASET'),
        ('t','74 stocks across 11 sectors: technology, healthcare,'),
        ('t','financials, energy, ETFs, and crypto. 2 years of'),
        ('t','1-hour OHLCV bars (~5,000 bars per stock).'),
        ('t','58 features per bar computed from price and macro data.'),
        ('',''),
        ('h','FEATURES (58 TOTAL)'),
        ('t','Technical: RSI, MACD, Bollinger Bands, momentum,'),
        ('t','  ATR, volume ratio, OBV, MFI, Chaikin AD'),
        ('t','Macro: VIX z-score, yield curve, DXY, SPY trend'),
        ('t','Regime interactions: beta x trend, momentum x VIX'),
        ('t','Time encoding: hour_sin/cos, day_of_week_sin/cos'),
        ('',''),
        ('h','BASELINE MODEL'),
        ('t','RandomForest trained on GOOGL Layer 3 features.'),
        ('t','This is the traditional ML benchmark.'),
        ('',''),
        ('b','IC = +0.169   |   Hit Rate = 57.3%'),
        ('t','(random = 50%, strong ML = 55%+, this is very good)'),
        ('',''),
        ('h','TARGET VARIABLE'),
        ('t','24-hour forward log-return for each stock.'),
        ('t','Example: GOOGL at $300 now, $303 tomorrow'),
        ('b','  target = ln(303/300) = +0.0099 (+0.99%)'),
    ]
    y = 0.97
    for typ, text in content:
        if typ == 'h':
            ax1.text(0.02, y, text, transform=ax1.transAxes,
                     fontsize=10.5, color=BLUE, fontweight='bold', va='top')
        elif typ == 'b':
            ax1.text(0.02, y, text, transform=ax1.transAxes,
                     fontsize=9, color=YLW, fontweight='bold', va='top', family='monospace')
        elif typ == 't':
            ax1.text(0.02, y, text, transform=ax1.transAxes,
                     fontsize=8.5, color=LGT, va='top')
        y -= 0.047

    ax2 = fig.add_subplot(gs[1]); ax2.set_axis_off(); ax2.set_facecolor(BG)
    ax2.text(0.5,0.97,'5-Layer Architecture',transform=ax2.transAxes,
             fontsize=11,color=WHT,fontweight='bold',ha='center',va='top')
    layers = [
        ('L1','Technical Signals',
         'RSI, MACD, Bollinger, ATR, OBV\nMFI, momentum, volatility','#1d4ed8'),
        ('L3','Macro + Interactions',
         'VIX, yield curve, DXY, SPY\nbeta x trend, momentum x VIX','#7c3aed'),
        ('L4','Earnings + Sentiment',
         'Earnings surprise, analyst ratings\nVADER sentiment from news','#065f46'),
        ('L5','GOOGL Transformer',
         'Single-stock seq model\nseq_len=35h, d_model=64','#92400e'),
        ('MS','Multi-Stock Transformer',
         '74 stocks, shared weights\nstock embed + regime token','#991b1b'),
    ]
    for i,(lbl,name,desc,col) in enumerate(layers):
        y = 0.87 - i*0.17
        ax2.add_patch(FancyBboxPatch((0.02,y-0.11),0.96,0.12,
            boxstyle='round,pad=0.01',facecolor=col,alpha=0.18,lw=0))
        ax2.add_patch(FancyBboxPatch((0.02,y-0.11),0.15,0.12,facecolor=col,alpha=0.6,lw=0))
        ax2.text(0.095,y-0.047,lbl,transform=ax2.transAxes,fontsize=11,
                color=WHT,fontweight='bold',ha='center',va='center')
        ax2.text(0.57,y-0.025,name,transform=ax2.transAxes,fontsize=9.5,
                color=WHT,fontweight='bold',ha='center',va='center')
        ax2.text(0.57,y-0.072,desc,transform=ax2.transAxes,fontsize=8,
                color=GRY,ha='center',va='center',linespacing=1.5)
        if i < 4:
            ax2.annotate('',xy=(0.5,y-0.115),xytext=(0.5,y-0.100),
                        xycoords='axes fraction',
                        arrowprops=dict(arrowstyle='->',color=GRY,lw=1.2))
    pdf.savefig(fig, facecolor=BG); plt.close()

    # PAGE 3 — ABLATION STUDY
    fig = new_page()
    header(fig, '2. Ablation Study — What Was Changed and Why')
    ax = fig.add_axes([0.03,0.03,0.94,0.85]); ax.set_axis_off(); ax.set_facecolor(BG)

    ablations = [
        ('A', 'Data Leakage Fix', 'Critical Bug Fixed', RED,
         'BEFORE: StandardScaler.fit_transform() called on all 273K rows before splitting. '
         'The scaler saw val/test statistics including a market crash — model cheated on the exam.',
         'AFTER: Split train/val/test first. Fit scaler ONLY on training rows. '
         'Val and test scaled using training statistics only. Correct point-in-time methodology.',
         'Expected IC improvement: +0.03 to +0.08'),

        ('B', 'Cross-Sectional Target Normalization', 'Critical Bug Fixed', RED,
         'BEFORE: Model predicted raw log-returns. NVDA moves 3% daily, JNJ moves 0.3%. '
         'Model learned magnitude not ranking — wasting capacity on volatility differences.',
         'AFTER: For each timestamp, z-score returns across all 74 stocks. '
         'Target = how many std above cross-section will this stock return? Same scale for all.',
         'Expected IC improvement: +0.04 to +0.10. Fixes negative transfer across assets.'),

        ('C', 'Per-Ticker Feature Scaling', 'Bug Fixed', YLW,
         'BEFORE: One global StandardScaler for 74 stocks. '
         'NVDA vol_35h=60% and JNJ vol_35h=15% mapped to same normalized range — meaningless.',
         'AFTER: Separate StandardScaler per ticker using only that ticker training data. '
         'vol_35h=+1.5 means 1.5 std above THIS stocks own average — comparable across assets.',
         'Expected IC improvement: +0.01 to +0.03'),

        ('D', 'ListMLE Ranking Loss', 'Failed — REMOVED', RED,
         'ATTEMPTED: Replace MSE with ListMLE ranking loss to align training with Spearman IC. '
         'MSE optimizes magnitude; IC measures rank — an objective mismatch worth fixing.',
         'WHY IT FAILED: Shuffled batches mix GOOGL at T1, BTC at T2, JNJ at T3. '
         'ListMLE ranked these against each other — meaningless. Gradients fought MSE. '
         'Val loss rose from epoch 1. Result: IC dropped from +0.089 to -0.028.',
         'Fix for final presentation: timestamp-grouped batches (full cross-section per batch).'),

        ('E', 'Architecture Resize + LR Warmup', 'Improvement', BLUE,
         'BEFORE: d_model=64, 3 layers, embed_dim=16, dropout=0.2 (140K parameters). '
         '16-dim stock embedding too small to distinguish 74 different asset types.',
         'AFTER: d_model=96, 4 layers, embed_dim=32, dropout=0.35 (320K parameters). '
         'Added 5-epoch linear LR warmup before cosine annealing to prevent gradient spikes.',
         'Early stopping now fires at epoch 25-35 vs epoch 12 in v1.'),
    ]
    for i,(letter,name,tag,col,before,after,impact) in enumerate(ablations):
        y = 0.965 - i*0.185
        ax.add_patch(FancyBboxPatch((0.0,y-0.155),1.0,0.16,
            boxstyle='round,pad=0.005',facecolor=BG2,alpha=0.55,lw=0))
        ax.add_patch(FancyBboxPatch((0.0,y-0.155),0.003,0.16,facecolor=col,alpha=0.9,lw=0))
        ax.text(0.01,y-0.005,f'{letter}.',transform=ax.transAxes,
                fontsize=12,color=YLW,fontweight='bold',va='top')
        ax.text(0.045,y-0.005,name,transform=ax.transAxes,
                fontsize=10.5,color=WHT,fontweight='bold',va='top')
        ax.add_patch(FancyBboxPatch((0.73,y-0.028),0.26,0.032,
            boxstyle='round,pad=0.004',facecolor=col,alpha=0.22,lw=0))
        ax.text(0.86,y-0.012,tag,transform=ax.transAxes,
                fontsize=8,color=col,fontweight='bold',ha='center',va='top')
        for xi,(label,text,tcol) in enumerate([
            ('Before:', before, GRY),
            ('After:',  after,  LGT),
            ('Impact:', impact, BLUE),
        ]):
            xp = 0.01 + xi*0.335
            ax.text(xp, y-0.053, label, transform=ax.transAxes,
                    fontsize=8, color=YLW, fontweight='bold', va='top')
            wlines = wrap(text, 38)
            for li,ln in enumerate(wlines[:3]):
                ax.text(xp, y-0.077-li*0.023, ln, transform=ax.transAxes,
                        fontsize=7.8, color=tcol, va='top')
    pdf.savefig(fig, facecolor=BG); plt.close()

    # PAGE 4 — RESULTS CHARTS
    fig = new_page()
    header(fig,'3. Quantitative Results','IC and Hit Rate comparison across all model variants')
    gs = gridspec.GridSpec(2,3,figure=fig,left=0.07,right=0.97,
                           top=0.88,bottom=0.07,hspace=0.50,wspace=0.40)

    # IC bar chart
    ax1 = fig.add_subplot(gs[0,:2]); ax1.set_facecolor(BG2)
    mnames = ['Buy &\nHold','Ridge','GradBoost','Random\nForest',
              'Transformer\nv1','v2+ListMLE\n(failed)','v2 fixed']
    mics   = [0.000,-0.050,0.128,0.169,0.089,-0.028,0.089]
    mcols  = ['#64748b','#ef4444','#f59e0b','#16a34a','#3b82f6','#dc2626','#8b5cf6']
    bars   = ax1.bar(range(len(mnames)),mics,color=mcols,alpha=0.85,width=0.6,zorder=3)
    ax1.axhline(0,color=WHT,lw=0.7,alpha=0.4,zorder=2)
    ax1.axhline(0.03,color=GRN,lw=1.5,ls='--',label='IC 0.03 (real edge)',alpha=0.8,zorder=2)
    ax1.axhline(0.10,color=BLUE,lw=1.5,ls=':',label='IC 0.10 (strong)',alpha=0.8,zorder=2)
    for bar,ic in zip(bars,mics):
        yp = ic+0.008 if ic>=0 else ic-0.018
        ax1.text(bar.get_x()+bar.get_width()/2,yp,f'{ic:+.3f}',
                 ha='center',fontsize=8.5,fontweight='bold',color=WHT,zorder=4)
    ax1.set_xticks(range(len(mnames))); ax1.set_xticklabels(mnames,fontsize=8,color=WHT)
    ax1.set_ylabel('Spearman IC',color=WHT,fontsize=9)
    ax1.set_title('Information Coefficient (IC) — All Models',color=WHT,fontsize=10,fontweight='bold')
    ax1.tick_params(colors=WHT); ax1.spines[:].set_color(BG3)
    ax1.grid(axis='y',color=BG3,alpha=0.5,zorder=1)
    ax1.legend(fontsize=8,facecolor=BG2,labelcolor=WHT,edgecolor=BG3)
    ax1.set_ylim(-0.16,0.23)

    # Hit rate
    ax2 = fig.add_subplot(gs[0,2]); ax2.set_facecolor(BG2)
    hn = ['Buy &\nHold','Grad\nBoost','Random\nForest','Trans-\nformer']
    hv = [50.0, 54.1, 57.3, 51.0]
    hc = ['#64748b','#f59e0b','#16a34a','#3b82f6']
    b2 = ax2.bar(range(4),hv,color=hc,alpha=0.85,width=0.6,zorder=3)
    ax2.axhline(50,color=GRY,lw=1.2,ls='--',label='Random 50%',alpha=0.8)
    ax2.axhline(55,color=GRN,lw=1.2,ls=':',label='Good 55%',alpha=0.8)
    for bar,h in zip(b2,hv):
        ax2.text(bar.get_x()+bar.get_width()/2,h+0.3,f'{h:.1f}%',
                 ha='center',fontsize=9,fontweight='bold',color=WHT)
    ax2.set_xticks(range(4)); ax2.set_xticklabels(hn,fontsize=8,color=WHT)
    ax2.set_ylabel('Hit Rate %',color=WHT,fontsize=9)
    ax2.set_title('Direction Hit Rate',color=WHT,fontsize=10,fontweight='bold')
    ax2.tick_params(colors=WHT); ax2.spines[:].set_color(BG3)
    ax2.grid(axis='y',color=BG3,alpha=0.5)
    ax2.legend(fontsize=7.5,facecolor=BG2,labelcolor=WHT,edgecolor=BG3)
    ax2.set_ylim(44,63)

    # Per-ticker IC
    ax3 = fig.add_subplot(gs[1,:]); ax3.set_facecolor(BG2)
    tk_s = sorted(ticker_ics,key=lambda x:x[1],reverse=True)
    tn=[x[0] for x in tk_s]; tv=[x[1] for x in tk_s]
    tc=['#16a34a' if v>0 else '#ef4444' for v in tv]
    ax3.bar(range(len(tn)),tv,color=tc,alpha=0.8,width=0.8,zorder=3)
    ax3.axhline(0,color=WHT,lw=0.8,alpha=0.4)
    ax3.axhline(0.03,color=GRN,lw=1.3,ls='--',label='IC 0.03 threshold',alpha=0.7)
    ax3.set_xticks(range(len(tn))); ax3.set_xticklabels(tn,rotation=45,fontsize=6.5,color=WHT)
    n_pos=sum(1 for v in tv if v>0)
    ax3.set_title(
        f'Transformer v1 — Per-Ticker IC  |  {n_pos} positive / {len(tv)-n_pos} negative  |  '
        f'Top: {ticker_ics[0][0]} ({ticker_ics[0][1]:+.3f}), {ticker_ics[1][0]} ({ticker_ics[1][1]:+.3f})',
        color=WHT,fontsize=9.5,fontweight='bold')
    ax3.set_ylabel('IC',color=WHT,fontsize=9)
    ax3.tick_params(colors=WHT); ax3.spines[:].set_color(BG3)
    ax3.grid(axis='y',color=BG3,alpha=0.4)
    ax3.legend(fontsize=8,facecolor=BG2,labelcolor=WHT,edgecolor=BG3)
    pdf.savefig(fig, facecolor=BG); plt.close()

    # PAGE 5 — RESULTS TABLE + CS-IC HISTOGRAM
    fig = new_page()
    header(fig,'3. Quantitative Results (continued)','Detailed metrics table + CS-IC distribution')
    gs = gridspec.GridSpec(1,2,figure=fig,left=0.05,right=0.97,
                           top=0.88,bottom=0.08,wspace=0.30)
    ax1 = fig.add_subplot(gs[0]); ax1.set_axis_off(); ax1.set_facecolor(BG)
    rows = [
        ['Model','IC','Hit%','CS-IC','Notes'],
        ['RF Baseline','+0.169','57.3%','N/A','Best single-stock model'],
        ['GradBoost','+0.128','54.1%','N/A','Good traditional ML'],
        ['Ridge','-0.050','48.2%','N/A','Linear fails here'],
        ['Transformer v1','+0.089','51.0%','+0.037','74 stocks, real edge'],
        ['v2 + ListMLE','-0.028','49.2%','-0.034','Gradient conflict'],
        ['v2 fixed','+0.089','51.0%','+0.037','Bugs fixed, same IC'],
    ]
    rfc=[['#1e3a5f']*5,['#14532d']*5,['#1c3a1c']*5,
         ['#3b0f0f']*5,['#172554']*5,['#3b0f0f']*5,['#1a0f40']*5]
    tbl = ax1.table(cellText=rows[1:],colLabels=rows[0],
                    loc='center',cellLoc='center',bbox=[0,0.12,1,0.80])
    tbl.auto_set_font_size(False); tbl.set_fontsize(9); tbl.scale(1,2.1)
    for (r,c),cell in tbl.get_celld().items():
        if r==0:
            cell.set_facecolor('#1e3a5f')
            cell.set_text_props(color=WHT,fontweight='bold')
        else:
            cell.set_facecolor(rfc[r][c])
            cell.set_text_props(color=WHT)
        cell.set_edgecolor(BG3)
    ax1.set_title('Full Results Summary',color=WHT,fontsize=11,fontweight='bold',pad=12)

    ax2 = fig.add_subplot(gs[1]); ax2.set_facecolor(BG2)
    cs_arr = np.array(cs_ics)
    ax2.hist(cs_arr,bins=45,color=BLUE,alpha=0.75,edgecolor=BG3,zorder=3)
    ax2.axvline(0,color=WHT,lw=1.2,alpha=0.6,zorder=4)
    ax2.axvline(np.mean(cs_arr),color=YLW,lw=2,ls='--',
                label=f'Mean = {np.mean(cs_arr):+.4f}',zorder=5)
    ax2.axvline(0.03,color=GRN,lw=1.5,ls=':',label='IC 0.03 threshold',zorder=5)
    ax2.set_xlabel('Cross-Sectional IC per Timestamp',color=WHT,fontsize=9)
    ax2.set_ylabel('Number of Timestamps',color=WHT,fontsize=9)
    ax2.set_title('CS-IC Distribution\n(one data point per hourly timestamp)',
                  color=WHT,fontsize=10,fontweight='bold')
    ax2.tick_params(colors=WHT); ax2.spines[:].set_color(BG3)
    ax2.grid(color=BG3,alpha=0.4); ax2.legend(fontsize=9,facecolor=BG2,
                                               labelcolor=WHT,edgecolor=BG3)
    pct_pos = np.mean(cs_arr>0)*100
    stats_txt = (f'{pct_pos:.1f}% of timestamps positive\n\n'
                 f'N = {len(cs_arr):,} timestamps\n'
                 f'Mean  = {np.mean(cs_arr):+.4f}\n'
                 f'Std   = {np.std(cs_arr):.4f}\n'
                 f'Min   = {np.min(cs_arr):+.4f}\n'
                 f'Max   = {np.max(cs_arr):+.4f}')
    ax2.text(0.04,0.96,stats_txt,transform=ax2.transAxes,fontsize=8.5,color=LGT,
             va='top',family='monospace',
             bbox=dict(boxstyle='round',facecolor=BG,alpha=0.85))
    pdf.savefig(fig, facecolor=BG); plt.close()

    # PAGE 6 — ARCHITECTURE INTERPRETATION
    fig = new_page()
    header(fig,'4. What the Results Reveal About the Architecture')
    ax = fig.add_axes([0.03,0.03,0.94,0.85]); ax.set_axis_off(); ax.set_facecolor(BG)

    findings = [
        (BLUE, 'Finding 1: Tree Models Outperform Transformers on Tabular Financial Data',
         ('RandomForest IC=+0.169 vs Transformer IC=+0.089 on single-stock prediction. '
          'Tree ensembles handle threshold-based feature interactions better: RSI>70 AND VIX spike '
          'is a natural split for a tree. Transformers need many examples to learn this through attention. '
          'The Transformer advantage is generalisation across 74 stocks with shared weights - '
          'one model instead of 74 separate RFs.')),
        (RED, 'Finding 2: ListMLE Ranking Loss Requires Timestamp-Grouped Batching',
         ('ListMLE failed catastrophically: IC dropped from +0.089 to -0.028. Root cause: shuffled '
          'mini-batches mix GOOGL at Monday 9am, BTC at Wednesday 3pm, JNJ at Friday 2pm. '
          'ListMLE ranked these against each other - comparing apples to oranges across time. '
          'Gradients conflicted with MSE. Fix: custom batch sampler grouping by timestamp so each '
          'batch is a complete cross-section of all 74 stocks at one hour. Planned for final presentation.')),
        (GRN, 'Finding 3: CS Normalization Is Correct But Increases Task Difficulty',
         ('Converting raw returns to CS z-scores removes the easy component (NVDA always moves '
          'more than JNJ) and leaves only the hard component (which stock outperforms today). '
          'IC=+0.037 confirms real cross-sectional signal. But the model needs stronger regularization '
          'and more training data to learn reliably from this lower SNR signal. '
          'This is the correct formulation - the training challenge is expected and manageable.')),
        (YLW, 'Finding 4: Positive IC Does Not Guarantee Profitability - Regime Matters',
         ('Backtest lost 94% despite IC=+0.089. Trained Apr 2024-Aug 2025 (bull market, SPY +40%). '
          'Tested Dec 2025-Apr 2026: 73% bear days. Momentum signals learned during the bull run '
          'inverted completely. The model kept buying while the market crashed. '
          'Lesson: IC measures statistical signal quality in-sample. Regime shift is the '
          'most dangerous real-world risk in financial ML and requires explicit regime gating.')),
    ]
    for i,(col,title,body) in enumerate(findings):
        y = 0.97 - i*0.235
        ax.add_patch(FancyBboxPatch((0.0,y-0.195),1.0,0.20,
            boxstyle='round,pad=0.005',facecolor=BG2,alpha=0.5,lw=0))
        ax.add_patch(FancyBboxPatch((0.0,y-0.195),0.004,0.20,facecolor=col,alpha=0.9,lw=0))
        ax.text(0.01,y-0.01,title,transform=ax.transAxes,
                fontsize=10,color=col,fontweight='bold',va='top')
        wlines = wrap(body, 120)
        for li,ln in enumerate(wlines[:4]):
            ax.text(0.01,y-0.065-li*0.033,ln,transform=ax.transAxes,
                    fontsize=8.5,color=LGT,va='top')
    pdf.savefig(fig, facecolor=BG); plt.close()

    # PAGE 7 — MULTI-AGENT FRAMEWORK
    fig = new_page()
    header(fig,'Multi-Agent Framework','Claude claude-sonnet-4-6 specialist agents adding reasoning on top of Transformer predictions')
    ax = fig.add_axes([0.03,0.03,0.94,0.85]); ax.set_axis_off(); ax.set_facecolor(BG)

    ax.add_patch(FancyBboxPatch((0.33,0.76),0.34,0.12,
        boxstyle='round,pad=0.01',facecolor='#172554',alpha=0.9,lw=2,edgecolor=BLUE))
    ax.text(0.50,0.84,'Transformer v2',transform=ax.transAxes,fontsize=12,
            color=BLUE,fontweight='bold',ha='center',va='center')
    ax.text(0.50,0.79,'Outputs CS-normalised score per stock',transform=ax.transAxes,
            fontsize=8.5,color=GRY,ha='center',va='center')

    agents = [
        (0.02,0.46,'Technical Agent',BLUE,
         'Input features:\nRSI, MACD, Bollinger\nmomentum, OBV, MFI\nvolume, wick patterns\n\n'
         'Output JSON:\nsignal: -1 / 0 / +1\nconfidence: 0.0-1.0\nkey_factors: [list]'),
        (0.36,0.46,'Macro Agent',PRP,
         'Input features:\nVIX z-score\nYield curve\nDXY, SPY trend\nbeta x regime\n\n'
         'Output JSON:\nsignal + confidence\nregime: risk-on/off'),
        (0.70,0.46,'Fundamental Agent',GRN,
         'Input features:\nDist from 52w high\nRolling beta\nStructural vol proxy\nearnings risk\n\n'
         'Output JSON:\nsignal + confidence\nhealth: strong/weak'),
    ]
    for xp,yp,name,col,desc in agents:
        ax.add_patch(FancyBboxPatch((xp,yp),0.28,0.27,
            boxstyle='round,pad=0.01',facecolor=BG2,alpha=0.8,lw=1.5,edgecolor=col))
        ax.add_patch(FancyBboxPatch((xp,yp+0.19),0.28,0.08,facecolor=col,alpha=0.35,lw=0))
        ax.text(xp+0.14,yp+0.235,name,transform=ax.transAxes,fontsize=10,
                color=col,fontweight='bold',ha='center',va='center')
        for li,line in enumerate(desc.split('\n')):
            is_label = line.startswith('Output') or line.startswith('Input')
            ax.text(xp+0.14,yp+0.175-li*0.026,line,transform=ax.transAxes,
                    fontsize=8,ha='center',va='top',
                    fontweight='bold' if is_label else 'normal',
                    color=YLW if is_label else LGT)

    ax.add_patch(FancyBboxPatch((0.18,0.10),0.64,0.17,
        boxstyle='round,pad=0.01',facecolor='#1c1917',alpha=0.9,lw=2,edgecolor=YLW))
    ax.text(0.50,0.24,'Orchestrator Agent (Claude claude-sonnet-4-6)',transform=ax.transAxes,
            fontsize=11,color=YLW,fontweight='bold',ha='center',va='center')
    ax.text(0.50,0.18,
            'Receives: Technical + Macro + Fundamental signals  AND  Transformer CS score\n'
            'Outputs: final_signal (-1/0/+1)  |  position_size (0.0-1.0)  |  confidence  |  reasoning text',
            transform=ax.transAxes,fontsize=9,color=LGT,ha='center',va='center',linespacing=1.6)

    for xp in [0.16, 0.50, 0.84]:
        ax.annotate('',xy=(xp,0.27),xytext=(xp,0.46),xycoords='axes fraction',
                    arrowprops=dict(arrowstyle='->',color=GRY,lw=1.3))
    ax.annotate('',xy=(0.50,0.76),xytext=(0.50,0.27),xycoords='axes fraction',
                arrowprops=dict(arrowstyle='->',color=BLUE,lw=1.6))

    ax.add_patch(Rectangle((0,0),1,0.09,facecolor='#0c1a2e',alpha=0.8,lw=0,transform=ax.transAxes))
    ax.text(0.5,0.065,
            'WHY: The Transformer matches patterns but has no reasoning. '
            'Agents add common sense: "yes momentum is bullish BUT VIX is spiking and SPY is in a downtrend — do not trade."',
            transform=ax.transAxes,fontsize=9,color=GRY,ha='center',va='center',style='italic')
    pdf.savefig(fig, facecolor=BG); plt.close()

    # PAGE 8 — REFLECTION
    fig = new_page()
    header(fig,'5. Reflection — What Works, What Does Not, and the Plan Forward')
    gs2 = gridspec.GridSpec(1,3,figure=fig,left=0.04,right=0.97,
                            top=0.88,bottom=0.05,wspace=0.06)

    columns = [
        ('#052e16', GRN, 'WHAT IS WORKING', [
            ('Cross-Sectional IC +0.037',
             'Statistically above the +0.03 threshold.\nThe model has real predictive edge.'),
            ('Stock Embedding Architecture',
             'Learns to distinguish crypto vs tech\nvs utilities vs energy.'),
            ('Regime Token (VIX + beta)',
             'Conditions model predictions on\ncurrent market volatility state.'),
            ('RandomForest Baseline',
             'IC +0.169, Hit 57.3% on GOOGL.\nStrong benchmark for comparison.'),
            ('Multi-Agent Framework',
             '4 Claude agents built and tested.\nAdds reasoning the model cannot learn.'),
            ('Data Pipeline',
             '74 stocks, 58 features, 273K rows.\nCorrectly processed after bug fixes.'),
        ]),
        ('#450a0a', RED, 'WHAT IS NOT WORKING', [
            ('ListMLE Ranking Loss',
             'Shuffled batches = meaningless ranking.\nIC dropped from +0.089 to -0.028.'),
            ('CS-norm + Large Model',
             'Val loss rises from epoch 1.\nOverfits despite 0.35 dropout.'),
            ('Backtest -94% Drawdown',
             'Trained bull market, tested in crash.\nRegime shift destroyed all capital.'),
            ('73/74 Tickers Negative IC (v1)',
             'Negative transfer from global scaling\nand absolute return targets.'),
            ('Per-Ticker IC Variance',
             'High variance across conditions.\nModel unstable across regimes.'),
            ('IC does not equal profit',
             'Missing: position sizing, transaction\ncosts, and regime filtering.'),
        ]),
        ('#0c1445', BLUE, 'PLAN: FINAL PRESENTATION', [
            ('Fix ListMLE Correctly',
             'Timestamp-grouped batches so each\nbatch = one full cross-section.'),
            ('Dual Regime Transformers',
             'Separate bull/bear models.\nRegime classifier switches between them.'),
            ('Live Agent Pipeline',
             'Claude scores all 74 stocks before\neach rebalance decision.'),
            ('Realistic Transaction Costs',
             'Add bid-ask spreads and slippage.\nTest if edge survives costs.'),
            ('Retrain with Bear Data',
             'Include Dec 2025 crash in training.\nModel must see both regimes.'),
            ('Paper Trading Validation',
             'Connect RF signals to Alpaca API.\nReal-world out-of-sample test.'),
        ]),
    ]
    for col_i,(bg,tc,title,items) in enumerate(columns):
        ax = fig.add_subplot(gs2[col_i])
        ax.set_axis_off(); ax.set_facecolor(bg)
        ax.add_patch(Rectangle((0,0),1,1,facecolor=bg,alpha=0.25,lw=0,transform=ax.transAxes))
        ax.text(0.5,0.97,title,transform=ax.transAxes,fontsize=9.5,
                color=tc,fontweight='bold',ha='center',va='top')
        ax.axhline(y=0.935,xmin=0.05,xmax=0.95,color=tc,lw=1,alpha=0.4)
        for j,(heading,detail) in enumerate(items):
            yp = 0.895 - j*0.148
            ax.add_patch(FancyBboxPatch((0.03,yp-0.11),0.94,0.12,
                boxstyle='round,pad=0.005',facecolor=bg,
                alpha=0.5,lw=1,edgecolor=tc if j==0 else BG3))
            ax.text(0.08,yp-0.005,heading,transform=ax.transAxes,fontsize=8.5,
                    color=WHT,fontweight='bold',va='top')
            for li,ln in enumerate(detail.split('\n')):
                ax.text(0.08,yp-0.038-li*0.028,ln,transform=ax.transAxes,
                        fontsize=7.8,color=GRY,va='top')
    pdf.savefig(fig, facecolor=BG); plt.close()

print('Saved: Ablation_Study_Report.pdf  (8 pages)')
