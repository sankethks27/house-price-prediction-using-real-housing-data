"""Reproducible report figures and a single-page executive dashboard."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.patches import FancyBboxPatch
from .prepare import ROOT, REPORTS, DATA, TARGET, read_raw

FIGURES=REPORTS/"figures"
INK="#17354A"; MUTED="#56717E"; TEAL="#087E86"; BLUE="#5275A4"; GOLD="#C38B42"; LIGHT="#E2EBEF"; BG="#F1F6F7"; RED="#A6504E"
money=FuncFormatter(lambda x,_: f"${x/1000:,.0f}k" if x else "$0")
def init():
    FIGURES.mkdir(exist_ok=True,parents=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.titlesize":13,"axes.titleweight":"bold",
       "axes.labelcolor":MUTED,"axes.titlecolor":INK,"text.color":INK,"xtick.color":MUTED,"ytick.color":MUTED,
       "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,"axes.spines.bottom":False,
       "axes.axisbelow":True,"grid.color":LIGHT,"grid.linewidth":.8,"figure.facecolor":"white"})
def heading(fig,title,sub):
    fig.text(.035,.96,title,va="top",weight="bold",fontsize=19)
    fig.text(.035,.865,sub,va="top",fontsize=10.5,color=MUTED)
def save(fig,name):
    fig.savefig(FIGURES/name,dpi=140,bbox_inches="tight",pad_inches=.23)
    plt.close(fig)
def split_chart(s):
    fig,ax=plt.subplots(figsize=(10.5,5.4));fig.subplots_adjust(left=.12,right=.96,top=.75,bottom=.16)
    heading(fig,"Reserve 2010 before model training","Development: 2006–2009 (2,589 sales)  |  Chronological holdout: 2010 (341 sales).")
    years=s["Yr Sold"].astype(str)
    b=ax.bar(years,s.rows,color=[TEAL]*4+[GOLD],width=.62)
    ax.bar_label(b,labels=[f"{v:,}" for v in s.rows],padding=5,fontsize=12);ax.set_ylim(0,800)
    ax.set_ylabel("Transactions");ax.set_xlabel("Sale year");ax.grid(axis="y")
    save(fig,"01_chronological_split.png")
def distribution(dev):
    fig,axes=plt.subplots(1,2,figsize=(12.6,5.7));fig.subplots_adjust(left=.085,right=.96,top=.75,bottom=.16,wspace=.3)
    heading(fig,"Development sale prices have a long right tail","Training-period prices only. Nominal U.S. dollars; log target is evaluated as a modeling option.")
    axes[0].hist(dev[TARGET],bins=38,color=TEAL);axes[0].axvline(dev[TARGET].median(),color=GOLD,lw=2,label=f"Median ${dev[TARGET].median():,.0f}")
    axes[0].set_title("Original sale price");axes[0].xaxis.set_major_formatter(money);axes[0].legend(frameon=False);axes[0].set_xlabel("Sale price")
    axes[1].hist(np.log1p(dev[TARGET]),bins=35,color=BLUE);axes[1].set_title("Log1p sale price");axes[1].set_xlabel("log(1 + price)")
    for a in axes:a.set_ylabel("Number of sales");a.grid(axis="y")
    save(fig,"02_development_price_distribution.png")
def area_quality(dev):
    fig,axes=plt.subplots(1,2,figsize=(13,6.3));fig.subplots_adjust(left=.09,right=.97,top=.76,bottom=.15,wspace=.3)
    heading(fig,"Larger and higher-quality homes tended to sell for more","Development-only exploratory relationships. Price associations do not establish causal effects.")
    sc=axes[0].scatter(dev["Gr Liv Area"],dev[TARGET],c=dev["Overall Qual"],cmap="viridis",alpha=.55,s=13,edgecolors="none")
    axes[0].set_title("Living area and sale price");axes[0].set_xlabel("Above-ground living area (sq ft)");axes[0].set_ylabel("Sale price")
    axes[0].yaxis.set_major_formatter(money);axes[0].grid(True);fig.colorbar(sc,ax=axes[0],label="Overall quality",shrink=.8)
    g=dev.groupby("Overall Qual")[TARGET].agg(median="median",n="size")
    axes[1].bar(g.index,g["median"],color=TEAL);axes[1].set_title("Median sale price by quality rating")
    axes[1].set_xlabel("Overall quality (1–10)");axes[1].set_ylabel("Median price");axes[1].yaxis.set_major_formatter(money)
    axes[1].grid(axis="y");axes[1].set_xticks(g.index);axes[1].set_ylim(0,g["median"].max()*1.2)
    for i,row in g.iterrows(): axes[1].text(i,row["median"]+9000,f"n={int(row.n)}",fontsize=8,ha="center",rotation=90,color=MUTED)
    save(fig,"03_area_and_quality.png")
def neighborhood_chart(g):
    g=g.head(12).sort_values("median_price_usd")
    fig,ax=plt.subplots(figsize=(10.5,6.8));fig.subplots_adjust(left=.29,right=.95,top=.78,bottom=.12)
    heading(fig,"Sale prices varied across neighborhoods","Twelve most-represented neighborhoods in 2006–2009; unadjusted medians, not causal effects.")
    lab=[f"{n} (n={int(c)})" for n,c in zip(g.Neighborhood,g.rows)]
    bars=ax.barh(lab,g.median_price_usd,color=BLUE,height=.64);ax.bar_label(bars,labels=[f"${v/1000:.0f}k" for v in g.median_price_usd],padding=5)
    ax.set_xlim(0,g.median_price_usd.max()*1.22);ax.xaxis.set_major_formatter(money);ax.set_xlabel("Median development sale price");ax.grid(axis="x")
    save(fig,"04_neighborhood_price_medians.png")
def cv_chart(c):
    c=c.sort_values("mean_cv_mae_usd",ascending=False)
    fig,ax=plt.subplots(figsize=(11.5,6.8));fig.subplots_adjust(left=.35,right=.96,top=.78,bottom=.12)
    heading(fig,"Select regression models using historical validation","Mean MAE across 2007–2009 expanding-window folds. Error bars: ±1 fold standard deviation.")
    b=ax.barh(c.model,c.mean_cv_mae_usd,xerr=c.std_cv_mae_usd,color=[TEAL if x else BLUE if k!="baseline" else "#96AAB5" for x,k in zip(c.selected,c.kind)],height=.63,capsize=3)
    for i,row in enumerate(c.itertuples()): ax.text(row.mean_cv_mae_usd+row.std_cv_mae_usd+900,i,f"${row.mean_cv_mae_usd:,.0f}",va="center",fontsize=9)
    ax.set_xlim(0,(c.mean_cv_mae_usd+c.std_cv_mae_usd).max()*1.19);ax.set_xlabel("Validation mean absolute error (lower is better)");ax.xaxis.set_major_formatter(money);ax.grid(axis="x")
    save(fig,"05_cross_validation_model_comparison.png")
def scatter(ax,p):
    top=max(p.actual_usd.max(),p.predicted_usd.max())*1.045
    ax.scatter(p.actual_usd,p.predicted_usd,s=22,color=TEAL,alpha=.58,edgecolors="none")
    ax.plot([0,top],[0,top],linestyle="--",color=GOLD,lw=1.7,label="Perfect prediction")
    ax.set_xlim(0,top);ax.set_ylim(0,top);ax.set_aspect("equal",adjustable="box")
    ax.xaxis.set_major_formatter(money);ax.yaxis.set_major_formatter(money)
    ax.set_xlabel("Actual sale price");ax.set_ylabel("Predicted sale price");ax.grid(True);ax.legend(frameon=False,loc="upper left",fontsize=9)
def prediction_chart(p,m):
    fig,ax=plt.subplots(figsize=(9.4,7.5));fig.subplots_adjust(left=.13,right=.94,top=.78,bottom=.12)
    heading(fig,"Predicted versus actual sale prices","Untouched 2010 test set: 341 sales. The diagonal represents exact prediction.")
    scatter(ax,p);ax.text(.98,.035,f"R² = {m['test']['r2']:.3f}\nMAE = ${m['test']['mae_usd']:,.0f}",transform=ax.transAxes,ha="right",va="bottom",
         bbox={"facecolor":"white","edgecolor":LIGHT,"pad":6},weight="bold")
    save(fig,"06_actual_vs_predicted.png")
def residual(p):
    fig,axes=plt.subplots(1,2,figsize=(12.6,5.9));fig.subplots_adjust(left=.09,right=.96,top=.76,bottom=.16,wspace=.33)
    heading(fig,"Inspect held-out residuals rather than only R²","Residual = actual minus predicted. Positive residuals mean the model underestimated the sale price.")
    ax=axes[0];ax.scatter(p.predicted_usd,p.residual_usd,s=18,color=TEAL,alpha=.6,edgecolors="none");ax.axhline(0,color=GOLD,ls="--",lw=1.5)
    ax.set_xlabel("Predicted sale price");ax.set_ylabel("Residual");ax.set_title("Residual vs fitted value");ax.xaxis.set_major_formatter(money);ax.yaxis.set_major_formatter(money);ax.grid(True)
    ax=axes[1];ax.hist(p.residual_usd,bins=30,color=BLUE);ax.axvline(0,color=GOLD,ls="--",lw=1.5);ax.set_title("Residual distribution")
    ax.xaxis.set_major_formatter(money);ax.set_xlabel("Residual");ax.set_ylabel("Test sales");ax.grid(axis="y")
    save(fig,"07_residual_diagnostics.png")
def importance_chart(i):
    i=i.head(12).sort_values("mae_increase_usd")
    fig,ax=plt.subplots(figsize=(11,6.8));fig.subplots_adjust(left=.28,right=.96,top=.78,bottom=.12)
    heading(fig,"Quality and living area drive model reliance","Held-out permutation importance: increase in MAE after one feature is shuffled (five repeats).")
    ax.barh(i.feature,i.mae_increase_usd,xerr=i.std_usd,color=TEAL,capsize=3,height=.64);ax.set_xlabel("MAE increase after shuffling (USD)")
    ax.xaxis.set_major_formatter(money);ax.grid(axis="x")
    save(fig,"08_permutation_importance.png")
def band_chart(b):
    fig,axes=plt.subplots(1,2,figsize=(12.5,5.8),sharey=True);fig.subplots_adjust(left=.26,right=.96,top=.76,bottom=.15,wspace=.20)
    heading(fig,"Errors are larger at the high end of the market","Held-out groups defined by actual sale price; small groups (especially $300k+) warrant caution.")
    labels=[f"{g.replace(chr(36), chr(32)).strip()} (n={n})" for g,n in zip(b.group,b.n)]
    bar=axes[0].barh(labels,b.mae_usd,color=TEAL,height=.63)
    axes[0].bar_label(bar,labels=[f"${v/1000:.1f}k" for v in b.mae_usd],padding=4,fontsize=9);axes[0].set_xlim(0,b.mae_usd.max()*1.26)
    axes[0].set_title("Mean absolute error");axes[0].set_xlabel("MAE")
    axes[1].barh(labels,b.bias_usd,color=[BLUE if x>=0 else GOLD for x in b.bias_usd],height=.63);axes[1].axvline(0,color=MUTED,lw=1)
    axes[1].set_title("Mean prediction − actual");axes[1].set_xlabel("Bias (negative = underestimation)")
    for a in axes:a.grid(axis="x");a.xaxis.set_major_formatter(money)
    axes[0].invert_yaxis()
    save(fig,"09_errors_by_price_band.png")
def example_chart(p):
    p=p.head(10)
    fig,ax=plt.subplots(figsize=(11,6));fig.subplots_adjust(left=.15,right=.96,top=.76,bottom=.12)
    heading(fig,"Ten real held-out sale predictions","First ten records by original order, not cherry-picked. Horizontal distance shows prediction error.")
    y=np.arange(len(p));ax.hlines(y,p.actual_usd,p.predicted_usd,color="#B4C7CC",lw=3)
    ax.scatter(p.actual_usd,y,label="Actual",color=BLUE,s=48,zorder=2);ax.scatter(p.predicted_usd,y,label="Prediction",color=TEAL,s=48,zorder=3)
    ax.set_yticks(y,[f"Order {x}" for x in p.Order]);ax.invert_yaxis();ax.legend(frameon=False,loc="upper right");ax.xaxis.set_major_formatter(money);ax.set_xlabel("Sale price (USD)");ax.grid(axis="x")
    save(fig,"10_example_predictions.png")
def dashboard(p,m,b):
    fig=plt.figure(figsize=(15.6,8.6),facecolor=BG)
    fig.text(.04,.96,"House price prediction | Ames Housing",fontsize=27,weight="bold",va="top")
    fig.text(.04,.879,f"{m['selected_model']}  •  2006–2009 development  •  2010 chronological holdout  •  historical USD",fontsize=12,color=MUTED)
    cards=[("Test sales",f"{m['test_rows']:,}"),("Mean absolute error",f"${m['test']['mae_usd']:,.0f}"),
           ("RMSE",f"${m['test']['rmse_usd']:,.0f}"),("Held-out R²",f"{m['test']['r2']:.3f}")]
    for j,(label,value) in enumerate(cards):
        x=.04+j*.232;card=FancyBboxPatch((x,.755),.211,.105,boxstyle="round,pad=.006,rounding_size=.012",
               transform=fig.transFigure,fc="white",ec="#D4E3E7",lw=1.1)
        fig.add_artist(card);fig.text(x+.014,.831,label,color=MUTED,size=11,weight="bold");fig.text(x+.014,.776,value,color=TEAL,size=25,weight="bold")
    ax=fig.add_axes([.055,.205,.37,.485],facecolor=BG);scatter(ax,p);ax.set_title("Held-out actual vs predicted",loc="left",pad=11,fontsize=15)
    ax2=fig.add_axes([.52,.49,.43,.185],facecolor=BG)
    ax2.set_title("MAE compared with naive median baseline",loc="left",fontsize=15,pad=14)
    vals=[m["median_baseline_test"]["mae_usd"],m["test"]["mae_usd"]]
    bars=ax2.barh(["Median baseline","Selected model"],vals,color=["#9AAFB8",TEAL],height=.50)
    ax2.invert_yaxis();ax2.bar_label(bars,labels=[f"${x:,.0f}" for x in vals],padding=6,fontsize=11,weight="bold")
    ax2.set_xlim(0,max(vals)*1.22);ax2.xaxis.set_major_formatter(money);ax2.grid(axis="x")
    ax3=fig.add_axes([.52,.20,.43,.19],facecolor=BG)
    ax3.set_title("Test MAE by actual price band",loc="left",fontsize=15,pad=10)
    bars=ax3.barh([f"{g.replace(chr(36), chr(32)).strip()} (n={n})" for g,n in zip(b.group,b.n)],b.mae_usd,color=[BLUE]*3+[GOLD],height=.62)
    ax3.invert_yaxis();ax3.bar_label(bars,labels=[f"${x/1000:.1f}k" for x in b.mae_usd],padding=4,fontsize=10)
    ax3.xaxis.set_major_formatter(money);ax3.set_xlim(0,b.mae_usd.max()*1.22);ax3.grid(axis="x")
    fig.text(.04,.098,f"MAE improvement vs baseline: {m['mae_reduction_vs_baseline_pct']:.1f}%   |   {100*m['test']['within_10_pct_share']:.1f}% of test predictions within 10% of actual price.",fontsize=12,weight="bold")
    fig.text(.04,.055,"Historical education model, not current property valuations. R² is not classification accuracy. Errors vary by price band.",fontsize=11,color=MUTED)
    fig.savefig(REPORTS/"house_price_prediction_overview.png",dpi=145,facecolor=BG)
    plt.close(fig)

def main():
    init()
    d=read_raw();dev=d[d["Yr Sold"]<2010]
    m=json.loads((REPORTS/"model_metrics.json").read_text())
    p=pd.read_csv(REPORTS/"test_predictions.csv")
    b=pd.read_csv(REPORTS/"test_errors_by_actual_price_band.csv")
    split_chart(pd.read_csv(REPORTS/"split_by_year.csv"));distribution(dev);area_quality(dev)
    neighborhood_chart(pd.read_csv(REPORTS/"development_neighborhood_summary.csv"))
    cv_chart(pd.read_csv(REPORTS/"model_comparison.csv"));prediction_chart(p,m);residual(p)
    importance_chart(pd.read_csv(REPORTS/"permutation_importance.csv"));band_chart(b);example_chart(p);dashboard(p,m,b)
    print("Saved ten figures and one overview.")
if __name__=="__main__": main()
