"""Publication figures with shared dimensions and plot-specific encodings."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap,BoundaryNorm
from matplotlib.patches import Ellipse,FancyBboxPatch,Rectangle
from matplotlib.ticker import FuncFormatter

from calibrate import invert
from generate import scene_parameters
from optics import (DATA,FIGURES,PIXELS,PILOT_EDGES,GATES,WAVELENGTH,
                    channel_components,integrate,masses)
from risk import pmf,risk_from_pmf

SIZE=(175/25.4,101/25.4)
COL=["#244C9A","#057B86","#61913D"]
TEAL="#007F79"
NAVY="#233B60"
INK="#1F2E3E"
ORANGE="#B36129"
GRAY="#6B7886"
PURPLE="#744C83"
LIGHT="#E8F3F8"
MINT="#E2F1E9"
GOLD="#FCF0DB"
WHITE="white"
plt.rcParams.update({
    "font.family":"Times New Roman","font.size":9.0,
    "axes.titlesize":10.2,"axes.labelsize":9.2,"xtick.labelsize":8.2,
    "ytick.labelsize":8.2,"legend.fontsize":8.2,
    "axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42,
    "mathtext.fontset":"stix","savefig.facecolor":"white",
})


def save(fig,j):
    FIGURES.mkdir(exist_ok=True)
    for ext in ("png","pdf"):
        fig.savefig(FIGURES/f"figure_{j:02d}.{ext}",dpi=600)
    plt.close(fig)


def words(ax,x,y,s,fs=8.7,**kw):
    return ax.text(x,y,s,fontsize=fs,color=kw.pop("color",INK),**kw)


def boxed(ax,x,y,w,h,label,face=LIGHT,edge=NAVY,fs=8.5):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.035,rounding_size=.075",
                              lw=1,edgecolor=edge,facecolor=face))
    words(ax,x+w/2,y+h/2,label,fs,ha="center",va="center")


def route(ax,p,q,c=NAVY,lw=1.24,curv=0,ls="-"):
    ax.annotate("",q,p,arrowprops=dict(arrowstyle="-|>",color=c,lw=lw,linestyle=ls,
             shrinkA=0,shrinkB=1.4,connectionstyle=f"arc3,rad={curv}",mutation_scale=9))


def label(ax,l,title):
    ax.set_title(title,pad=9)
    ax.text(-.12,1.068,l,transform=ax.transAxes,fontweight="bold",color=INK)


def grid(ax,side="y"):
    ax.grid(axis=side,c="#8395A8",alpha=.25,lw=.7)
    ax.set_axisbelow(True)


def system():
    f=plt.figure(figsize=SIZE)
    a=f.add_axes([.035,.282,.935,.655])
    a.set(xlim=(0,13),ylim=(0,6))
    a.axis("off")
    a.add_patch(Rectangle((.0,1.3),13,3.53,fc="#ECF6F9",ec="none"))
    a.plot([0,13],[4.83,4.83],c="#6BABBD",lw=1)
    words(a,.05,5.71,"(a) Blue–green underwater link",10,fontweight="bold")
    words(a,.42,4.48,"One narrowband pulse per ON slot",8.55)
    boxed(a,.35,2.1,2.16,1.13,"455, 490, 525 nm\npulsed transmitter",WHITE,NAVY,8.6)
    a.add_patch(Ellipse((10.20,2.62),.30,1.27,fc="#D5E7ED",ec=NAVY,lw=1))
    boxed(a,10.70,1.95,1.88,1.34,"24-pixel SPAD\nand filter bank",WHITE,TEAL,8.55)
    for k,cl in enumerate(COL):
        y=2.65+(k-1)*.18
        route(a,(2.55,y),(10.01,y),cl,1.35)
    route(a,(3.9,2.93),(9.95,2.95),TEAL,1.05,-.27,"--")
    route(a,(4.4,2.33),(9.95,2.31),NAVY,.95,.24,"--")
    words(a,7.15,4.46,"Delayed scattering",8.5,ha="center",color=TEAL)
    words(a,7.17,2.10,"Prompt return",8.2,ha="center",color=NAVY)
    route(a,(11.69,4.29),(10.44,3.26),ORANGE,1.12)
    words(a,11.99,4.44,"Ambient light",8.35,ha="center",color=ORANGE)
    a.plot([11.64,11.64,1.45],[1.86,.85,.85],c=GRAY,lw=.95,ls="--")
    route(a,(1.45,.85),(1.45,2.06),GRAY,.90,ls="--")
    words(a,6.6,.44,"Block-level feedback commands the wavelength and hardware gate.",8.6,ha="center")
    b=f.add_axes([.058,.063,.881,.202])
    b.set(xlim=(0,13),ylim=(0,2.08))
    b.axis("off")
    words(b,0,1.92,"(b) Calibration and payload timing",10,fontweight="bold")
    boxed(b,.1,.57,3.24,.69,"Wide first-arrival pilot records",LIGHT,NAVY)
    boxed(b,3.81,.57,2.93,.69,"Select wavelength and gate",MINT,TEAL)
    boxed(b,7.25,.57,5.45,.69,"Repeat the chosen gate during OOK payload",GOLD,ORANGE)
    route(b,(3.4,.92),(3.76,.92))
    route(b,(6.79,.92),(7.19,.92),TEAL)
    words(b,.12,.095,"Each lit pilot uses the same radiant energy as one ON symbol.",8.25,color=GRAY)
    save(f,1)


def gate_risk():
    f,ax=plt.subplots(1,2,figsize=SIZE)
    f.subplots_adjust(left=.11,right=.965,top=.82,bottom=.231,wspace=.376)
    s=scene_parameters("ordinary",3,25086)
    s.update(length=np.full(3,25.0),cdom=np.full(3,.034),pigment=np.full(3,.011),
             suspension=np.full(3,.054),slope=np.full(3,1.02),
             pointing=np.full(3,.23),collection=np.full(3,.51),stretch=np.full(3,1.13),
             clock=np.full(3,.58),colour_clock=np.zeros((3,3)),sigma=np.full((3,3),.37),
             background=np.repeat(np.array([.18,1.2,5.5])[:,None],3,axis=1))
    w=np.linspace(.35,12,133)
    comp=channel_components(s)
    s,b,_=masses(comp,np.column_stack((np.full(len(w),-1.1),-1.1+w)))
    result=risk_from_pmf(pmf(s,b))
    a=ax[0]
    for i,(clr,rate) in enumerate(zip([TEAL,NAVY,ORANGE],[.18,1.2,5.5])):
        y=100*result[i,1]
        j=y.argmin()
        a.plot(w,y,c=clr,lw=1.43,label=f"{rate:g} counts/ns")
        a.plot(w[j],y[j],marker="o",c=clr,ms=3.7)
    a.set(xlim=(0,12.3),ylim=(0,51),xlabel="Gate width (ns)",ylabel="Known-channel BER (%)",
          xticks=[0,3,6,9,12])
    label(a,"(a)","Gate width and ambient background")
    grid(a)
    a.legend(loc="upper right",frameon=False)
    a=ax[1]
    p=np.linspace(.019,.98,198)
    line=1/p
    a.fill_between(p,line,58,facecolor=MINT,alpha=.92)
    a.fill_between(p,1,line,facecolor=GOLD,alpha=.72)
    a.plot(p,line,c=INK,lw=1.6)
    a.set(yscale="log",ylim=(1,58),xlim=(0,1),xticks=[0,.25,.50,.75,1],
          yticks=[1,2,5,10,25,50],xlabel="OFF-state pixel firing probability",
          ylabel="Relative rate of signal gain, K")
    a.yaxis.set_major_formatter(FuncFormatter(lambda x,_:f"{x:g}"))
    words(a,.63,13.0,"Widening helps",8.5,ha="center",color=TEAL,fontweight="bold")
    words(a,.25,1.43,"Widening hurts",8.5,ha="center",color=ORANGE,fontweight="bold")
    label(a,"(b)","Small-signal extension boundary")
    a.text(.5,-.25,"Band assumes a single pulse with known background.",
           transform=a.transAxes,ha="center",fontsize=8.0,color=GRAY)
    save(f,2)


def pilot():
    with np.load(DATA/"scenes_ordinary.npz") as b:
        risk_end=b["pilot"][:,1,-1]/(int(b["on"])*PIXELS)
        j=int(np.argmin(abs(risk_end-.16)))
        scene={k:b[k][j:j+1] for k in b.files if b[k].ndim>0}
        on,off=int(b["on"]),int(b["off"])
    c=channel_components(scene)
    exact=integrate(c,PILOT_EDGES[:-1],PILOT_EDGES[1:])[0,1]
    observed=scene["pilot"]
    dark=scene["dark"]
    inv,bg,_=invert(observed,dark,on,off)
    raw,_,_=invert(observed,dark,on,off,raw=True)
    y=observed[0,1,:-1]
    at_risk=(on*PIXELS-np.r_[0,y.cumsum()[:-1]])/(on*PIXELS)
    mid=(PILOT_EDGES[1:]+PILOT_EDGES[:-1])/2
    f,axs=plt.subplots(2,1,figsize=SIZE,sharex=True,gridspec_kw={"height_ratios":[1.65,1.]})
    f.subplots_adjust(left=.116,right=.958,top=.845,bottom=.164,hspace=.16)
    a=axs[0]
    a.plot(mid,exact,ls="--",c=GRAY,lw=1.6,label="Simulated incident signal")
    a.plot(mid,inv[0,1],marker="D",c=TEAL,lw=1.35,ms=3.1,label="First-arrival correction")
    a.plot(mid,raw[0,1],marker="o",c=ORANGE,lw=1.25,ms=3.2,label="Raw first arrivals")
    a.axhline(0,color="#A1A9B2",lw=.62)
    a.set(ylabel="Net counts per pulse")
    a.set_title("Pile-up in a 490 nm calibration record",pad=8)
    a.legend(loc="upper right",frameon=False)
    grid(a)
    a=axs[1]
    a.stairs(at_risk,PILOT_EDGES,baseline=None,color=NAVY,lw=1.45)
    a.fill_between(PILOT_EDGES,np.r_[at_risk,at_risk[-1]],0,step="post",color=LIGHT)
    a.scatter(mid,at_risk,s=12,c=NAVY,zorder=4)
    a.set(xlim=(-3,14),xticks=[-3,0,3,6,9,12,14],ylim=(0,1.04),
          yticks=[0,.25,.50,.75,1],ylabel="Pixel trials at risk",
          xlabel="Arrival time from the coarse frame reference (ns)")
    grid(a)
    save(f,3)


def flow():
    f,a=plt.subplots(figsize=SIZE)
    f.subplots_adjust(left=.036,right=.964,bottom=.073,top=.92)
    a.axis("off")
    a.set(xlim=(0,12.9),ylim=(0,7.1))
    words(a,.06,6.84,"Pilot inversion, joint optical decision and learned risk correction",10.25,fontweight="bold")
    words(a,.10,5.99,"Measure",8.9,fontweight="bold")
    words(a,4.47,5.99,"Estimate",8.9,fontweight="bold")
    words(a,8.79,5.99,"Select",8.9,fontweight="bold")
    boxed(a,.10,4.76,3.45,.81,"First-arrival pilot histograms\nand dark occupancy",LIGHT,NAVY)
    boxed(a,4.47,4.76,3.45,.81,"Recover signal counts and\nbackground at each wavelength",LIGHT,NAVY,8.28)
    boxed(a,4.47,3.35,3.45,.80,"Fit shared delay with separate\nprompt and scattering strengths",MINT,TEAL,8.25)
    boxed(a,.10,1.91,3.45,.83,"Deep encoder with three-qubit\nspectral-coupling features",GOLD,ORANGE,8.28)
    boxed(a,4.47,1.91,3.45,.83,"Compute count-rule BER for\nall 63 wavelength–gate pairs",MINT,TEAL,8.4)
    boxed(a,8.79,1.91,3.55,.83,"Apply bounded score correction\nand choose the lowest-risk pair",GOLD,ORANGE,8.32)
    boxed(a,8.79,.50,3.55,.78,"Set hardware gate and use the\nfrozen count decision rule",LIGHT,NAVY,8.35)
    route(a,(3.62,5.15),(4.40,5.15))
    route(a,(6.20,4.71),(6.20,4.21))
    route(a,(6.20,3.30),(6.20,2.80),TEAL)
    route(a,(7.99,2.32),(8.72,2.32),TEAL)
    route(a,(10.56,1.85),(10.56,1.33))
    a.plot([4.40,1.83,1.83],[3.92,3.92,2.83],c=ORANGE,lw=1.05,ls="--")
    route(a,(1.83,3.29),(1.83,2.81),ORANGE,1.06)
    a.plot([1.83,1.83,8.54,8.54],[1.86,1.57,1.57,2.06],c=ORANGE,lw=1.1)
    route(a,(8.54,2.06),(8.73,2.06),ORANGE)
    words(a,3.15,.60,"The physical baseline directly minimises the calculated BER.",8.35,
          ha="center",color=GRAY)
    save(f,4)


def controlled():
    d=pd.read_csv(DATA/"controlled_map.csv")
    a0=np.sort(d.cdom.unique())
    b0=np.sort(d.background490.unique())
    w=d.optimal_nm.to_numpy().reshape(len(b0),len(a0))
    gate=d.gate_width.to_numpy().reshape(w.shape)
    delta=100*d.benefit.to_numpy().reshape(w.shape)
    f,axes=plt.subplots(1,2,figsize=SIZE)
    f.subplots_adjust(left=.112,right=.861,top=.83,bottom=.219,wspace=.34)
    c=ListedColormap(COL)
    a=axes[0]
    a.pcolormesh(a0,b0,np.searchsorted(WAVELENGTH,w),cmap=c,
                 norm=BoundaryNorm(np.arange(4)-.5,3),shading="auto",rasterized=True)
    a.contour(a0,b0,gate,levels=[2.6],colors=[WHITE],linewidths=1.)
    for wavelength,cl in zip(WAVELENGTH,COL):
        a.plot([],[],c=cl,lw=5,label=f"{int(wavelength)} nm")
    a.set(ylabel="Background scale at 490 nm (counts/ns)")
    label(a,"(a)","Known-channel wavelength choice")
    a=axes[1]
    im=a.pcolormesh(a0,b0,delta,cmap="viridis",shading="auto",rasterized=True)
    label(a,"(b)","BER saved by joint selection")
    cax=f.add_axes([.886,.232,.024,.588])
    bar=f.colorbar(im,cax=cax)
    bar.set_label("Percentage points",fontsize=9)
    for a in axes:
        a.set(xscale="log",yscale="log",xlabel=r"CDOM absorption at 490 nm ($\mathrm{m}^{-1}$)",
              xticks=[.003,.01,.03,.10],yticks=[.05,.2,1,5,10])
        a.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f"{x:g}"))
        a.yaxis.set_major_formatter(FuncFormatter(lambda x,_:f"{x:g}"))
    f.legend(*axes[0].get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.47,.028),
             frameon=False,ncol=3,columnspacing=1.7,handlelength=1.55)
    save(f,5)


def paired():
    f,axs=plt.subplots(1,2,figsize=SIZE)
    f.subplots_adjust(left=.12,right=.963,top=.828,bottom=.169,wspace=.34)
    for i,(a,x,title) in enumerate(zip(axs,["ambient","sediment"],["Ambient light","Sediment"])):
        with np.load(DATA/f"choices_{x}.npz") as d:
            s=100*d["ber_sequential"][0]
            b=100*d["ber_physics"][0]
        a.fill_between([0,52],[0,52],0,color="#E9F4EF",alpha=.83,zorder=0)
        a.plot([0,52],[0,52],c=GRAY,lw=.9,ls="--")
        a.scatter(s,b,c=COL[i],edgecolors="none",alpha=.43,s=13,rasterized=True)
        a.scatter([s.mean()],[b.mean()],c=ORANGE,edgecolors=WHITE,lw=.8,s=46,
                  marker="D",zorder=6)
        a.set(xlim=(0,51.2),ylim=(0,51.2),xticks=[0,10,20,30,40,50],
              yticks=[0,10,20,30,40,50],xlabel="Energy-first BER (%)")
        if i==0:a.set_ylabel("Joint physics BER (%)")
        a.set_aspect("equal",adjustable="box")
        label(a,f"({chr(97+i)})",title)
    save(f,6)


def action_use():
    f,axes=plt.subplots(1,2,figsize=SIZE)
    f.subplots_adjust(left=.174,right=.959,top=.815,bottom=.162,wspace=.39)
    widths=GATES[:,1]-GATES[:,0]
    classes=np.array([1.15,2.5,4.8,8.4,12.0])
    for i,(a,name,title) in enumerate(zip(axes,["ambient","sediment"],["Ambient light","Sediment"])):
        with np.load(DATA/f"choices_{name}.npz") as b:
            rr=[]
            for tag in ["physics","hybrid"]:
                idx=b[tag].ravel()
                wave,g=np.divmod(idx,len(GATES))
                ww=np.abs(widths[g,None]-classes[None,:]).argmin(axis=-1)
                num=np.bincount(5*wave+ww,minlength=15).reshape(3,5)
                rr.append(100*num/len(idx))
        z=np.vstack(rr)
        a.imshow(z,cmap="YlGnBu",vmin=0,vmax=50,aspect="auto",interpolation="none")
        for r,c in np.ndindex(z.shape):
            a.text(c,r,f"{z[r,c]:.0f}",ha="center",va="center",
                   color=WHITE if z[r,c]>24 else INK,fontsize=8.0)
        a.axhline(2.5,c=INK,lw=1)
        a.set(xticks=np.arange(5),xticklabels=["1.15","2.5","4.8","8.4","12"],
              yticks=np.arange(6),yticklabels=["455","490","525","455","490","525"],
              xlabel="Gate width (ns)")
        a.tick_params(length=0)
        a.spines[["left","bottom"]].set_visible(False)
        if i==0:
            a.text(-.26,.75,"Physics",transform=a.transAxes,ha="right",va="center",fontsize=8.45,color=INK)
            a.text(-.26,.25,"Hybrid",transform=a.transAxes,ha="right",va="center",fontsize=8.45,color=INK)
        label(a,f"({chr(97+i)})",title)
    save(f,7)


def budget():
    d=pd.read_csv(DATA/"pilot_budget.csv")
    f,axes=plt.subplots(1,2,figsize=SIZE)
    f.subplots_adjust(left=.108,right=.968,top=.81,bottom=.233,wspace=.36)
    for j,(a,name,title) in enumerate(zip(axes,["ambient","sediment"],["Ambient light","Sediment"])):
        for m,lab,c,mk in [("sequential","Energy-first",ORANGE,"o"),("physics","Joint physics",TEAL,"s"),
                            ("hybrid","Hybrid correction",PURPLE,"D")]:
            s=d[(d.regime==name)&(d.method==m)]
            a.plot(s.on,100*s.selection_regret,label=lab,c=c,lw=1.38,marker=mk,ms=3.8)
        a.set(xscale="log",xlim=(5.7,100),xticks=[7,28,84],ylim=(0,None),
              xlabel="Illuminated pilot pulses per wavelength",
              ylabel="Selection regret (percentage points)" if j==0 else "")
        a.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f"{x:g}"))
        grid(a)
        label(a,f"({chr(97+j)})",title)
    f.legend(*axes[0].get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.53,.022),
             ncol=3,frameon=False,columnspacing=1.55)
    save(f,8)


if __name__=="__main__":
    system()
    gate_risk()
    pilot()
    flow()
    controlled()
    paired()
    action_use()
    budget()
