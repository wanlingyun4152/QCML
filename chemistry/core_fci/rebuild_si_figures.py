#!/usr/bin/env python3
"""Rebuild only the affected scientific panels, preserving independent archived panels."""
import argparse
from collections import defaultdict
import csv
from io import BytesIO
from pathlib import Path

import fitz
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, ticker
import numpy as np
from pypdf import PdfReader, PdfWriter
from pypdf.generic import ContentStream, FloatObject


plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Liberation Serif','DejaVu Serif'],
     'font.size':8.4,'axes.linewidth':.75,'axes.labelsize':9.4,'xtick.labelsize':8,'ytick.labelsize':8,
     'xtick.major.size':3.1,'ytick.major.size':3.1,'xtick.minor.size':1.75,'ytick.minor.size':1.75,
     'xtick.major.pad':2.7,'ytick.major.pad':2.7,'axes.unicode_minus':True,'pdf.fonttype':42,
     'mathtext.fontset':'stix','path.simplify':False,'legend.fontsize':7.8,'legend.framealpha':1,
     'legend.fancybox':False,'legend.edgecolor':'black','savefig.facecolor':'white'})
TASKS=['ucc','uccg','1kupccgsd','2kupccgsd','3kupccgsd']
COLORS=dict(zip(TASKS,['#999999','#e41a1c','#ff7f00','#4daf4a','#377eb8']))
PANELS={'LiH':'LiH','H4':r'H$_4$'}


def rows(path):
    with Path(path).open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))


def pow10(y,_):
    return f'1E{int(round(np.log10(y)))}' if y>0 else ''


def error_path(ax,x,y,task,markevery=4,exact_zero_floor=None,ms=2.20,lw=.68):
    y=np.asarray(y); x=np.asarray(x)
    if np.any(y<0):raise ValueError('Negative release gap for a plotted task')
    val=np.where(y>0,y,np.nan)
    ax.plot(x,val,c=COLORS[task],lw=lw,marker='o',ms=ms,mew=0.0,markevery=markevery,zorder=2)
    if exact_zero_floor is not None and np.any(y==0):
        ax.plot(x[y==0],np.full(sum(y==0),exact_zero_floor),c=COLORS[task],ls='none',marker='v',ms=2.0,mew=0.0,zorder=3)


def ticks(ax):
    ax.tick_params(axis='both',which='both',direction='out',right=False,top=False)


def format_log(ax,lim,major):
    ax.set(yscale='log',ylim=lim,yticks=major)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(pow10))
    ax.yaxis.set_minor_locator(ticker.LogLocator(base=10,subs=(2,3,4,5,6,7,8,9)))
    ax.yaxis.set_minor_formatter(ticker.NullFormatter())


def pdf(fig):
    b=BytesIO();fig.savefig(b,format='pdf',transparent=True,metadata={'Creator':'QCML FCI reference update'});plt.close(fig)
    return fitz.open(stream=b.getvalue(),filetype='pdf')


def make_error_overlay(series,width,height):
    # The old Origin canvas is retained outside these two left-hand plots.
    f=plt.figure(figsize=(width/72,height/72))
    xl,xr=78.9171,372.0680
    for system,top,bottom,scale,ymaj in [
        ('LiH',217.448,298.832,(2e-8,6e-4),[1e-7,1e-5,1e-4]),
        ('H4',298.832,380.215,(6e-11,8e-7),[1e-10,1e-8,1e-7])]:
        ax=f.add_axes([xl/width,(height-bottom)/height,(xr-xl)/width,(bottom-top)/height])
        for (s,a),(x,err) in series.items():
            if s==system:error_path(ax,x,err,a,markevery=4 if system=='LiH' else 3,
                                     exact_zero_floor=9e-11 if system=='H4' else None,ms=3.1,lw=.88)
        format_log(ax,scale,ymaj);ticks(ax)
        # Same physical tick coordinates and column width as the parent Origin PDF.
        ax.set(xlim=(.5,3.10),xticks=[1.,2.,3.])
        ax.xaxis.set_minor_locator(ticker.MultipleLocator(.5))
        ax.tick_params(axis='x',labelbottom=False,bottom=system=='H4')
        ax.tick_params(axis='y',labelsize=15.4,pad=7)
        ax.tick_params(axis='both',which='major',length=5.8,width=1.2)
        ax.tick_params(axis='both',which='minor',length=2.7,width=1.0)
        ax.yaxis.set_minor_locator(ticker.NullLocator())
        for spine in ax.spines.values():spine.set_linewidth(1.22)
        ax.text(.955,.86,PANELS[system],ha='right',va='top',fontsize=16.8,transform=ax.transAxes,
                bbox={'facecolor':'white','edgecolor':'none','pad':1.5},zorder=6)
    return pdf(f)


def make_pes_overlay(series,width,height):
    f=plt.figure(figsize=(width/72,height/72))
    for i,(system,tag,lim,yl,yt) in enumerate([
        ('LiH','c',(.50,3.99),(2e-8,6e-4),[1e-7,1e-5,1e-4]),
        ('H4','d',(.25,2.70),(6e-11,8e-7),[1e-10,1e-8,1e-7])]):
        left=(44.4,387.23)[i]; wide=283.8
        top,bottom=(264.718,336.359) if i==0 else (264.478,336.118)
        b=f.add_axes([left/width,(height-bottom)/height,wide/width,(bottom-top)/height])
        for (s,task),(x,y) in series.items():
            if s==system:error_path(b,x,y,task,markevery=5 if system=='LiH' else 4,
                                     exact_zero_floor=9e-11 if system=='H4' else None)
        format_log(b,yl,yt);ticks(b);b.set_xlim(*lim)
        b.set_ylabel('VQE error (Ha)',fontsize=10.7,labelpad=4)
        b.tick_params(axis='x',which='both',bottom=False,labelbottom=False)
        b.tick_params(axis='y',labelsize=9.6)
        b.yaxis.set_minor_locator(ticker.NullLocator())
        for side in b.spines.values():side.set_linewidth(.81)
        b.text(.018,.94,f'({tag})',fontsize=13,transform=b.transAxes,va='top',ha='left',zorder=5,
               bbox={'facecolor':'white','edgecolor':'none','pad':1})
    return pdf(f)


def replace_black_fci_paths(original,output,fci):
    """Use verified Origin tick calibration; do not decode prediction graphics as numerical data."""
    reader=PdfReader(original)
    writer=PdfWriter(clone_from=reader)
    specs={
        'LiH':('/Meta11',[(1.,1334.45),(2.,2277.35),(3.,3220.25)],[(-7.8,1327.02),(-7.6,2349.47)],'uccg/LiH'),
        'H4':('/Meta6',[(.5,1199.43),(1.5,2542.15),(2.5,3884.85)],[(-2.1,1095.22),(-1.8,1807.12)],'uccg/H4')}
    for s,(outer_name,xpoints,ypoints,task) in specs.items():
        outer=writer.pages[0]['/Resources']['/XObject'][outer_name]
        inner=next(iter(outer['/Resources']['/XObject'].values())).get_object()
        stream=ContentStream(inner,writer); ops=stream.operations
        xfit=np.polyfit(*zip(*xpoints),deg=1); yfit=np.polyfit(*zip(*ypoints),deg=1)
        assert max(abs(np.polyval(xfit,r)-z) for r,z in xpoints)<.02
        start=next(i for i,(_,token) in enumerate(ops) if token==b'm')
        end=next(i for i,(_,token) in enumerate(ops[start+1:],start+1) if token==b'S')
        assert end-start>145 and [token for _,token in ops[start-2:start+1]]==[b'G',b'j',b'm']
        assert float(ops[start-2][0][0])==0 and all(t==b'l' for _,t in ops[start+1:end])
        # Check the same axes against both independent full-scan FCI curves.
        old_xy=np.asarray([list(map(float,v)) for v,_ in ops[start:end]])
        rx,rv=fci[s]
        basex=np.polyval(xfit,rx); basey=np.polyval(yfit,rv)
        tr=(old_xy[:,0]>=basex[0])&(old_xy[:,0]<=basex[-1]); err=old_xy[tr,1]-np.interp(old_xy[tr,0],basex,basey)
        assert len(err)>140 and max(abs(err))<=6.0 and np.median(abs(err))<1.0, (s,max(abs(err)),np.median(abs(err)))
        coords=[([FloatObject(float(x)),FloatObject(float(y))],b'l' if i else b'm') for i,(x,y) in enumerate(zip(basex,basey))]
        stream.operations=ops[:start]+coords+ops[end:]
        # The original objects are Flate encoded; install a decoded stream through set_data.
        inner.set_data(stream.get_data())
    with output.open('wb') as f:writer.write(f)


def replace(original,mask,overlay,output,unchanged):
    with fitz.open(original) as doc:
        pg=doc[0]
        pg.draw_rect(fitz.Rect(*mask),color=None,fill=(1,1,1),overlay=True)
        pg.show_pdf_page(pg.rect,overlay,0,overlay=True)
        doc.set_metadata({'title':'QCML: updated FCI references','creator':'QCML reference audit (vector figure)'})
        doc.save(output,garbage=4,deflate=True)
    # Original prediction panels and non-affected independent panels must render identically.
    with fitz.open(original) as old, fitz.open(output) as new:
        for bounds in unchanged:
            clip=fitz.Rect(*bounds)
            assert old[0].get_pixmap(clip=clip,matrix=fitz.Matrix(2,2)).samples==new[0].get_pixmap(clip=clip,matrix=fitz.Matrix(2,2)).samples, bounds
    overlay.close()


def main(data,original,out):
    grouped=defaultdict(list)
    for r in rows(data/'legacy_energies_corrected.csv'):
        if r['system'] in PANELS:
            grouped[r['system'],r['task'].split('/')[0]].append((float(r['R_angstrom']),float(r['VQE_minus_release_FCI_mHa'])/1000))
    series={k:np.asarray(sorted(grouped[k])).T for k in sorted(grouped,key=lambda key:(key[0],TASKS.index(key[1])))}
    fci={}
    geo=rows(data/'FCI_geometries.csv')
    for s,n in [('LiH',291),('H4',206)]:
        fci[s]=np.asarray(sorted((float(r['R_angstrom']),float(r['E_FCI_recomputed_Eh'])) for r in geo if r['system']==s)).T
        assert fci[s].shape==(2,n)
    assert len(series)==8
    out.mkdir(parents=True,exist_ok=True)
    e=original/'original_error.pdf'; p=original/'original_pes-appendix.pdf'
    with fitz.open(e) as a,fitz.open(p) as b:
        wd,hd=a[0].rect.width,a[0].rect.height
        wp,hp=b[0].rect.width,b[0].rect.height
    replace(e,(25,217.55,372.23,389.2),make_error_overlay(series,wd,hd),out/'S3_Updated_VQE_FCI_Error.pdf',
            [(373,32,736,430),(24,30,372,216.8),(26,390,370,442)])
    intermediate=out/'pes_with_recomputed_reference_intermediate.pdf'
    replace_black_fci_paths(p,intermediate,fci)
    replace(intermediate,(0,259.9,wp,335.4),make_pes_overlay(series,wp,hp),out/'S3_Updated_FCI_PES.pdf',
            [(0,0,wp,259.0),(0,337,wp,hp)])
    intermediate.unlink()
    with fitz.open(p) as old,fitz.open(out/'S3_Updated_FCI_PES.pdf') as new:
        top=fitz.Rect(0,0,wp,259.0)
        assert old[0].get_pixmap(clip=top,matrix=fitz.Matrix(2,2)).samples==new[0].get_pixmap(clip=top,matrix=fitz.Matrix(2,2)).samples
        def markers(page):
            return [(item['color'],item['fill'],tuple(item['rect'])) for item in page.get_drawings()
                    if item['type']=='fs' and item['rect'].y0>=337 and item['color'] and max(item['color'])>0]
        assert markers(old[0])==markers(new[0]) and len(markers(old[0]))>150
    print('PLOTS_OK: LiH/H4 FCI lines and VQE errors updated; archived prediction markers verified unchanged')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True)
    p.add_argument('--original-figures',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();main(a.data,a.original_figures,a.out)
