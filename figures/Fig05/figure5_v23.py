"""Fig. 5 v23: original three-module layout with the implemented review iteration."""
from pathlib import Path
import json
import re
import sys

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle

ROOT = Path(__file__).resolve().parents[2]
OUTROOT = ROOT / 'results' / 'figures'
QAROOT = ROOT / 'results' / 'qa'

BLUE = '#2166AC'
TEAL = '#159A9C'
ORANGE = '#E07A3F'
RED = '#C44E52'
PURPLE = '#756BB1'
DARK = '#24323D'
MID = '#6B7780'
LIGHT = '#D9E0E5'
PALE = '#F3F6F8'
GREEN = '#3A9188'
NAVY = '#102A43'

mpl.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial'],
    'font.size': 7.2, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'svg.fonttype': 'none', 'axes.unicode_minus': False,
    'figure.facecolor': 'white', 'savefig.facecolor': 'white',
    'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial',
    'mathtext.it': 'Arial:italic', 'mathtext.bf': 'Arial:bold',
})


def mm(x):
    return x / 25.4


def labelled_box(ax, x, y, w, h, text='', *, fc='white', ec=LIGHT, lw=.75,
                 fs=7.2, bold=False, color=DARK, gid=None, radius=.006):
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle=f'round,pad=.002,rounding_size={radius}',
        transform=ax.transAxes, fc=fc, ec=ec, lw=lw, clip_on=False)
    if gid:
        patch.set_gid('n:' + gid)
    ax.add_patch(patch)
    if text:
        label = ax.text(x+w/2, y+h/2, text, transform=ax.transAxes,
                        ha='center', va='center', fontsize=fs, color=color,
                        fontweight='bold' if bold else 'normal', linespacing=1.18)
        if gid:
            label.set_gid('t:' + gid)
    return patch


def connector(ax, start, end, *, color=MID, lw=.8, style='-|>', ms=7,
              ls='-', rad=0, gid=None):
    patch = FancyArrowPatch(start, end, transform=ax.transAxes,
                            arrowstyle=style, mutation_scale=ms,
                            color=color, lw=lw, linestyle=ls,
                            connectionstyle=f'arc3,rad={rad}', clip_on=False)
    if gid:
        patch.set_gid('e:' + gid)
    ax.add_patch(patch)
    return patch


def module_icon(ax, kind, x, y, w, h):
    icon = ax.inset_axes([x, y, w, h])
    icon.set_xlim(0, 1)
    icon.set_ylim(0, 1)
    icon.set_xticks([])
    icon.set_yticks([])
    for spine in icon.spines.values():
        spine.set_color(LIGHT)
        spine.set_linewidth(.45)
    if kind == 'VLM':
        icon.add_patch(Rectangle((.05, .12), .88, .74, fc='white', ec=BLUE, lw=.7))
        icon.plot([.10, .28, .46, .62], [.24, .62, .42, .20], color=BLUE, lw=1.0)
        icon.add_patch(Rectangle((.52, .48), .32, .28, fc='white', ec=TEAL, lw=.65))
        icon.plot([.56, .66, .79], [.53, .68, .60], color=ORANGE, lw=.85)
    elif kind == 'LLM':
        icon.add_patch(Rectangle((.06, .14), .42, .70, fc='white', ec=PURPLE, lw=.7))
        for yy in [.30, .45, .60, .75]:
            icon.plot([.12, .42], [yy, yy], color=PURPLE, lw=.55)
        for yy in [.24, .50, .76]:
            icon.add_patch(Circle((.76, yy), .07, fc='#F0EBF7', ec=PURPLE, lw=.6))
        icon.plot([.48, .64, .69], [.50, .50, .76], color=PURPLE, lw=.6)
        icon.plot([.48, .64], [.50, .50], color=PURPLE, lw=.6)
        icon.plot([.64, .69], [.50, .24], color=PURPLE, lw=.6)
    else:
        for i in range(6):
            icon.plot([.08+i*.12, .08+i*.12], [.15, .84], color=LIGHT, lw=.45)
            icon.plot([.08, .68], [.15+i*.138, .15+i*.138], color=LIGHT, lw=.45)
        xx = np.linspace(.10, .64, 50)
        icon.plot(xx, .25+.75*xx, color=TEAL, lw=1.35)
        icon.scatter([.22, .34, .46, .58], [.415, .505, .595, .685],
                     s=10, facecolor='white', edgecolor=BLUE, lw=.55)
        icon.add_patch(Rectangle((.73, .15), .20, .69, fc=NAVY, ec='none'))
        icon.add_patch(Rectangle((.77, .45), .11, .22, fc='white', ec='none'))
    return icon


def audit_box(ax, x, y, w, number, name, criterion, *, accent=TEAL, fs=7.4):
    labelled_box(ax, x, y, w, .045, fc=PALE, ec=LIGHT, lw=.55,
                 gid=f'audit-{number}')
    ax.text(x+.012, y+.031, f'{number}  {name}', transform=ax.transAxes,
            fontsize=7.1, fontweight='bold', color=accent, va='center')
    ax.text(x+.012, y+.012, criterion, transform=ax.transAxes,
            fontsize=fs, color=DARK, va='center')


def save_figure(fig):
    folder = OUTROOT / 'Fig05'
    qa = QAROOT / 'Fig05'
    folder.mkdir(parents=True, exist_ok=True)
    qa.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    fig.savefig(folder / 'Fig05.pdf')
    fig.savefig(folder / 'Fig05.svg')
    svg = folder / 'Fig05.svg'
    text = svg.read_text(encoding='utf-8')
    text = re.sub(r'(font-size:\s*)([0-9.]+)px', r'\1\2pt', text)
    text = re.sub(r'<!DOCTYPE[^>]*>\s*', '', text, flags=re.S)
    svg.write_text(text, encoding='utf-8')
    fig.savefig(folder / 'Fig05.png', dpi=600)
    fig.savefig(folder / 'Fig05.tiff', dpi=600,
                pil_kwargs={'compression': 'tiff_lzw'})
    plt.close(fig)


def build_figure5():
    fig = plt.figure(figsize=(mm(183), mm(232)))
    ax = fig.add_axes([.018, .012, .964, .976])
    ax.set_label('a')
    ax.axis('off')

    # Input layer.
    labelled_box(ax, .040, .925, .240, .055,
                 'DOMAIN DIFFICULTIES\nocclusion · gaps · overlap',
                 fc=PALE, ec=BLUE, fs=7.0, bold=True, gid='domain-difficulties')
    labelled_box(ax, .360, .925, .280, .055,
                 'RESEARCH PAPER\nfigure Y · text S · caption S',
                 fc='#EEF4F8', ec=DARK, fs=7.0, bold=True, gid='research-paper')
    labelled_box(ax, .720, .925, .240, .055,
                 'DOMAIN KNOWLEDGE  π\nroles · conventions · priorities',
                 fc=PALE, ec=PURPLE, fs=7.0, bold=True, gid='domain-knowledge')

    # Vision-language module: grounding and candidate review are separate steps.
    labelled_box(ax, .055, .635, .405, .235, fc='white', ec=BLUE, lw=.95,
                 gid='vlm-container')
    ax.text(.2575, .850, 'VISION-LANGUAGE MODEL', transform=ax.transAxes,
            ha='center', fontsize=9.0, fontweight='bold', color=BLUE)
    ax.text(.2575, .827, 'LOCATE + REVIEW', transform=ax.transAxes,
            ha='center', fontsize=7.3, fontweight='bold', color=BLUE)
    ax.text(.2575, .805, 'Qwen2.5-VL-7B-Instruct', transform=ax.transAxes,
            ha='center', fontsize=6.8, color=DARK)
    module_icon(ax, 'VLM', .075, .762, .060, .030)
    ax.text(.150, .777, 'IN  Y + region cues', transform=ax.transAxes,
            fontsize=7.0, color=DARK, va='center')
    labelled_box(ax, .075, .720, .365, .036,
                 'LOCATE  panels · legends · axes · scene relations',
                 fc='#EEF4F8', ec=BLUE, fs=6.9, gid='vlm-locate')
    labelled_box(ax, .075, .658, .365, .050,
                 'REVIEW  local source / candidate tiles\ncomponent count · gap / continuous · local coordinates\nCV-accepted tiles only',
                 fc='#EEF4F8', ec=BLUE, fs=6.8, gid='vlm-review')
    connector(ax, (.2575, .756), (.2575, .750), lw=.55, ms=4, gid='vlm-in-locate')
    connector(ax, (.2575, .720), (.2575, .708), lw=.55, ms=4, gid='vlm-locate-review')
    # Language module supplies object-level semantic constraints.
    labelled_box(ax, .555, .635, .405, .235, fc='white', ec=PURPLE, lw=.95,
                 gid='llm-container')
    ax.text(.7575, .850, 'LARGE LANGUAGE MODEL', transform=ax.transAxes,
            ha='center', fontsize=9.0, fontweight='bold', color=PURPLE)
    ax.text(.7575, .827, 'SEMANTIC CONSTRAINTS', transform=ax.transAxes,
            ha='center', fontsize=7.3, fontweight='bold', color=PURPLE)
    ax.text(.7575, .805, 'Qwen2.5-7B-Instruct', transform=ax.transAxes,
            ha='center', fontsize=6.8, color=DARK)
    module_icon(ax, 'LLM', .575, .762, .060, .030)
    ax.text(.650, .777, 'IN  S + π + difficulties', transform=ax.transAxes,
            fontsize=7.0, color=DARK, va='center')
    labelled_box(ax, .575, .720, .365, .036,
                 'INFER  roles · counts · topology · check order',
                 fc='#F0EBF7', ec=PURPLE, fs=6.9, gid='llm-infer')
    labelled_box(ax, .575, .670, .365, .038,
                 'OUT  object definitions · permitted revisions',
                 fc=PALE, ec=PURPLE, fs=6.9, gid='llm-output')
    ax.text(.7575, .650, 'object counts · topology · verification priorities',
            transform=ax.transAxes, ha='center', fontsize=6.5, color=DARK)
    connector(ax, (.7575, .756), (.7575, .750), lw=.55, ms=4, gid='llm-in-infer')
    connector(ax, (.7575, .720), (.7575, .708), lw=.55, ms=4, gid='llm-infer-out')

    # Thin arrows initialize the modules.
    connector(ax, (.160, .925), (.160, .870), color=BLUE, gid='difficulties-vlm')
    connector(ax, (.430, .925), (.320, .870), color=BLUE, gid='paper-vlm')
    ax.text(.355, .897, 'Y', transform=ax.transAxes, fontsize=7.0, color=BLUE)
    connector(ax, (.570, .925), (.680, .870), color=PURPLE, gid='paper-llm')
    ax.text(.645, .897, 'S', transform=ax.transAxes, fontsize=7.0, color=PURPLE)
    connector(ax, (.840, .925), (.840, .870), color=PURPLE, gid='knowledge-llm')

    # Thick horizontal arrows exchange model-level structures and constraints.
    connector(ax, (.555, .775), (.460, .775), color=PURPLE, lw=2.0, ms=10,
              gid='llm-to-vlm')
    ax.text(.5075, .795, 'definitions\n+ constraints', transform=ax.transAxes,
            ha='center', va='center', fontsize=6.1, color=PURPLE, linespacing=1.1)
    connector(ax, (.460, .705), (.555, .705), color=BLUE, lw=2.0, ms=10,
              gid='vlm-to-llm')
    ax.text(.5075, .684, 'located objects', transform=ax.transAxes,
            ha='center', fontsize=6.2, color=BLUE)

    # Shared candidate state, including the actual revision operations.
    labelled_box(ax, .220, .495, .560, .095, fc='#EAF4F4', ec=TEAL, lw=1.05,
                 gid='candidate-structure')
    ax.text(.500, .570, 'CANDIDATE REVISION', transform=ax.transAxes,
            ha='center', fontsize=8.2, fontweight='bold', color=TEAL)
    ax.text(.500, .547, 'tree T  ·  raw masks Rᵥ  ·  visible masks Fᵥ',
            transform=ax.transAxes, ha='center', fontsize=7.0, color=DARK)
    ax.text(.500, .525, 'add / remove / transfer   →   accept / revise / reject',
            transform=ax.transAxes, ha='center', fontsize=7.0, color=DARK)
    ax.text(.500, .505, 'F(v, r+1) = Φ[F(v, r), A(v, r)]  ·  state hash  ·  rollback',
            transform=ax.transAxes, ha='center', fontsize=7.4, color=DARK)
    connector(ax, (.320, .635), (.360, .590), color=BLUE, lw=2.0, ms=10,
              gid='vlm-to-candidate')
    ax.text(.292, .606, 'bound objects', transform=ax.transAxes,
            ha='center', fontsize=6.4, color=BLUE)
    connector(ax, (.750, .635), (.640, .590), color=PURPLE, lw=2.0, ms=10,
              gid='llm-to-candidate')
    ax.text(.755, .606, 'counts + topology', transform=ax.transAxes,
            ha='center', fontsize=6.4, color=PURPLE)

    # Explicit closed review loop: CV evidence goes to VLM; targets return to CV.
    connector(ax, (.175, .425), (.175, .658), color=BLUE, lw=2.0, ms=10,
              gid='cv-to-vlm-review')
    connector(ax, (.125, .658), (.125, .425), color=ORANGE, lw=2.0, ms=10,
              gid='vlm-to-cv-revision')
    ax.text(.195, .5415, 'ITERATION  r → r+1\nnew masks · local tiles',
            transform=ax.transAxes, fontsize=6.8, color=BLUE, ha='center', va='center', rotation=90,
            rotation_mode='anchor', linespacing=1.1)
    ax.text(.092, .5415, 'local judgment + revision target', transform=ax.transAxes,
            fontsize=6.6, color=ORANGE, ha='center', va='center', rotation=90,
            rotation_mode='anchor')

    # Candidate proposals enter CV and updated masks return to the shared state.
    connector(ax, (.460, .495), (.460, .425), color=TEAL, lw=.9, ms=7,
              gid='candidate-to-cv')
    ax.text(.445, .460, 'proposal', transform=ax.transAxes,
            ha='right', fontsize=6.3, color=TEAL)
    connector(ax, (.540, .425), (.540, .495), color=TEAL, lw=.9, ms=7,
              gid='cv-to-candidate')
    ax.text(.555, .460, 'updated mask', transform=ax.transAxes,
            ha='left', fontsize=6.3, color=TEAL)

    # CV proposes pixel operations and measures their consequences.
    labelled_box(ax, .100, .160, .800, .265, fc='white', ec=TEAL, lw=.95,
                 gid='cv-container')
    ax.text(.500, .407, 'COMPUTER VISION', transform=ax.transAxes,
            ha='center', fontsize=9.0, fontweight='bold', color=TEAL)
    ax.text(.500, .385, 'OpenCV · NumPy · SciPy', transform=ax.transAxes,
            ha='center', fontsize=6.8, color=DARK)
    module_icon(ax, 'CV', .120, .325, .055, .050)
    labelled_box(ax, .190, .340, .330, .035,
                 'PROPOSE  add · remove · transfer',
                 fc='#EAF4F4', ec=TEAL, fs=7.0, gid='cv-propose')
    labelled_box(ax, .540, .340, .340, .035,
                 'MEASURE  masks · tracks · anchors · colour',
                 fc='#EAF4F4', ec=TEAL, fs=7.0, gid='cv-measure')

    audit_box(ax, .120, .280, .370, 1, 'OWNERSHIP',
              r'$F_v=R_v\setminus\cup_{w\succ v}R_w$  ·  $F_u\cap F_v=\varnothing$', fs=7.4)
    audit_box(ax, .510, .280, .370, 3, 'CALIBRATION',
              'anchor source · residual · leverage')
    audit_box(ax, .120, .225, .370, 2, 'COMPLETENESS',
              'visible ink · identity · topology · morphology · contamination', fs=6.6)
    audit_box(ax, .510, .225, .370, 4, 'IDENTITY',
              r'track match · $|\Delta\mathrm{BIC}|<10\rightarrow$ alternatives', fs=7.2)
    labelled_box(ax, .120, .170, .370, .045, fc=PALE, ec=LIGHT, lw=.55,
                 gid='audit-residual')
    ax.text(.132, .201, 'RESIDUAL AUDIT', transform=ax.transAxes,
            fontsize=7.1, fontweight='bold', color=TEAL, va='center')
    ax.text(.132, .181, r'$U_{\mathrm{src}}\setminus\cup_vF_v$ → undeclared ink',
            transform=ax.transAxes, fontsize=7.4, color=DARK, va='center')
    labelled_box(ax, .510, .170, .370, .045, fc=PALE, ec=LIGHT, lw=.55,
                 gid='audit-5')
    ax.text(.522, .201, '5  COLOUR', transform=ax.transAxes,
            fontsize=7.1, fontweight='bold', color=TEAL, va='center')
    ax.text(.522, .181, 'adjusted LUT · validity · injectivity', transform=ax.transAxes,
            fontsize=6.8, color=DARK, va='center')

    # Decisions remain inside candidate revision; no separate decision-flow layer.
    labelled_box(ax, .340, .020, .320, .040,
                 'DATA EXTRACTION   ·   O = (T, C, D, P, Q)',
                 fc='#E9F4EF', ec=GREEN, fs=7.2, bold=True, gid='data-output')
    connector(ax, (.500, .160), (.500, .060), color=GREEN, gid='cv-to-output')

    save_figure(fig)
    brief = {
        'claim': 'CV candidates and measurements iterate through localized VLM continuity review within the original LLM–VLM–CV framework.',
        'models': {
            'VLM': 'Qwen2.5-VL-7B-Instruct',
            'LLM': 'Qwen2.5-7B-Instruct',
            'CV': 'OpenCV, NumPy, SciPy',
        },
        'main_loop': ['CV masks, overlays and residuals', 'VLM source-candidate-overlay review',
                      'coordinate-linked revision target', 'CV add, remove or transfer',
                      'updated visible mask'],
        'candidate_update': 'F_v^(r+1) = Phi(F_v^(r), A_v^(r))',
        'colour': 'adjusted LUT with validity and injectivity checks',
        'thick_edges': ['LLM↔VLM', 'VLM/LLM→candidate', 'CV→VLM', 'VLM→CV'],
        'thin_edges': ['initialization', 'within-module processing', 'candidate↔CV', 'decisions'],
    }
    (QAROOT / 'Fig05' / 'Fig05.brief.json').write_text(
        json.dumps(brief, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    build_figure5()
