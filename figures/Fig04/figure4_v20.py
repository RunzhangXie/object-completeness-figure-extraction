"""Fig. 4 v20: local candidate revision and layered visible ownership.

The 42 x 36 raster is a deterministic schematic. The inset exposes the three
local masks compared during candidate revision; it does not add measured data.
"""
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle, FancyBboxPatch
from matplotlib.lines import Line2D
from matplotlib.gridspec import GridSpec

ROOT = Path(__file__).resolve().parents[2]
OUTROOT = ROOT / 'results' / 'figures'
QAROOT = ROOT / 'results' / 'qa'

BLUE = '#2166AC'
ORANGE = '#E07A3F'
TEAL = '#159A9C'
RED = '#C44E52'
PURPLE = '#756BB1'
DARK = '#24323D'
MID = '#6B7780'
LIGHT = '#D9E0E5'

mpl.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial'],
    'font.size': 8.0, 'axes.labelsize': 8.0,
    'xtick.labelsize': 7.2, 'ytick.labelsize': 7.2,
    'legend.fontsize': 7.2, 'axes.linewidth': .9,
    'lines.linewidth': 1.25, 'xtick.direction': 'in', 'ytick.direction': 'in',
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
    'axes.unicode_minus': False, 'figure.facecolor': 'white',
    'savefig.facecolor': 'white',
})


def mm(x):
    return x / 25.4


def plabel(ax, label):
    ax.set_label(label)
    ax.annotate(label, xy=(0, 1), xycoords='axes fraction',
                xytext=(-20, 12), textcoords='offset points',
                fontsize=10, fontweight='bold', va='top', ha='left',
                color=DARK, annotation_clip=False)


def clean(ax):
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(DARK)
        spine.set_linewidth(.9)
    ax.tick_params(axis='both', which='both', direction='in',
                   top=False, right=False, bottom=True, left=True, colors=DARK)
    ax.xaxis.set_ticks_position('bottom')
    ax.yaxis.set_ticks_position('left')
    ax.set_axisbelow(True)


def segment_distance(px, py, x0, y0, x1, y1):
    dx, dy = x1 - x0, y1 - y0
    den = dx * dx + dy * dy
    u = np.clip(((px - x0) * dx + (py - y0) * dy) / max(den, 1e-12), 0, 1)
    return np.hypot(px - (x0 + u * dx), py - (y0 + u * dy))


def polyline_alpha(px, py, xs, ys, width=1.15):
    dist = np.full(px.shape, np.inf, dtype=float)
    for i in range(len(xs) - 1):
        dist = np.minimum(dist, segment_distance(px, py, xs[i], ys[i], xs[i + 1], ys[i + 1]))
    return np.clip(width + .5 - dist, 0, 1)


def composite(base, colour, alpha):
    return (base * (1 - alpha[..., None]) +
            np.asarray(mpl.colors.to_rgb(colour))[None, None, :] * alpha[..., None])


def mechanism_icon(ax, n):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    ax.text(.04, .94, str(n), transform=ax.transAxes, fontsize=7.2, color='white',
            ha='center', va='center',
            bbox=dict(boxstyle='circle,pad=.23', fc=DARK, ec='none'))
    x = np.linspace(.10, .90, 100)
    if n == 1:
        ax.plot(x, .43 + .18*np.sin(x*7), transform=ax.transAxes, color=BLUE, lw=1.65)
        ax.plot(x, .65 + .10*np.cos(x*8), transform=ax.transAxes, color=ORANGE, lw=1.55)
        ax.plot([.60, .76], [.82, .82], transform=ax.transAxes, color=BLUE, lw=2.70)
    elif n == 2:
        ax.plot(x, .48 + .25*(x-.5), transform=ax.transAxes, color=BLUE, lw=1.75)
        ax.plot(x, .72 - .25*(x-.5), transform=ax.transAxes, color=ORANGE, lw=1.75)
        ax.add_patch(Rectangle((.38, .48), .28, .20, transform=ax.transAxes,
                               fc='white', ec=DARK, lw=.85, zorder=5))
    elif n == 3:
        ax.plot(x, .48 + .22*np.sin(x*6), transform=ax.transAxes, color=ORANGE,
                lw=1.85, ls=(0, (5, 3)))
        ax.scatter([.40, .52, .64], [.48, .49, .50], transform=ax.transAxes,
                   s=18, facecolor='white', edgecolor=RED, lw=.85)
        ax.text(.38, .18, 'NA', transform=ax.transAxes, fontsize=7.2, ha='center', color=RED)
    elif n == 4:
        rng = np.random.default_rng(7)
        for _ in range(7):
            ax.plot(x, .55 + .12*(x-.5) + rng.normal(0, .045, len(x)),
                    transform=ax.transAxes, color=MID, lw=.70, alpha=.32)
        ax.plot(x, .55 + .12*(x-.5), transform=ax.transAxes, color=BLUE, lw=1.65)
        ax.errorbar([.28, .50, .72], [.50, .55, .60], yerr=[.09, .08, .07],
                    transform=ax.transAxes, fmt='o', ms=3.0, color=DARK,
                    elinewidth=.85, capsize=1.8)
    elif n == 5:
        ax.plot([.10, .42, .60], [.75, .58, .58], transform=ax.transAxes, color=BLUE, lw=1.95)
        ax.plot([.10, .42, .60], [.35, .58, .58], transform=ax.transAxes, color=ORANGE, lw=1.95)
        ax.plot([.42, .60], [.58, .58], transform=ax.transAxes, color=TEAL, lw=3.00)
        ax.plot([.60, .90], [.58, .78], transform=ax.transAxes, color=BLUE, lw=1.75)
        ax.plot([.60, .90], [.58, .38], transform=ax.transAxes, color=ORANGE, lw=1.75)
        ax.scatter([.46, .52, .58], [.58, .58, .58], transform=ax.transAxes,
                   s=16, facecolor='none', edgecolor=DARK, lw=.75)
    elif n == 6:
        t = np.linspace(0, 2*np.pi, 120)
        ax.plot(.48 + .16*np.sin(t), .60 + .22*np.cos(t), transform=ax.transAxes,
                color=PURPLE, lw=1.45)
        ax.plot([.15, .48, .86], [.34, .82, .38], transform=ax.transAxes, color=BLUE, lw=1.55)
        ax.plot([.18, .48, .84], [.88, .82, .86], transform=ax.transAxes, color=ORANGE,
                lw=1.45, ls=(0, (5, 2.5)))
        ax.scatter([.48], [.82], transform=ax.transAxes, s=20, facecolor='white',
                   edgecolor=DARK, lw=.80, zorder=5)
    elif n == 7:
        ax.add_patch(Rectangle((.10, .30), .72, .56, transform=ax.transAxes,
                               fc='none', ec=DARK, lw=.85))
        ax.plot([.14, .42, .70], [.37, .50, .58], transform=ax.transAxes, color=BLUE, lw=1.55)
        ax.add_patch(Rectangle((.48, .54), .30, .27, transform=ax.transAxes,
                               fc='white', ec=TEAL, lw=.85))
        ax.plot([.51, .62, .74], [.58, .67, .76], transform=ax.transAxes, color=BLUE, lw=1.35)
    elif n == 8:
        ax.plot([.10, .90], [.30, .30], transform=ax.transAxes, color=LIGHT, lw=.85)
        ax.scatter([.25, .45, .62], [.40, .52, .62], transform=ax.transAxes,
                   marker='^', s=24, color=DARK)
        ax.plot([.25, .62], [.40, .62], transform=ax.transAxes, color=BLUE, lw=1.65)
        ax.plot([.62, .90], [.62, .88], transform=ax.transAxes, color=ORANGE, lw=1.55,
                ls=(0, (5, 2.5)))
        ax.plot([.62, .90], [.62, .70], transform=ax.transAxes, color=TEAL, lw=1.55,
                ls=(0, (5, 2.5)))
    elif n == 9:
        ax.add_patch(Rectangle((.20, .38), .48, .34, transform=ax.transAxes,
                               fc=TEAL, ec='none', alpha=.28))
        ax.plot([.24, .42], [.55, .55], transform=ax.transAxes, color=TEAL, lw=2.70)
        ax.plot([.55, .73], [.55, .55], transform=ax.transAxes, color=TEAL, lw=2.70)
        ax.add_patch(Rectangle((.36, .63), .30, .14, transform=ax.transAxes,
                               fc=DARK, ec='none', alpha=.85))
        ax.text(.33, .28, 's1', transform=ax.transAxes, fontsize=7.2, ha='center', color=DARK)
        ax.text(.64, .28, 's2', transform=ax.transAxes, fontsize=7.2, ha='center', color=DARK)
        ax.text(.82, .74, 'NA', transform=ax.transAxes, fontsize=7.2, ha='center', color=RED)


def add_candidate_review_inset(ax, full_mask):
    """Show remove / retain / add alternatives for the same local object."""
    host = ax.inset_axes([.020, .695, .960, .285])
    host.set_xlim(0, 1)
    host.set_ylim(0, 1)
    host.axis('off')
    host.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle='round,pad=.012,rounding_size=.025',
                                  fc='white', ec=TEAL, lw=.75, clip_on=False))
    host.text(.50, .91, r'$F_v^{(r+1)}=\Phi(F_v^{(r)},A_v^{(r)})$',
              ha='center', va='center', fontsize=7.4, color=DARK)

    # A short bridge is removed from an otherwise continuous local stroke.
    crop = full_mask[13:27, 3:18]
    yy, xx = np.mgrid[0:crop.shape[0], 0:crop.shape[1]]
    bridge = crop & (xx >= 5) & (xx <= 8)
    incomplete = crop & ~bridge
    foreign = (xx >= 10) & (xx <= 12) & (yy >= 1) & (yy <= 3)
    masks = [incomplete, crop, crop]
    names = [r'$F_v-A_v$', r'$F_v$', r'$F_v+A_v$']
    states = ['incomplete', 'complete', 'contaminated']
    for i, (mask, name, state) in enumerate(zip(masks, names, states)):
        centre = .17 + i*.33
        sub = host.inset_axes([centre - .105, .41, .21, .33])
        rgb = np.ones((*mask.shape, 3))
        rgb[mask] = mpl.colors.to_rgb(BLUE)
        if i == 2:
            rgb[foreign] = mpl.colors.to_rgb(RED)
        sub.imshow(rgb, origin='upper', interpolation='nearest')
        sub.set_xticks(np.arange(-.5, mask.shape[1], 1), minor=True)
        sub.set_yticks(np.arange(-.5, mask.shape[0], 1), minor=True)
        sub.grid(which='minor', color='#AAB4BC', lw=.25, alpha=.40)
        sub.tick_params(which='both', length=0, labelbottom=False, labelleft=False)
        for spine in sub.spines.values():
            spine.set_color(LIGHT)
            spine.set_linewidth(.45)
        host.text(centre, .270, name, ha='center', va='center', fontsize=7.4, color=DARK)
        host.text(centre, .055, state, ha='center', va='center', fontsize=6.2,
                  color=RED if i == 2 else DARK)
    host.set_gid('candidate-completeness-review')


def save_figure(fig):
    folder = OUTROOT / 'Fig04'
    qa = QAROOT / 'Fig04'
    folder.mkdir(parents=True, exist_ok=True)
    qa.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    for text in fig.findobj(mpl.text.Text):
        if text.get_text() and text.get_fontsize() < 6.3:
            text.set_fontsize(6.3)
    panels = [ax for ax in fig.axes if ax.get_label() in list('abc')]
    fig.savefig(folder / 'Fig04.pdf', bbox_inches='tight', pad_inches=.035)
    fig.savefig(folder / 'Fig04.svg', bbox_inches='tight', pad_inches=.035)
    svg = folder / 'Fig04.svg'
    text = svg.read_text(encoding='utf-8')
    text = re.sub(r'(font-size:\s*)([0-9.]+)px', r'\1\2pt', text)
    svg.write_text(text, encoding='utf-8')
    fig.savefig(folder / 'Fig04.png', dpi=300, bbox_inches='tight', pad_inches=.035)
    fig.savefig(folder / 'Fig04.tiff', dpi=600, bbox_inches='tight', pad_inches=.035,
                pil_kwargs={'compression': 'tiff_lzw'})
    plt.close(fig)


def build_figure4():
    h, w = 36, 42
    y2, x2 = np.mgrid[0:h, 0:w]
    xx2 = np.arange(w)
    ya = 28.0 - .48 * xx2 + 1.25 * np.sin(xx2 / 5.5)
    yb = 7.0 + .48 * xx2 + 1.05 * np.sin(xx2 / 5.0)
    shared_cols = (xx2 >= 19) & (xx2 <= 29)
    y_shared = 18.7 + .10 * (xx2 - 24)
    ya[shared_cols] = y_shared[shared_cols]
    yb[shared_cols] = y_shared[shared_cols]
    loop_t = np.linspace(0, 2*np.pi, 240)
    loop_x = 9.0 + 3.3*np.sin(loop_t)
    loop_y = 9.0 + 2.4*np.cos(loop_t)
    alpha_a = polyline_alpha(x2, y2, xx2, ya, 1.05)
    full_b = polyline_alpha(x2, y2, xx2, yb, 1.05)
    dash = ((x2 // 4) % 2 == 0) | shared_cols[np.clip(x2, 0, w - 1)]
    alpha_b = full_b * dash
    alpha_loop = polyline_alpha(x2, y2, loop_x, loop_y, .85)
    alpha_a = np.maximum(alpha_a, alpha_loop)
    alpha_n = np.zeros((h, w), dtype=float)
    alpha_n[4:7, 4:12] = 1.0
    alpha_n[3:10, 3] = 1.0
    alpha_n[31:33, 2:39] = 1.0
    alpha_n[2:34, 39] = .75
    alpha_n[(x2 - 5)**2 + (y2 - 28)**2 <= 7] = .95
    alpha_n[11:16, 14:23] = 1.0
    alpha_band = np.clip(1.0 - np.abs(x2 - 33)/4.0, 0, .42)
    alpha_band[(x2 < 29) | (x2 > 36)] = 0
    obs = np.ones((h, w, 3), dtype=float)
    rng = np.random.default_rng(23)
    obs = np.clip(obs - rng.uniform(0, .035, obs.shape), 0, 1)
    obs = composite(obs, BLUE, alpha_a*.92)
    obs = composite(obs, ORANGE, alpha_b*.92)
    obs = composite(obs, TEAL, alpha_band)
    obs = composite(obs, DARK, alpha_n*.88)
    obs = np.clip(obs, 0, 1)
    raw_a = alpha_a > .06
    raw_b = alpha_b > .06
    raw_n = alpha_n > .06
    owner = np.zeros((h, w), dtype=int)
    owner[raw_a] = 1
    owner[raw_b] = 2
    owner[raw_n] = 3
    unresolved = (raw_a | raw_b) & (x2 >= 32) & (x2 <= 35) & ~raw_n
    owner[unresolved] = 4
    shared_reference = raw_a & raw_b & shared_cols[None, :] & np.isin(owner, [1, 2])
    candidate = np.zeros((h, w), dtype=int)
    candidate[raw_a] = 1
    candidate[raw_b] = 2
    candidate[raw_a & raw_b] = 4
    candidate[raw_n] = 3
    candidate[raw_n & (raw_a | raw_b)] = 5
    owner_cmap = ListedColormap(['#FFFFFF', BLUE, ORANGE, '#4C5560', '#F3D27A'])
    candidate_cmap = ListedColormap(['#FFFFFF', '#C6DAED', '#F5D4BA', '#D5D9DC', PURPLE, '#7D6A9E'])
    pixel_grid = dict(origin='upper', interpolation='nearest', extent=(-.5, w-.5, h-.5, -.5))

    fig = plt.figure(figsize=(mm(183), mm(108)))
    gs = GridSpec(2, 9, figure=fig, height_ratios=[1.90, .43],
                  left=.055, right=.985, top=.965, bottom=.055,
                  hspace=.27, wspace=.80)
    top_axes = []
    for col in range(3):
        ax = fig.add_subplot(gs[0, col*3:(col+1)*3])
        plabel(ax, 'abc'[col])
        clean(ax)
        top_axes.append(ax)
        ax.set_xticks([0, 10, 20, 30, 40])
        ax.set_yticks([0, 10, 20, 30])
        ax.set_xticks(np.arange(-.5, w, 1), minor=True)
        ax.set_yticks(np.arange(-.5, h, 1), minor=True)
        if col > 0:
            ax.grid(which='minor', color='#7D8992', lw=.24, alpha=.28)
        ax.tick_params(which='minor', length=0, top=False, right=False)
        ax.tick_params(which='major', direction='in', top=False, right=False)
        ax.set_xlabel('pixel column')
    ax = top_axes[0]
    ax.imshow(obs, **pixel_grid)
    ax.set_ylabel('pixel row')
    for n, px, py in [(1, 7, 5), (2, 18, 13), (3, 7, 18), (4, 3, 25),
                      (5, 24, 19), (6, 9, 9), (7, 39, 5), (8, 35, 32), (9, 33, 19)]:
        ax.text(px, py, str(n), color=DARK, fontsize=7.2, ha='center', va='center',
                bbox=dict(boxstyle='circle,pad=.12', fc='#F3D27A', ec='none'), zorder=10)
    ax = top_axes[1]
    ax.imshow(candidate, cmap=candidate_cmap, vmin=0, vmax=5, **pixel_grid)
    add_candidate_review_inset(ax, full_b > .06)
    ax.legend(handles=[
        Rectangle((0, 0), 1, 1, fc='#C6DAED', ec='none', label='A'),
        Rectangle((0, 0), 1, 1, fc='#F5D4BA', ec='none', label='B'),
        Rectangle((0, 0), 1, 1, fc=PURPLE, ec='none', label='A ∩ B'),
        Rectangle((0, 0), 1, 1, fc='#7D6A9E', ec='none', label='Non-data overlap')],
        frameon=False, loc='upper left', bbox_to_anchor=(-.03, -.15), ncol=2,
        fontsize=7.2, handlelength=1.0, columnspacing=.8)
    ax = top_axes[2]
    ax.imshow(owner, cmap=owner_cmap, vmin=0, vmax=4, **pixel_grid)
    sy, sx = np.where(shared_reference)
    ax.scatter(sx, sy, s=10, facecolor='none', edgecolor=DARK, lw=.55)
    ax.legend(handles=[
        Rectangle((0, 0), 1, 1, fc=BLUE, ec='none', label='A visible'),
        Rectangle((0, 0), 1, 1, fc=ORANGE, ec='none', label='B visible'),
        Rectangle((0, 0), 1, 1, fc='#4C5560', ec='none', label='Non-data'),
        Rectangle((0, 0), 1, 1, fc='#F3D27A', ec='none', label='NA'),
        Line2D([0], [0], marker='o', color=DARK, markerfacecolor='none',
               lw=0, markersize=4, label='Shared reference')],
        frameon=False, loc='upper left', bbox_to_anchor=(-.03, -.15), ncol=2,
        fontsize=7.2, handlelength=1.0, columnspacing=.8)

    keys = ['Non-data\nink', 'Layer\nocclusion', 'Dashed /\nmissing',
            'Blur /\nnoise', 'Shared\nstroke', 'Apex /\nloop',
            'Panel /\naxis', 'Calibration\nleverage', 'Colour /\nNA']
    for i, text in enumerate(keys):
        ax = fig.add_subplot(gs[1, i])
        mechanism_icon(ax, i + 1)
        ax.text(.50, -.03, text, transform=ax.transAxes, fontsize=7.2,
                ha='center', va='top', color=DARK, linespacing=1.25)

    folder = OUTROOT / 'Fig04'
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in range(h):
        for c in range(w):
            rows.append({'row': r, 'column': c,
                         'candidate_class': int(candidate[r, c]),
                         'final_owner': int(owner[r, c]),
                         'shared_reference': bool(shared_reference[r, c]),
                         'observed_R': float(obs[r, c, 0]),
                         'observed_G': float(obs[r, c, 1]),
                         'observed_B': float(obs[r, c, 2])})
    pd.DataFrame(rows).to_csv(folder / 'synthetic_local_pixels.csv', index=False)
    save_figure(fig)


if __name__ == '__main__':
    build_figure4()
