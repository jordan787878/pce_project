"""Plot LS PCE and GP moment convergence from their saved evaluation tables."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import pandas as pd


def main():
    results = Path(__file__).resolve().parent / 'results'
    ls = pd.read_csv(results / 'evaluation_ls/evaluation.csv').sort_values('n')
    gp = pd.read_csv(results / 'evaluation_gp/evaluation.csv').sort_values('n')
    if ls.empty or gp.empty:
        raise ValueError('Both evaluation CSVs must contain fitted models.')
    keys = ['dataset_sha256', 'reference_sample_count', 'reference_mean', 'reference_variance']
    refs = pd.concat([ls[keys], gp[keys]]).drop_duplicates()
    if len(refs) != 1:
        raise ValueError('The evaluations use different reference datasets or moments.')
    ref = refs.iloc[0]
    sizes = sorted(set(ls.n) | set(gp.n))

    def draw(ax, field):
        ax.axhline(ref['reference_' + field], ls='--', lw=1.4, color='#565e68',
                   label=f'{int(ref.reference_sample_count)}-draw MC reference')
        for data, label, marker, color in [(ls, 'LS PCE', 'o', '#14609a'),
                                           (gp, 'GP', 's', '#c14c13')]:
            ax.plot(data.n, data[field], color=color, marker=marker, ms=5, lw=1.9, label=label)
        ax.grid(axis='y', alpha=.17)
        ax.set_axisbelow(True)

    plt.rcParams.update({'font.size': 10, 'axes.spines.right': False, 'axes.spines.top': False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.3))
    fig.subplots_adjust(left=.09, right=.98, top=.78, bottom=.15, wspace=.26)
    fig.suptitle('Convergence of LS PCE and Gaussian process moments', x=.51, y=.98, fontsize=16)
    for ax, field, ylabel in zip(axes, ['mean', 'variance'],
                                 ['Mean (counts)', 'Variance (counts², log scale)']):
        draw(ax, field)
        ax.set(xlabel='Training samples (N)', ylabel=ylabel, xticks=sizes)
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda y, _: f'{y:,.0f}'))
    axes[1].set_yscale('log')
    axes[1].margins(y=.13)

    late = sizes[-3:]
    zoom = axes[1].inset_axes([.58, .46, .4, .43])
    draw(zoom, 'variance')
    values = [ref.reference_variance, *ls.loc[ls.n.isin(late), 'variance'],
              *gp.loc[gp.n.isin(late), 'variance']]
    pad = .15 * (max(values) - min(values)) or max(abs(values[0]) * .05, 1.)
    zoom.set(xlim=(late[0]-18, late[-1]+18), ylim=(min(values)-pad, max(values)+pad), xticks=late)
    zoom.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f'{y/1e10:.1f}'))
    zoom.tick_params(axis='both', labelsize=8)
    zoom.set_title('Later fits (×10¹⁰ counts²)', fontsize=9)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend([handles[i] for i in (1, 2, 0)], [labels[i] for i in (1, 2, 0)],
               loc='upper center', bbox_to_anchor=(.5, .91), ncol=3, frameon=False)
    output = results / 'comparison' / 'ls_gp_convergence.png'
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    plt.close(fig)
    print(f'Saved {output}')


if __name__ == '__main__':
    main()
