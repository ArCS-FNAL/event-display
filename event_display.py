import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import LinearSegmentedColormap
import argparse
import datetime

CMAP_INDUCTION = LinearSegmentedColormap.from_list(
    'induction',
    [
        '#08306b',   # deep blue   (negative)
        '#2171b5',   # blue
        '#ffffff',   # white       (zero)
        '#fd8d3c',   # orange
        '#bd0026',   # deep red    (positive)
    ]
)

CMAP_COLLECTION = LinearSegmentedColormap.from_list(
    'collection',
    [
        '#ffffff',   # pure white  (zero)
        '#fd8d3c',   # orange
        '#bd0026',   # deep red    (peak)
    ]
)

# LArIAT channel map
PLANE_DEFS = {
    0: (0,   239, 'Plane 0 (Induction)'),
    1: (240, 479, 'Plane 1 (Collection)'),
}


def load_event(df_all, run, subrun, event):
    mask = (df_all['run'] == run) & (df_all['subrun'] == subrun) & (df_all['event'] == event)
    return df_all[mask]


def get_all_event_ids(df_all):
    """Return list of (run, subrun, event) tuples present in CSV."""
    return list(df_all.groupby(['run', 'subrun', 'event']).groups.keys())


def make_plane_image(df, ch_min, ch_max, addfilter=True):
    df_plane = df[(df['channel'] >= ch_min) & (df['channel'] <= ch_max)].copy()
    df_plane['channel'] = df_plane['channel'] - ch_min

    pivot = df_plane.pivot_table(index='channel', columns='tick', values='adc', aggfunc='first')
    pivot = pivot.sort_index()

    channels = pivot.index.values
    ticks    = pivot.columns.values
    adc_2d   = pivot.values  # shape: (channels, ticks)

    # Per-channel baseline subtraction
    baseline = np.median(adc_2d, axis=1, keepdims=True)
    adc_2d   = adc_2d - baseline

    if addfilter:
        noise_std = np.median(np.abs(adc_2d)) * 1.4826
        threshold = 3 * noise_std
        adc_2d[np.abs(adc_2d) < threshold] = 0

    adc_2d = adc_2d.T  # shape: (ticks, channels)
    return adc_2d, channels, ticks


def make_heatmap(df, vmin=-200, vmax=200, addfilter=True):
    run    = df['run'].iloc[0]
    subrun = df['subrun'].iloc[0]
    event  = df['event'].iloc[0]

    fig, axes = plt.subplots(2, 1, figsize=(16, 10))

    for ax, (plane_id, (ch_min, ch_max, plane_label)) in zip(axes, PLANE_DEFS.items()):
        adc_2d, channels, ticks = make_plane_image(df, ch_min, ch_max, addfilter=addfilter)

        if plane_id == 0:  # Induction
            cmap  = CMAP_INDUCTION
            _vmin = vmin if vmin is not None else -30
            _vmax = vmax if vmax is not None else  30
            norm  = mcolors.TwoSlopeNorm(vmin=_vmin, vcenter=0, vmax=_vmax)
        else:              # Collection
            cmap    = CMAP_COLLECTION
            nonzero = adc_2d[adc_2d > 0]
            _vmax   = vmax if vmax is not None else (float(np.percentile(nonzero, 99)) if len(nonzero) > 0 else 200)
            if _vmax < 1: _vmax = 200
            norm    = mcolors.Normalize(vmin=0, vmax=_vmax)

        im = ax.imshow(
            adc_2d,
            aspect='auto',
            origin='lower',
            extent=[channels[0], channels[-1], ticks[0], ticks[-1]],
            cmap=cmap,
            norm=norm,
            interpolation='nearest'
        )

        cbar = fig.colorbar(im, ax=ax, pad=0.01)
        cbar.set_label('ADC', fontsize=12)
        ax.set_xlabel('Wire', fontsize=12)
        ax.set_ylabel('Tick', fontsize=12)
        label = 'Filtered' if addfilter else 'Unfiltered'
        ax.set_title(f'Run {run} Subrun {subrun} Event {event}, {plane_label}, {label}', fontsize=14)

    now = datetime.datetime.now().strftime('%a %b %d %H:%M:%S %Y %Z')
    fig.text(0.01, 0.01, now, fontsize=8, color='gray')

    current_time = datetime.datetime.now().strftime('%H_%M_%S')
    plt.tight_layout()
    outfile = f'event_display_Run{run}_SR{subrun}_Evt{event}{"" if addfilter else "_unfiltered"}_{current_time}.png'
    plt.savefig(outfile, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {outfile}")


def process_all_events(df_all, max_events=-1, vmin=-200, vmax=200, addfilter=True):
     event_ids = get_all_event_ids(df_all)
     total = len(event_ids)
     limit = total if max_events == -1 else min(max_events, total)
     print(f"Found {total} events, processing {limit}")

     for run, subrun, event in event_ids[:limit]:
          df_evt = load_event(df_all, run, subrun, event)
          make_heatmap(df_evt, vmin=vmin, vmax=vmax, addfilter=addfilter)



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='LArTPC Event Display')
    parser.add_argument('csv',               help='Input CSV from RawDigitDumper')
    parser.add_argument('--run',    type=int, default=None, help='Single event mode: run number')
    parser.add_argument('--subrun', type=int, default=None, help='Single event mode: subrun number')
    parser.add_argument('--event',  type=int, default=None, help='Single event mode: event number')
    parser.add_argument('--all-events',  action='store_true', help='Loop over all events in CSV')
    parser.add_argument('--max-events',  type=int, default=-1, help='Max events to display (-1 = all)')
    parser.add_argument('--vmin',        type=float, default=-200)
    parser.add_argument('--vmax',        type=float, default=200)
    parser.add_argument('--no-filter',   action='store_true', help='Disable noise filtering')
    args = parser.parse_args()

    print(f"Loading {args.csv} ...")
    df_all = pd.read_csv(args.csv)

    if args.all_events:
        process_all_events(
            df_all,
            max_events   = args.max_events,
            vmin         = args.vmin,
            vmax         = args.vmax,
            addfilter    = not args.no_filter
        )
    else:
        # Single event mode
        if args.run is None or args.subrun is None or args.event is None:
            parser.error("Provide --run, --subrun, --event for single event mode, or use --all-events")
        df_evt = load_event(df_all, args.run, args.subrun, args.event)
        if df_evt.empty:
            print("No data found for that run/subrun/event!")
        else:
            make_heatmap(df_evt, vmin=args.vmin, vmax=args.vmax, addfilter=not args.no_filter)