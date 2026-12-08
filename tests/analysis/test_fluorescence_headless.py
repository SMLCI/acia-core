"""Plain Python first: the whole fluorescence workflow runs as a script.

A fresh ``python`` process with no IPython kernel and with anywidget made
unimportable builds a schedule from objects, applies a custom style, prunes the
lineage, and saves all four views plus the pruned lineage as PDF and SVG.
"""

import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

SCRIPT = textwrap.dedent(
    """
    import sys
    sys.modules["anywidget"] = None      # import anywidget -> ImportError
    sys.modules["IPython"] = None
    import matplotlib
    matplotlib.use("Agg")

    from acia.analysis.fluorescence import (
        plot_class_shares, plot_fluorescence_distribution,
        plot_fluorescence_lineage, plot_selected_traces,
    )
    from acia.analysis.plot_style import ConditionStyle, PlotStyle
    from acia.analysis.schedule import Condition, ConditionSchedule, Event
    from acia.tracking.utils import prune_lineage
    from tests.analysis.test_fluorescence import lineage

    out = sys.argv[1]
    fl, g = lineage()
    schedule = ConditionSchedule(
        [Condition("glc", 0, 0.25), Condition("lac", 0.25, 1, color="#f0bfd2"), Event("IPTG", 0.5)],
        unit="h",
    )
    style = PlotStyle(fluorescence_cmap="magenta",
                      conditions=ConditionStyle(tint=False, durations=False))
    small = prune_lineage(g, keep=[4, 3], descendants=1, siblings="collapse")
    figs = {
        "lineage": plot_fluorescence_lineage(fl, g, schedule=schedule, style=style),
        "pruned": plot_fluorescence_lineage(fl, small, schedule=schedule, style=style),
        "traces": plot_selected_traces(fl, g, [4, 3], schedule=schedule, style=style),
        "classes": plot_class_shares(fl, bin="15 min", classes=3, schedule=schedule, style=style),
        "violins": plot_fluorescence_distribution(fl, bin="15 min", min_n=1, schedule=None, style=style),
    }
    for name, fig in figs.items():
        for ext in ("pdf", "svg"):
            fig.savefig(f"{out}/{name}.{ext}")
    assert "IPython" not in sys.modules or sys.modules["IPython"] is None
    print("ok")
    """
)


def test_script_without_widget_or_kernel(tmp_path):
    res = subprocess.run(
        [sys.executable, "-c", SCRIPT, str(tmp_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip().endswith("ok")
    names = {"lineage", "pruned", "traces", "classes", "violins"}
    saved = {p.name for p in tmp_path.iterdir() if p.stat().st_size > 0}
    assert saved == {f"{n}.{e}" for n in names for e in ("pdf", "svg")}
