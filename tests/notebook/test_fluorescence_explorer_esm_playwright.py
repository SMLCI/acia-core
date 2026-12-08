"""Headless-browser verification of the ``FluorescenceExplorer`` ESM JavaScript.

Loads the real ``acia.notebook._FLUORESCENCE_EXPLORER_ESM`` and the real
plotly.js in a headless Chromium (Playwright) against a mock anywidget
``model`` holding the traits of a real ``FluorescenceExplorer``:

* the four figures render, from the Python-built Plotly JSON;
* clicking a cell in the lineage toggles it in ``selected``;
* the mode buttons, the "individual cells" box and the distribution select
  write their traits; the display options write ``style_options``;
* a new ``fig_traces`` from Python redraws the trace panel (the Python side of
  that loop is ``test_fluorescence_explorer.py``);
* chips remove a cell, and the disposer tears the widget down.

Skips cleanly without anywidget or a Playwright Chromium browser.
"""

from __future__ import annotations

import pytest

pytest.importorskip("anywidget")
sync_api = pytest.importorskip("playwright.sync_api")

from acia.analysis.schedule import parse_schedule  # noqa: E402
from acia.notebook import _FLUORESCENCE_EXPLORER_ESM, FluorescenceExplorer  # noqa: E402
from tests.analysis.test_fluorescence import lineage  # noqa: E402

TRAITS = [
    "fig_lineage",
    "fig_traces",
    "fig_classes",
    "fig_distribution",
    "selected",
    "mode",
    "individual",
    "kind",
    "style_options",
    "cmap_choices",
    "chips",
    "clashes",
    "plotly_js",
    "plotly_version",
]

# In-page harness: mounts the ESM against a mock model and exposes helpers on
# window.__h. A subscription fires whenever one of its "change:x" traits is set.
_HARNESS = r"""
async ([esm, traits]) => {
  const blob = new Blob([esm], { type: "text/javascript" });
  const mod = await import(URL.createObjectURL(blob));

  const data = traits;
  const subs = [];
  const writes = [];
  const model = {
    get: (k) => data[k],
    set: (k, v) => {
      data[k] = v;
      writes.push(k);
      for (const s of subs) {
        if (s.events.split(/\s+/).includes("change:" + k)) s.cb();
      }
    },
    save_changes: () => {},
    on: (events, cb) => { subs.push({ events, cb }); },
    off: (events, cb) => {
      for (let i = subs.length - 1; i >= 0; i--) {
        if (subs[i].events === events && subs[i].cb === cb) subs.splice(i, 1);
      }
    },
  };

  const el = document.getElementById("widget");
  const cleanup = mod.default.render({ model, el });
  const view = (name) => el.querySelector('[data-view="' + name + '"]');
  const role = (name) => el.querySelector('[data-role="' + name + '"]');

  window.__h = {
    data, model, cleanup, writes, subs,
    plots: () => el.querySelectorAll(".js-plotly-plot").length,
    nTraces: (name) => view(name).data.length,
    // a plotly_click on the lineage marker of cell `id`
    // page position of the first lineage marker of cell `id` (the browser-side
    // decoded customdata, so this also checks the Python -> JSON -> plotly.js path)
    markerOf: (id) => {
      const gd = view("lineage");
      const tr = gd._fullData.find((t) => t.mode === "markers");
      const i = Array.from(tr.customdata).findIndex((c) => Number(c) === id);
      const r = gd.querySelector(".nsewdrag").getBoundingClientRect();
      const xa = gd._fullLayout.xaxis, ya = gd._fullLayout.yaxis;
      return { x: r.left + xa.l2p(tr.x[i]), y: r.top + ya.l2p(tr.y[i]) };
    },
    clickMode: (m) => el.querySelector('[data-mode="' + m + '"]').click(),
    check: (name, on) => { const b = role(name); b.checked = on; b.dispatchEvent(new Event("change")); },
    choose: (name, v) => { const s = role(name); s.value = v; s.dispatchEvent(new Event("change")); },
    chipCells: () => Array.from(el.querySelectorAll("[data-cell]")).map((c) => Number(c.dataset.cell)),
    clickChip: (id) => el.querySelector('[data-cell="' + id + '"]').click(),
  };
  return true;
}
"""


@pytest.fixture(scope="module")
def traits():
    fl, g = lineage()
    ex = FluorescenceExplorer(
        fl,
        g,
        schedule=parse_schedule("glc: 0-0.25\nlac: 0.25-1\nIPTG: 0.5"),
        bin="15 min",
        classes=3,
        min_n=1,
    )
    plain = {t: getattr(ex, t) for t in TRAITS}
    ex.selected = [5]
    ex.mode = "descendants"
    ex.individual = True
    return plain, ex.fig_traces


@pytest.fixture(scope="module")
def browser():
    from playwright.sync_api import Error as PWError

    try:
        with sync_api.sync_playwright() as p:
            try:
                b = p.chromium.launch()
            except PWError as exc:
                pytest.skip(f"Chromium not available for Playwright: {exc}")
            yield b
            b.close()
    except PWError as exc:  # pragma: no cover - environment guard
        pytest.skip(f"Playwright could not start: {exc}")


@pytest.fixture
def page(browser, traits):
    page = browser.new_page(viewport={"width": 1000, "height": 900})
    page.set_content('<!doctype html><html><body><div id="widget"></div></body></html>')
    page.evaluate(_HARNESS, [_FLUORESCENCE_EXPLORER_ESM, traits[0]])
    yield page
    page.close()


def h(page, expr):
    return page.evaluate(f"() => window.__h.{expr}")


def test_four_figures_render(page):
    assert h(page, "plots()") == 4
    assert h(page, "nTraces('lineage')") > 0


def click_cell(page, cell):
    """A real mouse click on the rendered marker of ``cell``."""
    pos = h(page, f"markerOf({cell})")
    page.mouse.move(pos["x"], pos["y"])
    page.wait_for_timeout(100)  # plotly picks the hovered point
    page.mouse.click(pos["x"], pos["y"])


def test_clicking_a_cell_toggles_it(page):
    click_cell(page, 4)
    assert h(page, "data.selected") == [4]
    click_cell(page, 2)
    assert h(page, "data.selected") == [4, 2]
    click_cell(page, 4)
    assert h(page, "data.selected") == [2]


def test_mode_individual_and_kind_write_their_traits(page):
    h(page, "clickMode('descendants')")
    assert h(page, "data.mode") == "descendants"
    h(page, "check('individual', true)")
    assert h(page, "data.individual") is True
    h(page, "choose('kind', 'box')")
    assert h(page, "data.kind") == "box"


def test_new_trace_figure_from_python_redraws_the_panel(page, traits):
    before = h(page, "nTraces('traces')")
    page.evaluate("(fig) => window.__h.model.set('fig_traces', fig)", traits[1])
    assert h(page, "nTraces('traces')") > before


def test_display_options_write_style_options(page):
    h(page, "check('bar', false)")
    h(page, "choose('fluorescence_cmap', 'green')")
    opts = h(page, "data.style_options")
    assert opts["bar"] is False and opts["fluorescence_cmap"] == "green"
    assert opts["tint"] is True  # untouched switches keep their value


def test_chips_follow_python_and_remove_a_cell(page):
    page.evaluate(
        "() => { window.__h.model.set('selected', [5, 3]);"
        " window.__h.model.set('chips', [{id: 5, name: 'A', color: '#eb6834'},"
        " {id: 3, name: 'B', color: '#1baf7a'}]); }"
    )
    assert h(page, "chipCells()") == [5, 3]
    h(page, "clickChip(5)")
    assert h(page, "data.selected") == [3]


def test_disposer_removes_the_widget(page):
    h(page, "cleanup()")
    assert h(page, "plots()") == 0
    assert h(page, "subs.length") == 0
