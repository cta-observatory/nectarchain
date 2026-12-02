import re

from bokeh.layouts import row
from bokeh.models import Button, ColumnDataSource, CustomJS

EXPORT_CSS_PREFIX = "nectarchain-export-"

PNG_EXPORT_JS = r"""
function deep_query_all(root, selector, acc = []) {
    const scope = (
        root instanceof Element && root.shadowRoot != null
    ) ? root.shadowRoot : root;
    acc.push(...scope.querySelectorAll(selector));
    for (const el of scope.querySelectorAll("*")) {
        if (el.shadowRoot != null) { deep_query_all(el, selector, acc); }
    }
    return acc;
}
const plots = deep_query_all(document, "." + css_class);
if (plots.length == 0) { return; }
const layers = deep_query_all(plots[0], "canvas.bk-layer");
if (layers.length == 0) { return; }
const out = document.createElement("canvas");
out.width = layers[0].width;
out.height = layers[0].height;
const ctx = out.getContext("2d");
for (const layer of layers) { ctx.drawImage(layer, 0, 0); }
out.toBlob((blob) => {
    if (blob == null) { return; }
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = filename;
    link.dispatchEvent(new MouseEvent("click"));
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}, "image/png");
"""

CSV_EXPORT_JS = r"""
function download_csv(source, name) {
    const data = source.data;
    const keys = Object.keys(data);
    if (keys.length == 0) { return; }
    const n = data[keys[0]].length;
    const lines = [keys.join(",")];
    for (let i = 0; i < n; i++) {
        const cols = [];
        for (const k of keys) { cols.push(data[k][i]); }
        lines.push(cols.join(","));
    }
    const blob = new Blob([lines.join("\n")], {type: "text/csv;charset=utf-8"});
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = name;
    link.dispatchEvent(new MouseEvent("click"));
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}
for (let i = 0; i < sources.length; i++) {
    const suffix = labels.length > 1 ? "__" + labels[i] : "";
    download_csv(sources[i], filename + suffix + ".csv");
}
"""


def _safe_filename(name):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)


def make_export_row(fig, data_sources, base_filename):
    """Build a row with 'Export PNG' and 'Export CSV' buttons for a figure.

    Parameters
    ----------
    fig : bokeh.plotting.figure
        Figure the buttons export. It is tagged with a unique CSS class
        so the PNG callback can locate its canvas in the DOM.
    data_sources : dict[str, bokeh.models.ColumnDataSource] | ColumnDataSource
        Data sources backing the figure, mapped to a label used in the CSV
        filename when more than one source is given
        (``<base>__<label>.csv``, or just ``<base>.csv`` for a single source).
    base_filename : str
        Base name for the downloaded files (without extension).

    Returns
    -------
    bokeh.layouts.row
        Row containing the two export buttons.
    """

    if isinstance(data_sources, ColumnDataSource):
        data_sources = {"data": data_sources}
    labels = list(data_sources.keys())
    sources = list(data_sources.values())
    base_filename = _safe_filename(base_filename)

    fig.css_classes = [*fig.css_classes, EXPORT_CSS_PREFIX + fig.id]

    png_button = Button(label="Export PNG", button_type="primary")
    png_button.js_on_click(
        CustomJS(
            args=dict(
                css_class=EXPORT_CSS_PREFIX + fig.id, filename=base_filename + ".png"
            ),
            code=PNG_EXPORT_JS,
        )
    )

    csv_button = Button(label="Export CSV", button_type="primary")
    csv_button.js_on_click(
        CustomJS(
            args=dict(sources=sources, labels=labels, filename=base_filename),
            code=CSV_EXPORT_JS,
        )
    )

    return row(png_button, csv_button)
