#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
import posixpath
import re
import sys
import tempfile
import textwrap
import traceback
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
from matplotlib.colors import TABLEAU_COLORS
from matplotlib.figure import Figure
from numpy.polynomial import Polynomial

try:  # the numerical core and test work without Tk
    import tkinter as tk
    from tkinter import filedialog, ttk
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
    HAVE_TK = True
except Exception:  # pragma: no cover
    tk = ttk = filedialog = FigureCanvasTkAgg = NavigationToolbar2Tk = None
    HAVE_TK = False

# Constants
PLOT_KINDS = ["Scatter", "Line", "Histogram", "Cumulative (CDF)", "2D histogram"]
ONE_AXIS_KINDS = {"Histogram", "Cumulative (CDF)"}
FIT_KINDS = ["None", "Polynomial", "Logarithmic", "Exponential", "Power law", "Optimal (auto)"]
FILE_COL = "_FileIndex"          # extra column added when several files are loaded
COLORS = list(TABLEAU_COLORS.values())

# TNG: SubhaloStellarPhotometrics is (N, 8) = U, B, V, K, g, r, i, z
BAND_LABELS = {
    "SubhaloStellarPhotometrics": ["U", "B", "V", "K", "g", "r", "i", "z"],
    "GFM_StellarPhotometrics": ["U", "B", "V", "K", "g", "r", "i", "z"],
}
PERIODIC_NAME = re.compile(r"(Pos|CM|Coordinates|CenterOfMass)$")


# HDF5 reading
@dataclass(frozen=True)
class DatasetInfo:
    path: str                 # e.g. "Subhalo/SubhaloVel"
    table: str                # parent group, e.g. "Subhalo" ("/" for the root)
    name: str                 # last key, e.g. "SubhaloVel"
    rows: int                 # total rows over all files
    tail: Tuple[int, ...]     # shape after the first axis, () for 1-D data
    dtype: str


@dataclass(frozen=True)
class Column:
    """One scalar column: a 1-D dataset, or one component of a 2-D+ dataset."""
    label: str
    path: str
    comp: Optional[int]       # flat index into the trailing axes, None for 1-D
    periodic_guess: bool


def _natural_key(path: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", os.path.basename(path))]


def list_h5_files(path: str) -> List[str]:
    path = os.path.expanduser(path.strip())
    if os.path.isdir(path):
        files = [os.path.join(path, n) for n in os.listdir(path)
                 if n.lower().endswith((".hdf5", ".h5", ".hdf"))]
    elif os.path.isfile(path):
        files = [path]
    else:
        raise ValueError(f"'{path}' is not an existing file or folder.")
    if not files:
        raise ValueError(f"No .hdf5/.h5 files found in '{path}'.")
    return sorted(files, key=_natural_key)


def scan_files(files: Sequence[str]) -> Tuple[Dict[str, DatasetInfo], Optional[float]]:
    """Collect every numeric dataset (leaf) over all files + the box size.

    Chunk files can lack whole groups (a TNG chunk with zero subhalos has no
    'Subhalo' group), so the union over all files is taken.
    """
    acc: Dict[str, dict] = {}
    box: Optional[float] = None
    for fp in files:
        found = []
        with h5py.File(fp, "r") as f:
            if box is None and "Header" in f and "BoxSize" in f["Header"].attrs:
                box = float(np.ravel(f["Header"].attrs["BoxSize"])[0])

            def visit(name, obj):
                if isinstance(obj, h5py.Dataset) and obj.ndim >= 1 and obj.dtype.kind in "biuf":
                    found.append((name, tuple(int(s) for s in obj.shape), obj.dtype.name))

            f.visititems(visit)
        for name, shape, dt in found:
            if name not in acc:
                acc[name] = {"rows": 0, "tail": shape[1:], "dtype": dt}
            elif acc[name]["tail"] != shape[1:]:
                raise ValueError(f"'{name}' has different trailing shapes in different files "
                                 f"({acc[name]['tail']} vs {shape[1:]}).")
            acc[name]["rows"] += shape[0]
    infos = {}
    for path, d in acc.items():
        table = posixpath.dirname(path) or "/"
        infos[path] = DatasetInfo(path, table, posixpath.basename(path), d["rows"], d["tail"], d["dtype"])
    return infos, box


def component_labels(name: str, tail: Tuple[int, ...]) -> List[str]:
    n = int(np.prod(tail))
    if len(tail) == 1:
        if name in BAND_LABELS and len(BAND_LABELS[name]) == n:
            names = BAND_LABELS[name]
        elif n == 3:
            names = ["x", "y", "z"]
        else:
            names = [str(i) for i in range(n)]
        return [f"{name}[{s}]" for s in names]
    return [f"{name}[{','.join(str(i) for i in np.unravel_index(k, tail))}]" for k in range(n)]


def expand_columns(info: DatasetInfo) -> List[Column]:
    guess = bool(PERIODIC_NAME.search(info.name))
    if not info.tail:
        return [Column(info.name, info.path, None, guess)]
    return [Column(lab, info.path, k, guess) for k, lab in enumerate(component_labels(info.name, info.tail))]


def flat_component(arr: np.ndarray, comp: Optional[int]) -> np.ndarray:
    return arr if comp is None else arr.reshape(arr.shape[0], -1)[:, comp]


def read_table(files: Sequence[str], paths: Sequence[str]) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Read the given datasets from all files and concatenate them.

    Returns ({path: array}, file_index_per_row).  The file index counts the
    position in `files` (empty chunk files keep their number).
    """
    chunks: Dict[str, list] = {p: [] for p in paths}
    fidx = []
    for i, fp in enumerate(files):
        with h5py.File(fp, "r") as f:
            present = [p in f for p in paths]
            if not any(present):
                continue                      # this chunk has no rows of this table
            if not all(present):
                missing = [p for p, ok in zip(paths, present) if not ok]
                raise ValueError(f"{os.path.basename(fp)} lacks {missing} but has other requested datasets.")
            arrs = {p: f[p][()] for p in paths}
        lengths = {a.shape[0] for a in arrs.values()}
        if len(lengths) != 1:
            raise ValueError(f"{os.path.basename(fp)}: the chosen datasets have different numbers of rows "
                             f"({sorted(lengths)}). Choose datasets from one table only.")
        n = lengths.pop()
        for p in paths:
            chunks[p].append(arrs[p])
        fidx.append(np.full(n, i, dtype=np.int64))
    if not fidx:
        raise ValueError("None of the files contain the requested datasets.")
    return {p: np.concatenate(v) for p, v in chunks.items()}, np.concatenate(fidx)


# Selection (order + top/bottom N)
def parse_counts(text: str) -> List[int]:
    cleaned = text.strip().strip("()[]{}").strip()
    if not cleaned:
        raise ValueError("Enter at least one number, e.g. 10 or (1, 10, -100).")
    out: List[int] = []
    for tok in re.split(r"[,\s;]+", cleaned):
        if not tok:
            continue
        if not re.fullmatch(r"[+-]?\d+", tok):
            raise ValueError(f"'{tok}' is not a whole number.")
        n = int(tok)
        if n == 0:
            raise ValueError("0 is not allowed: use positive numbers for top, negative for bottom.")
        if n not in out:
            out.append(n)
    return out


def sample_name(n: int) -> str:
    return f"top {n}" if n > 0 else f"bottom {-n}"


def parse_optional_float(text: str, what: str) -> Optional[float]:
    text = text.strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        raise ValueError(f"{what}: '{text}' is not a number.") from None


def select_samples(sort_key: np.ndarray, file_index: np.ndarray, counts: Sequence[int],
                   descending: bool = False, per_file: bool = False,
                   vmin: Optional[float] = None, vmax: Optional[float] = None) -> Dict[int, np.ndarray]:
    key = np.asarray(sort_key)
    valid = np.ones(key.shape, dtype=bool)
    if key.dtype.kind == "f":
        valid &= np.isfinite(key)
    if vmin is not None:
        valid &= key >= vmin
    if vmax is not None:
        valid &= key <= vmax
    if per_file and key.size:
        bounds = np.flatnonzero(np.diff(file_index)) + 1       # file_index is non-decreasing
        groups = np.split(np.arange(key.size), bounds)
    else:
        groups = [np.arange(key.size)]
    parts: Dict[int, list] = {n: [] for n in counts}
    for g in groups:
        idx = g[valid[g]]
        order = idx[np.argsort(key[idx], kind="stable")]
        if descending:
            order = order[::-1]
        for n in counts:
            parts[n].append(order[:n] if n > 0 else order[n:])
    return {n: (np.concatenate(p) if p else np.array([], dtype=np.int64)) for n, p in parts.items()}


@dataclass
class Sample:
    name: str
    count: int
    data: Dict[str, np.ndarray]       # column label: values of this sample
    group: np.ndarray                 # file index of each row


@dataclass
class Extraction:
    samples: List[Sample]
    labels: List[str]
    periodic_guess: Dict[str, bool]
    box: Optional[float]
    multi_file: bool
    per_file: bool
    description: str


def extract(files: Sequence[str], columns: Sequence[Column], sort_col: Column, counts: Sequence[int],
            descending: bool = False, per_file: bool = False, vmin: Optional[float] = None,
            vmax: Optional[float] = None, box: Optional[float] = None,
            description: str = "") -> Extraction:
    paths = sorted({c.path for c in columns} | {sort_col.path})
    arrays, fidx = read_table(files, paths)
    key = flat_component(arrays[sort_col.path], sort_col.comp)
    picks = select_samples(key, fidx, counts, descending, per_file, vmin, vmax)
    if all(len(ix) == 0 for ix in picks.values()):
        raise ValueError("No rows are left after removing non-finite / out-of-range sort-key values.")
    flat = {c.label: flat_component(arrays[c.path], c.comp) for c in columns}
    multi = np.unique(fidx).size > 1
    samples = []
    for n in counts:
        idx = picks[n]
        data = {lab: arr[idx] for lab, arr in flat.items()}
        if multi:
            data[FILE_COL] = fidx[idx]
        samples.append(Sample(sample_name(n), n, data, fidx[idx]))
    labels = [c.label for c in columns] + ([FILE_COL] if multi else [])
    guess = {c.label: c.periodic_guess for c in columns}
    return Extraction(samples, labels, guess, box, multi, per_file, description)


def write_samples_csv(path: str, ex: Extraction) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sample"] + ex.labels)
        for s in ex.samples:
            cols = [s.data[l] for l in ex.labels]
            for i in range(len(s.group)):
                w.writerow([s.name] + [c[i].item() for c in cols])


# Axis transforms (mean subtraction, periodic box)
@dataclass
class AxisSettings:
    column: str = ""
    subtract_mean: bool = False
    periodic: bool = False
    absolute: bool = False
    log: bool = False


def wrap_delta(d: np.ndarray, box: float) -> np.ndarray:
    """Minimum-image wrap of differences into [-box/2, box/2)."""
    return d - box * np.floor(d / box + 0.5)


def circular_mean(x: np.ndarray, box: float) -> Tuple[float, float]:
    """Mean of periodic coordinates; returns (mean, resultant length R in [0,1]).
    R near 1 = tightly clustered, R near 0 = spread over the whole box."""
    theta = 2.0 * np.pi * np.asarray(x, float) / box
    c, s = np.cos(theta).mean(), np.sin(theta).mean()
    return float(np.arctan2(s, c) * box / (2.0 * np.pi)), float(np.hypot(c, s))


def transform_axis(values, groups, axis: AxisSettings, box: Optional[float],
                   per_group: bool = False) -> Tuple[np.ndarray, List[str]]:
    v = np.array(values, dtype=float)             # copy
    notes: List[str] = []
    if axis.periodic and not (box and box > 0):
        raise ValueError("'Periodic box' needs a positive box size (enter it on the setup screen).")
    with np.errstate(invalid="ignore"):
        if axis.periodic:
            v = np.mod(v, box)
        if axis.subtract_mean:
            if per_group and groups is not None and np.unique(groups).size > 1:
                segs = [np.flatnonzero(groups == g) for g in np.unique(groups)]
            else:
                segs = [np.arange(v.size)]
            weakest = 1.0
            for ix in segs:
                seg = v[ix]
                fin = np.isfinite(seg)
                if not fin.any():
                    continue
                if axis.periodic:
                    mu, R = circular_mean(seg[fin], box)
                    weakest = min(weakest, R)
                    v[ix] = wrap_delta(seg - mu, box)
                else:
                    v[ix] = seg - seg[fin].mean()
            if axis.periodic and weakest < 0.1:
                notes.append(f"{axis.column}: points are spread over most of the box (R={weakest:.2f}); "
                             "the periodic mean is poorly defined.")
        if axis.absolute:
            v = np.abs(v)
    return v, notes


# Fitting
@dataclass
class FitResult:
    kind: str
    equation: str
    params: Tuple[float, ...]
    r2: float
    rss: float
    n: int
    k: int
    bic: float
    predict: Callable[[np.ndarray], np.ndarray]


def _pad(c, length):
    c = np.asarray(c, float)
    return np.pad(c, (0, max(0, length - c.size)))


def _poly_text(c) -> str:
    terms = []
    for p in range(len(c) - 1, -1, -1):
        coef = float(c[p])
        if coef == 0.0 and len(c) > 1:
            continue
        mag = f"{abs(coef):.4g}"
        body = mag if p == 0 else (f"{mag} x" if p == 1 else f"{mag} x^{p}")
        sign = "-" if coef < 0 else "+"
        terms.append((sign, body))
    if not terms:
        return "0"
    out = ("-" if terms[0][0] == "-" else "") + terms[0][1]
    for sign, body in terms[1:]:
        out += f" {sign} {body}"
    return out


def _make(kind, eq, params, predict, x, y, k) -> FitResult:
    n = y.size
    with np.errstate(all="ignore"):
        yhat = np.asarray(predict(x), float)
        rss = float(np.sum((y - yhat) ** 2))
    sst = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - rss / sst if (sst > 0 and np.isfinite(rss)) else float("nan")
    if np.isfinite(rss):
        rss_eff = max(rss, 1e-16 * sst, 1e-300)       # floor: ignore round-off-level residuals
        bic = n * np.log(rss_eff / n) + k * np.log(n)
    else:
        bic = float("inf")
    return FitResult(kind, eq, tuple(float(p) for p in params), r2, rss, n, k, float(bic), predict)


def _need_distinct(x, m):
    nu = np.unique(x).size
    if nu < m:
        raise ValueError(f"need at least {m} distinct x values (have {nu}).")


def fit_polynomial(x, y, degree: int) -> FitResult:
    if degree < 0:
        raise ValueError("degree must be >= 0")
    _need_distinct(x, degree + 1)
    p = Polynomial.fit(x, y, degree)              # fitted on a scaled x for stability
    c = _pad(p.convert().coef, degree + 1)        # coefficients in raw x
    return _make(f"Polynomial (degree {degree})", "y = " + _poly_text(c), c,
                 lambda t: p(np.asarray(t, float)), x, y, degree + 1)


def fit_logarithmic(x, y) -> FitResult:
    if np.any(x <= 0):
        raise ValueError("logarithmic fit needs x > 0")
    _need_distinct(x, 2)
    p = Polynomial.fit(np.log(x), y, 1)
    a, b = _pad(p.convert().coef, 2)
    sign = "+" if b >= 0 else "-"
    return _make("Logarithmic", f"y = {a:.4g} {sign} {abs(b):.4g} ln(x)", (a, b),
                 lambda t: a + b * np.log(np.asarray(t, float)), x, y, 2)


def fit_exponential(x, y) -> FitResult:
    if np.any(y <= 0):
        raise ValueError("exponential fit needs y > 0")
    _need_distinct(x, 2)
    p = Polynomial.fit(x, np.log(y), 1, w=y / y.max())    # weights ~ y: approximates least squares in y
    lna, b = _pad(p.convert().coef, 2)
    a = float(np.exp(lna))
    return _make("Exponential", f"y = {a:.4g} exp({b:.4g} x)", (a, b),
                 lambda t: a * np.exp(b * np.asarray(t, float)), x, y, 2)


def fit_power(x, y) -> FitResult:
    if np.any(x <= 0) or np.any(y <= 0):
        raise ValueError("power-law fit needs x > 0 and y > 0")
    _need_distinct(x, 2)
    p = Polynomial.fit(np.log(x), np.log(y), 1, w=y / y.max())
    lna, b = _pad(p.convert().coef, 2)
    a = float(np.exp(lna))
    return _make("Power law", f"y = {a:.4g} x^{b:.4g}", (a, b),
                 lambda t: a * np.asarray(t, float) ** b, x, y, 2)


def fit_optimal(x, y, max_degree: int = 6) -> FitResult:
    """Best of polynomial(1..max_degree), log, exp, power by BIC in y-space."""
    cands: List[FitResult] = []

    def attempt(fn, *args):
        try:
            cands.append(fn(x, y, *args))
        except ValueError:
            pass

    for d in range(1, max_degree + 1):
        attempt(fit_polynomial, d)
    if np.all(x > 0):
        attempt(fit_logarithmic)
    if np.all(y > 0):
        attempt(fit_exponential)
    if np.all(x > 0) and np.all(y > 0):
        attempt(fit_power)
    cands = [c for c in cands if c.n >= c.k + 2 and np.isfinite(c.bic)]
    if not cands:
        raise ValueError("not enough points for an automatic fit")
    best = min(cands, key=lambda c: (c.bic, c.k))
    return replace(best, kind=f"Optimal -> {best.kind}")


def run_fit(kind: str, x, y, degree: int) -> Tuple[Optional[FitResult], List[str]]:
    notes: List[str] = []
    if kind == "None":
        return None, notes
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    need = None
    if kind == "Logarithmic":
        need = x > 0
    elif kind == "Exponential":
        need = y > 0
    elif kind == "Power law":
        need = (x > 0) & (y > 0)
    if need is not None and not need.all():
        notes.append(f"{int((~need).sum())} point(s) outside the domain of the {kind.lower()} fit were excluded from it.")
        x, y = x[need], y[need]
    if x.size < 2:
        raise ValueError("fewer than 2 points to fit")
    if kind == "Polynomial":
        return fit_polynomial(x, y, degree), notes
    if kind == "Logarithmic":
        return fit_logarithmic(x, y), notes
    if kind == "Exponential":
        return fit_exponential(x, y), notes
    if kind == "Power law":
        return fit_power(x, y), notes
    if kind == "Optimal (auto)":
        return fit_optimal(x, y), notes
    raise ValueError(f"unknown fit kind '{kind}'")


# Rendering
@dataclass
class PlotSettings:
    kind: str = "Scatter"
    x: AxisSettings = field(default_factory=AxisSettings)
    y: AxisSettings = field(default_factory=AxisSettings)
    samples: List[str] = field(default_factory=list)
    bins: int = 50
    density: bool = False
    fit: str = "None"
    degree: int = 2
    mean_per_file: bool = False


@dataclass
class RenderResult:
    equations: List[str]
    notes: List[str]


@dataclass
class _Series:
    name: str
    color: str
    x: np.ndarray
    y: Optional[np.ndarray]


def axis_label(a: AxisSettings) -> str:
    s = a.column
    if a.subtract_mean:
        s += " - mean"
    if a.absolute:
        s = f"|{s}|"
    if a.log:
        s += "  (log)"
    return s


def _edges(arrays: Sequence[np.ndarray], nb: int, log: bool) -> np.ndarray:
    allv = np.concatenate(arrays)
    lo, hi = float(allv.min()), float(allv.max())
    if lo == hi:
        if log:
            lo, hi = lo / 2.0, hi * 2.0
        else:
            pad = 0.5 if lo == 0 else abs(lo) * 0.05
            lo, hi = lo - pad, hi + pad
    return np.geomspace(lo, hi, nb + 1) if log else np.linspace(lo, hi, nb + 1)


def render(fig: Figure, ex: Extraction, st: PlotSettings) -> RenderResult:
    fig.clear()
    ax = fig.add_subplot(111)
    two_axes = st.kind not in ONE_AXIS_KINDS
    notes: List[str] = []
    equations: List[str] = []

    chosen = [s for s in ex.samples if s.name in st.samples]
    if not chosen:
        raise ValueError("Tick at least one sample.")
    if st.x.column not in ex.labels or (two_axes and st.y.column not in ex.labels):
        raise ValueError("Choose a dataset for each axis.")

    series: List[_Series] = []
    for s in chosen:
        color = COLORS[ex.samples.index(s) % len(COLORS)]
        x, nx = transform_axis(s.data[st.x.column], s.group, st.x, ex.box, st.mean_per_file)
        notes += nx
        with np.errstate(invalid="ignore"):
            ok = np.isfinite(x)
            if st.x.log:
                ok &= x > 0
            y = None
            if two_axes:
                y, ny = transform_axis(s.data[st.y.column], s.group, st.y, ex.box, st.mean_per_file)
                notes += ny
                ok &= np.isfinite(y)
                if st.y.log:
                    ok &= y > 0
        dropped = int((~ok).sum())
        if dropped:
            notes.append(f"{s.name}: {dropped} point(s) not shown (non-finite, or <= 0 on a log axis).")
        series.append(_Series(s.name, color, x[ok], None if y is None else y[ok]))

    kind = st.kind
    # one-axis plots 
    if kind in ONE_AXIS_KINDS:
        live = [s for s in series if s.x.size]
        if not live:
            raise ValueError("Nothing to plot (all points were filtered out).")
        if kind == "Histogram":
            edges = _edges([s.x for s in live], st.bins, st.x.log)
            for s in live:
                rms = float(np.sqrt(np.mean(s.x ** 2)))
                ax.hist(s.x, bins=edges, histtype="step", linewidth=1.8, density=st.density, color=s.color,
                        label=f"{s.name} (n={s.x.size}, mean={s.x.mean():.3g}, RMS={rms:.3g})")
            ax.set_ylabel("Normalized frequency" if st.density else "Count")
        else:
            for s in live:
                xs = np.sort(s.x)
                ax.step(xs, np.arange(1, xs.size + 1) / xs.size, where="post", color=s.color,
                        label=f"{s.name} (n={xs.size})")
            ax.set_ylabel("Cumulative fraction")
            ax.set_ylim(0, 1.02)
        ax.set_xlabel(axis_label(st.x))
        if st.x.log:
            ax.set_xscale("log")
        if st.fit != "None":
            notes.append("Fits apply to Scatter / Line / 2D histogram plots only.")

    # two-axis plots 
    else:
        if kind == "2D histogram":
            live = [s for s in series if s.x.size > 1]
            if not live:
                raise ValueError("Nothing to plot (need at least 2 points).")
            s0 = live[0]
            if len(series) > 1:
                notes.append(f"2D histogram shows only the first ticked sample ({s0.name}).")
            h = ax.hist2d(s0.x, s0.y, bins=[_edges([s0.x], st.bins, st.x.log), _edges([s0.y], st.bins, st.y.log)],
                          cmin=1, cmap="viridis")
            fig.colorbar(h[3], ax=ax, label="count")
            fit_series = [s0]
        else:
            fit_series = series
            for s in sorted(series, key=lambda q: -q.x.size):     # big samples first, small on top
                if not s.x.size:
                    continue
                label = f"{s.name} (n={s.x.size})"
                if kind == "Scatter":
                    size = 40 if s.x.size <= 20 else (18 if s.x.size <= 500 else 6)
                    ax.scatter(s.x, s.y, s=size, alpha=0.75, color=s.color, label=label)
                else:
                    o = np.argsort(s.x, kind="stable")
                    ax.plot(s.x[o], s.y[o], "-o", ms=3, lw=1, color=s.color, label=label)
        ax.set_xlabel(axis_label(st.x))
        ax.set_ylabel(axis_label(st.y))
        if st.x.log:
            ax.set_xscale("log")
        if st.y.log:
            ax.set_yscale("log")

        if st.fit != "None":
            for s in fit_series:
                if s.x.size < 2:
                    notes.append(f"{s.name}: too few points to fit.")
                    continue
                try:
                    fit, fnotes = run_fit(st.fit, s.x, s.y, st.degree)
                except ValueError as exc:
                    notes.append(f"{s.name}: fit failed - {str(exc).rstrip('.')}.")
                    continue
                notes += [f"{s.name}: {m}" for m in fnotes]
                if fit is None:
                    continue
                lo, hi = float(s.x.min()), float(s.x.max())
                xs = np.geomspace(lo, hi, 400) if (st.x.log and lo > 0) else np.linspace(lo, hi, 400)
                with np.errstate(all="ignore"):
                    ys = np.asarray(fit.predict(xs), float)
                good = np.isfinite(ys)
                ax.plot(xs[good], ys[good], "--", lw=2.2, color="red" if kind == "2D histogram" else s.color,
                        label=f"{s.name} fit")
                equations.append(f"[{s.name}] {fit.kind}:  {fit.equation}    "
                                 f"(R^2 = {fit.r2:.4f}, n = {fit.n})")

    if equations:
        ax.text(0.02, 0.98, "\n".join(textwrap.fill(e, 62) for e in equations), transform=ax.transAxes,
                va="top", ha="left", fontsize=7.5, family="monospace",
                bbox=dict(boxstyle="round", fc="white", ec="0.6", alpha=0.85))
    ax.grid(alpha=0.25)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8, loc="upper right")
    ax.set_title(ex.description, fontsize=9)
    fig.tight_layout()
    seen, uniq = set(), []
    for n in notes:
        if n not in seen:
            seen.add(n)
            uniq.append(n)
    return RenderResult(equations, uniq)


# Tk GUI
def _readonly_key(event):
    return None if (event.state & 0x4) else "break"      # allow Ctrl-C / Ctrl-A, block typing


class SetupView:
    #Screen 1: scan: choose datasets, ordering and counts.

    def __init__(self, app, parent, initial_path: str = ""):
        self.app = app
        self.frame = ttk.Frame(parent, padding=10)
        f = self.frame
        f.columnconfigure(1, weight=1)
        f.rowconfigure(2, weight=1)
        self.files: List[str] = []
        self.infos: Dict[str, DatasetInfo] = {}
        self.tables: Dict[str, List[DatasetInfo]] = {}
        self.col_by_label: Dict[str, Column] = {}

        self.path_var = tk.StringVar(value=initial_path)
        self.table_var = tk.StringVar()
        self.order_var = tk.StringVar()
        self.desc_var = tk.BooleanVar(value=False)
        self.vmin_var = tk.StringVar()
        self.vmax_var = tk.StringVar()
        self.counts_var = tk.StringVar(value="10")
        self.perfile_var = tk.BooleanVar(value=False)
        self.box_var = tk.StringVar()
        self.status_var = tk.StringVar()

        ttk.Label(f, text="HDF5 file or folder:").grid(row=0, column=0, sticky="w", pady=3)
        e = ttk.Entry(f, textvariable=self.path_var)
        e.grid(row=0, column=1, sticky="ew", padx=4)
        e.bind("<Return>", lambda _e: self.scan())
        btns = ttk.Frame(f)
        btns.grid(row=0, column=2, sticky="e")
        ttk.Button(btns, text="File...", command=self.browse_file).pack(side="left", padx=2)
        ttk.Button(btns, text="Folder...", command=self.browse_folder).pack(side="left", padx=2)
        ttk.Button(btns, text="Scan", command=self.scan).pack(side="left", padx=2)

        ttk.Label(f, text="Table (parent group):").grid(row=1, column=0, sticky="w", pady=3)
        self.table_cb = ttk.Combobox(f, textvariable=self.table_var, state="readonly", values=[])
        self.table_cb.grid(row=1, column=1, sticky="w", padx=4)
        self.table_cb.bind("<<ComboboxSelected>>", lambda _e: self.on_table())

        ttk.Label(f, text="Datasets to extract\n(Ctrl/Shift-click\nfor several):").grid(row=2, column=0, sticky="nw", pady=3)
        tbox = ttk.Frame(f)
        tbox.grid(row=2, column=1, columnspan=2, sticky="nsew", padx=4)
        tbox.columnconfigure(0, weight=1)
        tbox.rowconfigure(0, weight=1)
        self.tree = ttk.Treeview(tbox, columns=("name", "shape", "dtype"), show="headings",
                                 selectmode="extended", height=14)
        for col, text, width in (("name", "Dataset", 300), ("shape", "Shape (rows, ...)", 160), ("dtype", "Type", 90)):
            self.tree.heading(col, text=text)
            self.tree.column(col, width=width)
        sb = ttk.Scrollbar(tbox, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        sb.grid(row=0, column=1, sticky="ns")

        ttk.Label(f, text="Order by:").grid(row=3, column=0, sticky="w", pady=3)
        ob = ttk.Frame(f)
        ob.grid(row=3, column=1, columnspan=2, sticky="w", padx=4)
        self.order_cb = ttk.Combobox(ob, textvariable=self.order_var, state="readonly", values=[], width=40)
        self.order_cb.pack(side="left")
        ttk.Radiobutton(ob, text="Ascending (smallest first)", variable=self.desc_var, value=False).pack(side="left", padx=8)
        ttk.Radiobutton(ob, text="Descending (largest first)", variable=self.desc_var, value=True).pack(side="left")

        ttk.Label(f, text="Valid sort-key range\n(optional):").grid(row=4, column=0, sticky="w", pady=3)
        rb = ttk.Frame(f)
        rb.grid(row=4, column=1, columnspan=2, sticky="w", padx=4)
        ttk.Entry(rb, textvariable=self.vmin_var, width=12).pack(side="left")
        ttk.Label(rb, text="  to  ").pack(side="left")
        ttk.Entry(rb, textvariable=self.vmax_var, width=12).pack(side="left")
        ttk.Label(rb, text="   blank = no limit; e.g. max = -1 drops the 0.0 magnitudes of star-less subhalos").pack(side="left")

        ttk.Label(f, text="How many?\n(top > 0, bottom < 0)").grid(row=5, column=0, sticky="w", pady=3)
        cb = ttk.Frame(f)
        cb.grid(row=5, column=1, columnspan=2, sticky="w", padx=4)
        ce = ttk.Entry(cb, textvariable=self.counts_var, width=22)
        ce.pack(side="left")
        ttk.Label(cb, text="   e.g. 10   or   (1, 10, -100)  = top 1, top 10 and bottom 100 as separate samples").pack(side="left")

        ttk.Checkbutton(f, text="Select separately inside each file (TNG-Cluster: one file = one cluster)",
                        variable=self.perfile_var).grid(row=6, column=1, columnspan=2, sticky="w", padx=4, pady=3)

        ttk.Label(f, text="Box size:").grid(row=7, column=0, sticky="w", pady=3)
        bb = ttk.Frame(f)
        bb.grid(row=7, column=1, columnspan=2, sticky="w", padx=4)
        ttk.Entry(bb, textvariable=self.box_var, width=14).pack(side="left")
        ttk.Label(bb, text="   read from Header/BoxSize (same units as the positions; TNG: ckpc/h). Edit if wrong.").pack(side="left")

        ttk.Button(f, text="Extract and plot  >>", command=self.on_extract).grid(row=8, column=1, sticky="w", padx=4, pady=8)
        self.status = ttk.Label(f, textvariable=self.status_var, wraplength=1000, justify="left")
        self.status.grid(row=9, column=0, columnspan=3, sticky="w")

        if initial_path:
            self.scan()

    def set_status(self, msg: str, error: bool = False):
        self.status_var.set(msg)
        self.status.configure(foreground="red" if error else "black")

    def browse_file(self):
        p = filedialog.askopenfilename(filetypes=[("HDF5", "*.hdf5 *.h5"), ("All files", "*.*")])
        if p:
            self.path_var.set(p)
            self.scan()

    def browse_folder(self):
        p = filedialog.askdirectory()
        if p:
            self.path_var.set(p)
            self.scan()

    # actions 
    def scan(self):
        try:
            self.set_status("Scanning ...")
            self.frame.update_idletasks()
            files = list_h5_files(self.path_var.get())
            infos, box = scan_files(files)
            if not infos:
                raise ValueError("No numeric datasets found in these files.")
        except Exception as exc:
            traceback.print_exc()
            self.set_status(f"Error: {exc}", True)
            return
        self.files, self.infos = files, infos
        self.tables = {}
        for info in infos.values():
            self.tables.setdefault(info.table, []).append(info)
        for lst in self.tables.values():
            lst.sort(key=lambda i: i.name)
        names = sorted(self.tables)
        self.table_cb["values"] = names
        self.table_var.set("Subhalo" if "Subhalo" in self.tables else max(names, key=lambda t: len(self.tables[t])))
        self.box_var.set(f"{box:g}" if box else "")
        self.perfile_var.set(len(files) > 1)
        self.populate()
        msg = f"{len(files)} file(s), {len(infos)} numeric datasets in {len(names)} table(s)."
        if not box:
            msg += "  No Header/BoxSize found: type the box size if you need the periodic-box option."
        self.set_status(msg)

    def on_table(self):
        self.populate()

    def populate(self):
        self.tree.delete(*self.tree.get_children())
        infos = self.tables.get(self.table_var.get(), [])
        for info in infos:
            shape = "(" + ", ".join(str(s) for s in (info.rows,) + info.tail) + ")"
            self.tree.insert("", "end", iid=info.path, values=(info.name, shape, info.dtype))
        cols = [c for info in infos for c in expand_columns(info)]
        self.col_by_label = {c.label: c for c in cols}
        self.order_cb["values"] = [c.label for c in cols]
        self.order_var.set("")

    def on_extract(self):
        try:
            if not self.infos:
                raise ValueError("Scan a file or folder first.")
            sel = list(self.tree.selection())
            if not sel:
                raise ValueError("Select at least one dataset in the list.")
            label = self.order_var.get()
            if label not in self.col_by_label:
                raise ValueError("Choose what to order by.")
            counts = parse_counts(self.counts_var.get())
            vmin = parse_optional_float(self.vmin_var.get(), "Valid range minimum")
            vmax = parse_optional_float(self.vmax_var.get(), "Valid range maximum")
            box = parse_optional_float(self.box_var.get(), "Box size")
            if box is not None and box <= 0:
                raise ValueError("Box size must be positive.")
            cols = [c for p in sel for c in expand_columns(self.infos[p])]
            desc = bool(self.desc_var.get())
            per_file = bool(self.perfile_var.get())
            text = (f"{self.table_var.get()} ordered by {label} ({'descending' if desc else 'ascending'})"
                    + (", selected per file" if per_file else ""))
            self.set_status("Reading data ...")
            self.frame.update_idletasks()
            ex = extract(self.files, cols, self.col_by_label[label], counts, desc, per_file, vmin, vmax, box, text)
        except Exception as exc:
            traceback.print_exc()
            self.set_status(f"Error: {exc}", True)
            return
        self.set_status(f"Extracted {', '.join(f'{s.name}: {len(s.group)} rows' for s in ex.samples)}")
        self.app.show_plot(ex)


class PlotView:
    """Screen 2: axis drop-downs, plot type, fits."""

    def __init__(self, app, parent, ex: Extraction):
        self.app, self.ex = app, ex
        self.frame = ttk.Frame(parent)
        self.vars: Dict[str, Dict[str, object]] = {}
        labels = ex.labels

        top = ttk.Frame(self.frame, padding=(6, 6, 6, 0))
        top.pack(side="top", fill="x")
        self.x_widgets = self._axis_box(top, "X axis", "x", labels[0], 0)
        self.y_widgets = self._axis_box(top, "Y axis", "y", labels[1] if len(labels) > 1 else labels[0], 1)

        self.kind_var = tk.StringVar(value=PLOT_KINDS[0])
        self.bins_var = tk.StringVar(value="50")
        self.density_var = tk.BooleanVar(value=False)
        self.perfile_var = tk.BooleanVar(value=bool(ex.multi_file and ex.per_file))
        pb = ttk.LabelFrame(top, text="Plot", padding=6)
        pb.grid(row=0, column=2, sticky="nsew", padx=4)
        kc = ttk.Combobox(pb, textvariable=self.kind_var, values=PLOT_KINDS, state="readonly", width=18)
        kc.grid(row=0, column=0, columnspan=2, sticky="ew")
        kc.bind("<<ComboboxSelected>>", lambda _e: self.on_kind())
        ttk.Label(pb, text="Bins:").grid(row=1, column=0, sticky="w")
        be = ttk.Entry(pb, textvariable=self.bins_var, width=6)
        be.grid(row=1, column=1, sticky="w")
        be.bind("<Return>", self.refresh)
        ttk.Checkbutton(pb, text="Normalize (density)", variable=self.density_var, command=self.refresh).grid(
            row=2, column=0, columnspan=2, sticky="w")
        mp = ttk.Checkbutton(pb, text="Mean per file", variable=self.perfile_var, command=self.refresh)
        mp.grid(row=3, column=0, columnspan=2, sticky="w")
        if not ex.multi_file:
            mp.configure(state="disabled")

        self.fit_var = tk.StringVar(value="None")
        self.degree_var = tk.StringVar(value="2")
        fb = ttk.LabelFrame(top, text="Line of best fit", padding=6)
        fb.grid(row=0, column=3, sticky="nsew", padx=4)
        fc = ttk.Combobox(fb, textvariable=self.fit_var, values=FIT_KINDS, state="readonly", width=16)
        fc.grid(row=0, column=0, columnspan=2, sticky="ew")
        fc.bind("<<ComboboxSelected>>", lambda _e: self.refresh())
        ttk.Label(fb, text="Polynomial degree:").grid(row=1, column=0, sticky="w")
        sp = ttk.Spinbox(fb, from_=1, to=20, textvariable=self.degree_var, width=4, command=self.refresh)
        sp.grid(row=1, column=1, sticky="w")
        sp.bind("<Return>", self.refresh)

        sb = ttk.LabelFrame(top, text="Samples", padding=6)
        sb.grid(row=0, column=4, sticky="nsew", padx=4)
        self.sample_vars = {}
        for i, s in enumerate(ex.samples):
            v = tk.BooleanVar(value=True)
            self.sample_vars[s.name] = v
            ttk.Checkbutton(sb, text=f"{s.name}  ({len(s.group)} rows)", variable=v, command=self.refresh).grid(
                row=i, column=0, sticky="w")

        bb = ttk.Frame(top)
        bb.grid(row=0, column=5, sticky="ne", padx=4)
        ttk.Button(bb, text="Update plot", command=self.refresh).pack(fill="x", pady=1)
        ttk.Button(bb, text="Export CSV...", command=self.export_csv).pack(fill="x", pady=1)
        ttk.Button(bb, text="<< New extraction", command=app.show_setup).pack(fill="x", pady=1)

        area = ttk.Frame(self.frame)
        area.pack(side="top", fill="both", expand=True)
        self.fig = Figure(figsize=(8.5, 5.5), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=area)
        tb = ttk.Frame(area)
        tb.pack(side="bottom", fill="x")
        self.toolbar = NavigationToolbar2Tk(self.canvas, tb)
        self.canvas.get_tk_widget().pack(side="top", fill="both", expand=True)

        self.eq_text = tk.Text(self.frame, height=5, wrap="word", font="TkFixedFont")
        self.eq_text.pack(side="top", fill="x", padx=6)
        self.eq_text.bind("<Key>", _readonly_key)
        self.status_var = tk.StringVar()
        self.status = ttk.Label(self.frame, textvariable=self.status_var, wraplength=1100, justify="left")
        self.status.pack(side="top", fill="x", padx=6, pady=3)
        self.on_kind(refresh=False)

    def _axis_box(self, parent, title, key, default, column):
        box = ttk.LabelFrame(parent, text=title, padding=6)
        box.grid(row=0, column=column, sticky="nsew", padx=4)
        v = {"col": tk.StringVar(value=default),
             "mean": tk.BooleanVar(value=False),
             "per": tk.BooleanVar(value=bool(self.ex.periodic_guess.get(default) and self.ex.box)),
             "abs": tk.BooleanVar(value=False),
             "log": tk.BooleanVar(value=False)}
        self.vars[key] = v
        combo = ttk.Combobox(box, textvariable=v["col"], values=self.ex.labels, state="readonly", width=34)
        combo.grid(row=0, column=0, columnspan=2, sticky="ew")
        combo.bind("<<ComboboxSelected>>", lambda _e, k=key: self.on_column(k))
        widgets = [combo]
        for i, (name, text) in enumerate([("mean", "Subtract mean"), ("per", "Periodic box"),
                                          ("abs", "Absolute value"), ("log", "Log scale")]):
            cb = ttk.Checkbutton(box, text=text, variable=v[name], command=self.refresh)
            cb.grid(row=1 + i // 2, column=i % 2, sticky="w")
            widgets.append(cb)
        return widgets

    def on_column(self, key):
        col = self.vars[key]["col"].get()
        self.vars[key]["per"].set(bool(self.ex.periodic_guess.get(col) and self.ex.box))
        self.refresh()

    def on_kind(self, refresh=True):
        one_axis = self.kind_var.get() in ONE_AXIS_KINDS
        for w in self.y_widgets:
            w.configure(state="disabled" if one_axis else ("readonly" if w is self.y_widgets[0] else "normal"))
        if refresh:
            self.refresh()

    def gather(self) -> PlotSettings:
        def axis(k):
            v = self.vars[k]
            return AxisSettings(v["col"].get(), bool(v["mean"].get()), bool(v["per"].get()),
                                bool(v["abs"].get()), bool(v["log"].get()))
        try:
            bins = int(self.bins_var.get())
            degree = int(self.degree_var.get())
        except ValueError:
            raise ValueError("Bins and polynomial degree must be whole numbers.") from None
        if not 1 <= bins <= 5000:
            raise ValueError("Bins must be between 1 and 5000.")
        if not 1 <= degree <= 20:
            raise ValueError("Polynomial degree must be between 1 and 20.")
        return PlotSettings(self.kind_var.get(), axis("x"), axis("y"),
                            [n for n, v in self.sample_vars.items() if v.get()], bins,
                            bool(self.density_var.get()), self.fit_var.get(), degree,
                            bool(self.perfile_var.get()))

    def set_status(self, msg, error=False):
        self.status_var.set(msg)
        self.status.configure(foreground="red" if error else "black")

    def set_equations(self, text):
        self.eq_text.delete("1.0", "end")
        self.eq_text.insert("1.0", text)

    def refresh(self, *_):
        try:
            res = render(self.fig, self.ex, self.gather())
            self.canvas.draw()
            self.toolbar.update()
            self.set_equations("\n".join(res.equations))
            self.set_status("  |  ".join(res.notes) if res.notes else "OK")
        except Exception as exc:
            traceback.print_exc()
            self.set_status(f"Error: {exc}", True)

    def export_csv(self):
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if not path:
            return
        try:
            write_samples_csv(path, self.ex)
            self.set_status(f"Saved {path}")
        except Exception as exc:
            traceback.print_exc()
            self.set_status(f"Error: {exc}", True)


class App:
    def __init__(self, root, initial_path: str = ""):
        self.root = root
        root.title("HDF5 explorer")
        root.geometry("1280x860")
        self.plot: Optional[PlotView] = None
        self.setup = SetupView(self, root, initial_path)
        self.show_setup()

    def show_setup(self):
        if self.plot is not None:
            self.plot.frame.destroy()
            self.plot = None
        self.setup.frame.pack(fill="both", expand=True)

    def show_plot(self, ex: Extraction):
        self.setup.frame.pack_forget()
        if self.plot is not None:
            self.plot.frame.destroy()
        self.plot = PlotView(self, self.root, ex)
        self.plot.frame.pack(fill="both", expand=True)
        self.plot.refresh()


# Test (no GUI)
def _make_synthetic(folder: str):
    """Two 'cluster' files whose members straddle the box edge + one empty chunk."""
    rng = np.random.default_rng(1)
    box = 1000.0
    truth = {"r": [], "pos": [], "file": [], "box": box}
    for i, (centre, n) in enumerate([(np.array([5.0, 500.0, 995.0]), 60), (np.array([500.0, 2.0, 300.0]), 40)]):
        with h5py.File(os.path.join(folder, f"groupcat_{i:03d}.hdf5"), "w") as f:
            f.create_group("Header").attrs["BoxSize"] = box
            g = f.create_group("Group")
            g.create_dataset("GroupPos", data=centre[None, :].astype("f4"))
            g.create_dataset("GroupVel", data=rng.normal(0, 200, (1, 3)).astype("f4"))
            s = f.create_group("Subhalo")
            pos = np.mod(centre + rng.normal(0, 30, (n, 3)), box).astype("f4")
            phot = rng.uniform(-24, -17, (n, 8)).astype("f4")
            phot[-5:] = 0.0                                   # TNG: star-less subhalos have exactly 0
            s.create_dataset("SubhaloPos", data=pos)
            s.create_dataset("SubhaloVel", data=rng.normal(0, 300, (n, 3)).astype("f4"))
            s.create_dataset("SubhaloStellarPhotometrics", data=phot)
            s.create_dataset("SubhaloMass", data=rng.lognormal(0, 1, n).astype("f4"))
            truth["r"].append(phot[:, 5])
            truth["pos"].append(pos)
            truth["file"].append(np.full(n, i))
    with h5py.File(os.path.join(folder, "groupcat_002.hdf5"), "w") as f:     # empty chunk: header only
        f.create_group("Header").attrs["BoxSize"] = box
    return {k: (np.concatenate(v) if isinstance(v, list) else v) for k, v in truth.items()}


def selftest() -> int:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    failures: List[str] = []

    def check(cond, msg):
        print(("PASS  " if cond else "FAIL  ") + msg)
        if not cond:
            failures.append(msg)

    # parsing 
    check(parse_counts("(1, 10, -100)") == [1, 10, -100], "parse_counts tuple")
    check(parse_counts("5") == [5] and parse_counts("[3 -4]") == [3, -4], "parse_counts plain / list")
    for bad in ("", "0", "1.5", "abc", "(1, 0)"):
        try:
            parse_counts(bad)
            check(False, f"parse_counts rejects {bad!r}")
        except ValueError:
            check(True, f"parse_counts rejects {bad!r}")

    # selection with NaN / ranges 
    key = np.array([3.0, np.nan, 1.0, 2.0, 99.0, 0.0])
    fi = np.zeros(6, int)
    sel = select_samples(key, fi, [2, -2], descending=False, vmax=50)
    check(list(key[sel[2]]) == [0.0, 1.0] and list(key[sel[-2]]) == [2.0, 3.0],
          "select_samples: NaN dropped, vmax respected, top/bottom ascending")
    sel = select_samples(key, fi, [2, -2], descending=True, vmax=50)
    check(list(key[sel[2]]) == [3.0, 2.0] and list(key[sel[-2]]) == [1.0, 0.0],
          "select_samples: descending order")

    # HDF5 round trip 
    with tempfile.TemporaryDirectory() as folder:
        truth = _make_synthetic(folder)
        files = list_h5_files(folder)
        check(len(files) == 3, "three chunk files found (natural order)")
        infos, box = scan_files(files)
        check(box == 1000.0, "box size read from Header/BoxSize")
        tables = {i.table for i in infos.values()}
        check(tables == {"Group", "Subhalo"}, f"tables found: {sorted(tables)}")
        check(infos["Subhalo/SubhaloPos"].rows == 100 and infos["Subhalo/SubhaloPos"].tail == (3,),
              "rows summed over chunks, empty chunk tolerated")
        check("Header" not in {i.name for i in infos.values()}, "only datasets (leaves) are listed")
        labels = [c.label for c in expand_columns(infos["Subhalo/SubhaloStellarPhotometrics"])]
        check("SubhaloStellarPhotometrics[r]" in labels and len(labels) == 8, "photometric band labels")
        pcol = expand_columns(infos["Subhalo/SubhaloPos"])
        check(all(c.periodic_guess for c in pcol) and not expand_columns(infos["Subhalo/SubhaloVel"])[0].periodic_guess,
              "periodic auto-detect (Pos yes, Vel no)")

        cols = expand_columns(infos["Subhalo/SubhaloPos"]) + expand_columns(infos["Subhalo/SubhaloMass"])
        rcol = next(c for c in expand_columns(infos["Subhalo/SubhaloStellarPhotometrics"]) if c.label.endswith("[r]"))

        # pooled selection vs brute force (zeros excluded by vmax=-1)
        ex = extract(files, cols, rcol, [1, 10, -5], vmax=-1.0, box=box, description="test")
        r_valid = np.sort(truth["r"][truth["r"] < -1.0])
        rr = ex.samples
        # the sort column is not in `cols`, so verify through the x-coordinate of the same rows:
        order = np.argsort(truth["r"], kind="stable")
        order = order[truth["r"][order] < -1.0]
        check(len(rr[0].group) == 1 and len(rr[1].group) == 10 and len(rr[2].group) == 5, "sample sizes 1/10/5")
        check(np.allclose(rr[1].data["SubhaloPos[x]"], truth["pos"][order[:10], 0]), "top 10 = 10 brightest (lowest) valid rows")
        check(np.allclose(rr[2].data["SubhaloPos[x]"], truth["pos"][order[-5:], 0]), "bottom 5 = last 5 valid rows")
        check(float(truth["r"][order[-1]]) < -1.0 and len(r_valid) == 90, "zeros excluded from the valid range")

        ex_d = extract(files, cols, rcol, [3], descending=True, vmax=-1.0, box=box)
        check(np.allclose(ex_d.samples[0].data["SubhaloPos[x]"], truth["pos"][order[::-1][:3], 0]), "descending top 3")

        # per-file selection
        ex_f = extract(files, cols, rcol, [3], per_file=True, vmax=-1.0, box=box)
        check(list(np.bincount(ex_f.samples[0].group)) == [3, 3] and ex_f.multi_file and FILE_COL in ex_f.labels,
              "per-file selection gives 3 rows per file")
        for fno in (0, 1):
            m = truth["file"] == fno
            idx = np.flatnonzero(m)
            o = idx[np.argsort(truth["r"][idx], kind="stable")]
            o = o[truth["r"][o] < -1.0][:3]
            got = ex_f.samples[0].data["SubhaloPos[x]"][ex_f.samples[0].group == fno]
            check(np.allclose(got, truth["pos"][o, 0]), f"per-file top 3 correct in file {fno}")

        # periodic box 
        allrows = extract(files, cols, rcol, [10 ** 6], vmax=-1.0, box=box).samples[0]
        xs = allrows.data["SubhaloPos[x]"]
        grp = allrows.group
        check(np.ptp(xs[grp == 0]) > 800, "test data really straddles the box edge (raw span > 800)")
        ax_ = AxisSettings("SubhaloPos[x]", subtract_mean=True, periodic=True)
        v, notes = transform_axis(xs, grp, ax_, box, per_group=True)
        check(all(abs(v[grp == g].mean()) < 15 for g in (0, 1)) and np.abs(v).max() < 200,
              "circular mean subtraction centres each cluster across the 0/1000 boundary")
        naive, _ = transform_axis(xs, grp, AxisSettings("x", subtract_mean=True), box, per_group=True)
        check(np.ptp(naive[grp == 0]) > 800, "naive mean subtraction would be wrong here (confirms why wrapping matters)")
        mu, R = circular_mean(np.array([995.0, 998.0, 3.0, 6.0, 1.0]), 1000.0)
        check(abs(mu - 0.6) < 0.3 and R > 0.99, "circular_mean of values straddling the edge")
        check(np.allclose(wrap_delta(np.array([600.0, -600.0, 499.0]), 1000.0), [-400.0, 400.0, 499.0]),
              "wrap_delta minimum image")
        try:
            transform_axis(xs, grp, ax_, None)
            check(False, "periodic without box size is rejected")
        except ValueError:
            check(True, "periodic without box size is rejected")

        # CSV 
        out = os.path.join(folder, "out.csv")
        write_samples_csv(out, ex)
        with open(out) as fh:
            nlines = sum(1 for _ in fh)
        check(nlines == 1 + 1 + 10 + 5, "CSV export row count")

        # rendering of every plot type / fit 
        base = extract(files, cols, rcol, [1, 10, -50], vmax=-1.0, box=box, description="render test")
        names = [s.name for s in base.samples]
        ok_all = True
        for kind in PLOT_KINDS:
            for fit in FIT_KINDS:
                for logx in (False, True):
                    fig = Figure(figsize=(6, 4))
                    st = PlotSettings(kind, AxisSettings("SubhaloPos[x]", True, True, False, False),
                                      AxisSettings("SubhaloMass", False, False, False, logx), names, 20, False, fit, 3, True)
                    try:
                        render(fig, base, st)
                        FigureCanvasAgg(fig).draw()
                    except Exception as exc:                          # noqa: BLE001
                        ok_all = False
                        print(f"   render failed: {kind} / {fit} / logy={logx}: {exc!r}")
        check(ok_all, "all plot types x fit types render without error")

    # fits 
    rng = np.random.default_rng(0)
    x = np.linspace(0.5, 10, 200)

    def noisy(y, rel=0.01):
        return y + rng.normal(0, rel * np.std(y), y.size)

    f = fit_polynomial(x, noisy(2 * x ** 2 - 3 * x + 1, 0.001), 2)
    check(np.allclose(f.params, [1, -3, 2], atol=0.05) and f.r2 > 0.9999, f"polynomial coefficients recovered: {f.equation}")
    f = fit_logarithmic(x, noisy(3 + 2 * np.log(x)))
    check(abs(f.params[0] - 3) < 0.05 and abs(f.params[1] - 2) < 0.05, f"log fit: {f.equation}")
    f = fit_exponential(x, 2 * np.exp(0.3 * x) * (1 + rng.normal(0, 0.01, x.size)))
    check(abs(f.params[0] - 2) < 0.1 and abs(f.params[1] - 0.3) < 0.01, f"exp fit: {f.equation}")
    f = fit_power(x, 2 * x ** 1.5 * (1 + rng.normal(0, 0.01, x.size)))
    check(abs(f.params[0] - 2) < 0.1 and abs(f.params[1] - 1.5) < 0.02, f"power fit: {f.equation}")
    check(fit_optimal(x, noisy(2 * x ** 2 - 3 * x + 1, 0.01)).kind.endswith("degree 2)"), "optimal picks the quadratic")
    check(fit_optimal(x, noisy(5 * x + 2, 0.02)).kind.endswith("degree 1)"), "optimal picks the line")
    check("Logarithmic" in fit_optimal(x, noisy(3 + 2 * np.log(x), 0.01)).kind, "optimal picks log")
    check("Power" in fit_optimal(x, 2 * x ** 1.5 * (1 + rng.normal(0, 0.005, x.size))).kind
          or "Polynomial" in fit_optimal(x, 2 * x ** 1.5 * (1 + rng.normal(0, 0.005, x.size))).kind,
          "optimal on power-law data returns a sensible family")
    fx, notes = run_fit("Logarithmic", np.array([-1.0, 1, 2, 3, 4]), np.array([0.0, 1, 2, 3, 4]), 2)
    check(fx is not None and notes, "domain-violating points are excluded and reported")
    try:
        fit_polynomial(np.array([1.0, 1.0, 1.0]), np.array([1.0, 2.0, 3.0]), 1)
        check(False, "degenerate x is rejected")
    except ValueError:
        check(True, "degenerate x is rejected")
    check(_poly_text([1.0, -3.0, 2.0]) == "2 x^2 - 3 x + 1", "polynomial text formatting")

    print("\nAll self-tests passed." if not failures else f"\n{len(failures)} self-test(s) FAILED.")
    return 0 if not failures else 1

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Interactive HDF5 extractor / plotter")
    ap.add_argument("path", nargs="?", default="", help="HDF5 file or folder of chunk files")
    ap.add_argument("--selftest", action="store_true", help="run the numerical self-test (no window)")
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest()
    if not HAVE_TK:
        print("Tkinter (or matplotlib's TkAgg backend) is not available.\n"
              "  Debian/Ubuntu: sudo apt install python3-tk      macOS (brew): brew install python-tk", file=sys.stderr)
        return 1
    root = tk.Tk()
    App(root, args.path)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
