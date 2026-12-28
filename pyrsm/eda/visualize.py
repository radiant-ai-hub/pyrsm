"""Create plots using plotnine."""

import polars as pl

from pyrsm.plot_smooth import loess
from pyrsm.plot_style import ALPHA, FILL, LINE, REF, theme_pyrsm
from pyrsm.plot_utils import compose_plots
from pyrsm.utils import complete_rows

# Geom configurations: required aesthetics and defaults
GEOM_CONFIG = {
    "dist": {
        "required": ["x"],
        "defaults": {"bins": 30, "fill": FILL, "alpha": ALPHA},
    },
    "hist": {  # Alias for dist (numeric)
        "required": ["x"],
        "defaults": {"bins": 30, "fill": FILL, "alpha": ALPHA},
    },
    "density": {
        "required": ["x"],
        "defaults": {"fill": FILL, "alpha": ALPHA},
    },
    "scatter": {
        "required": ["x", "y"],
        "defaults": {"alpha": ALPHA, "size": 2, "nobs": 1000},
    },
    "bar": {
        "required": ["x"],
        "defaults": {"fill": FILL, "alpha": ALPHA},
    },
    "line": {
        "required": ["x", "y"],
        "defaults": {"size": 1},
    },
    "box": {
        "required": ["x", "y"],
        "defaults": {"fill": FILL, "alpha": ALPHA},
    },
    "violin": {
        "required": ["x", "y"],
        "defaults": {"fill": FILL, "alpha": ALPHA},
    },
}


def _is_categorical(df: pl.DataFrame, col: str) -> bool:
    """Check if column is categorical (string/enum or low-cardinality int)."""
    dtype = df.schema.get(col)
    if dtype in (pl.Utf8, pl.String, pl.Categorical, pl.Enum):
        return True
    if dtype in (pl.Int8, pl.Int16, pl.Int32, pl.Int64):
        # Treat integers with few unique values as categorical
        n_unique = df.select(pl.col(col).n_unique()).item()
        return n_unique <= 20
    return False


def _as_list(value, name: str) -> list[str]:
    """Normalize a string-or-sequence argument to a list of strings."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    try:
        values = list(value)
    except TypeError as err:
        raise TypeError(f"{name} must be a string or a sequence of strings") from err
    if not all(isinstance(v, str) for v in values):
        raise TypeError(f"{name} must be a string or a sequence of strings")
    return values


#: Geoms where a group reads best as a filled area rather than a line colour.
#: ``_apply_combine`` maps the variable name to ``fill`` for these and to
#: ``color`` for the rest, instead of setting both the way radiant-for-r does --
#: mapping an aesthetic a geom does not use just adds a stray legend.
_COMBINE_FILL_GEOMS = frozenset({"dist", "hist", "density", "bar", "box", "violin"})


def _unique_name(base: str, taken) -> str:
    """A column name derived from *base* that does not collide with *taken*."""
    taken = set(taken)
    if base not in taken:
        return base
    i = 1
    while f"{base}_{i}" in taken:
        i += 1
    return f"{base}_{i}"


def _apply_combine(
    df: pl.DataFrame,
    combine: str,
    x_vars: list[str],
    y_vars: list[str],
    geom: str | None,
    color: str | None,
    fill: str | None,
    facet: str | None,
    facet_row: str | None,
    facet_col: str | None,
):
    """Reshape so several variables share one panel, keyed by an aesthetic.

    Without ``combine`` a list of variables produces a *grid* of plots. With it
    the variables are pivoted into a single long column and the variable name
    becomes a colour/fill aesthetic, so they overlay in one panel: three
    densities on shared axes, or one line per measure against a common x.

    Every rule below is enforced by raising, where radiant-for-r returned an
    error *string* that the caller had to remember to check -- a silent
    "plot" that is really a message.

    Returns
    -------
    tuple
        ``(df, x_vars, y_vars, color, fill)`` with the reshaped frame and the
        aesthetics rewired to the new columns.
    """
    if combine not in ("x", "y"):
        raise ValueError(f"combine must be 'x' or 'y', got {combine!r}")

    targets = x_vars if combine == "x" else y_vars
    other = y_vars if combine == "x" else x_vars

    if len(targets) < 2:
        raise ValueError(
            f"combine={combine!r} needs at least two {combine} variables to "
            f"combine, got {len(targets)}"
        )

    missing = [v for v in targets if v not in df.columns]
    if missing:
        raise ValueError(f"unknown {combine} variable(s): {', '.join(missing)}")

    # Values from every combined variable land in one column, so they have to
    # share a scale. Mixed or non-numeric input would either fail inside polars
    # with an opaque cast error or silently coerce.
    non_numeric = [v for v in targets if not df.schema[v].is_numeric()]
    if non_numeric:
        raise ValueError(
            f"combine={combine!r} requires numeric variables; these are not: "
            f"{', '.join(non_numeric)}"
        )

    overlap = [v for v in targets if v in other]
    if overlap:
        raise ValueError(
            f"cannot combine {combine} variables that are also used on the "
            f"other axis: {', '.join(overlap)}"
        )

    facet_vars = [f for f in (facet, facet_row, facet_col) if f]
    clash = [v for v in targets if v in facet_vars]
    if clash:
        raise ValueError(
            f"cannot combine {combine} variables that are also facet "
            f"variables: {', '.join(clash)}"
        )

    # combine claims colour/fill for the variable name. A literal (the
    # LINE default) is simply superseded; an explicit *column* is a real
    # conflict and silently dropping it would be worse than saying so.
    for name, value in (("color", color), ("fill", fill)):
        if value and value in df.columns:
            raise ValueError(
                f"combine={combine!r} maps the variable name to the "
                f"colour/fill aesthetic, so {name}={value!r} cannot also be "
                f"mapped; drop {name}= or drop combine="
            )

    var_col = _unique_name("variable", df.columns)
    val_col = _unique_name("value", df.columns)

    long = df.unpivot(
        index=[c for c in df.columns if c not in targets],
        on=targets,
        variable_name=var_col,
        value_name=val_col,
    )
    # Enum, not plain strings, so legend and stacking order follow the order the
    # caller listed the variables in rather than alphabetical order.
    long = long.with_columns(pl.col(var_col).cast(pl.Enum(targets)))

    if combine == "x":
        x_vars = [val_col]
    else:
        y_vars = [val_col]

    resolved = geom or ("scatter" if y_vars else "dist")
    if resolved in _COMBINE_FILL_GEOMS:
        fill = var_col
        color = None
    else:
        color = var_col

    return long, x_vars, y_vars, color, fill


def visualize(
    df: pl.DataFrame | pl.LazyFrame | dict,
    x: str | list[str] | tuple[str, ...],
    y: str | list[str] | tuple[str, ...] | None = None,
    geom: str | None = None,
    color: str | None = LINE,
    fill: str | None = None,
    shape: str | None = None,
    group: str | None = None,
    linetype: str | None = None,
    bins: int | None = None,
    alpha: float | None = None,
    size: int | float | None = None,
    position: str | None = None,
    smooth: str | None = None,
    jitter: bool = False,
    facet: str | None = None,
    facet_row: str | None = None,
    facet_col: str | None = None,
    title: str | None = None,
    nobs: int = 1000,
    agg: str | None = None,
    ncol: int = 2,
    ret: str = "compose",
    combine: str | None = None,
    data_filter: str = "",
    sort: str = "",
    slice: str = "",  # noqa: A002 - the argument name every class publishes
):
    """
    Create one or more plots using plotnine.

    Parameters
    ----------
    df : pl.DataFrame | pl.LazyFrame
        Polars DataFrame or LazyFrame.
    x : str | list[str] | tuple[str, ...]
        Column name(s) for x-axis. Multiple values create one plot per x
        variable, or one plot per x/y pair when ``y`` is also multiple.
    y : str | list[str] | tuple[str, ...] | None
        Column name(s) for y-axis (required for scatter, line, box, violin).
    geom : str | None
        Plot type: dist, hist, density, scatter, bar, line, box, violin. Default:
        scatter if ``y`` provided, dist otherwise.
    color : str | None
        Column name for color aesthetic or literal color.
    fill : str | None
        Column name for fill aesthetic or literal color.
    shape : str | None
        Column name for shape aesthetic.
    group : str | None
        Column name for grouping.
    linetype : str | None
        Column name for linetype aesthetic.
    bins : int | None
        Number of bins for histogram (default: 30).
    alpha : float | None
        Transparency (0-1).
    size : int | float | None
        Point/line size.
    position : str | None
        Bar position: ``"stack"`` or ``"dodge"``.
    smooth : str | None
        Add smooth line to scatter: ``"lm"``, ``"loess"``, or ``"true"``.
    jitter : bool
        Add jitter to scatter plot points.
    facet : str | None
        Column for facet_wrap.
    facet_row : str | None
        Row faceting variable (for facet_grid).
    facet_col : str | None
        Column faceting variable (for facet_grid).
    title : str | None
        Plot title.
    nobs : int
        Max observations for scatter plots (default: 1000, -1 for all).
    agg : str | None
        Aggregation function for bar/scatter plots with categorical x: mean,
        median, sum, min, max. For bar plots, aggregates y by x. For scatter
        plots with categorical x, adds a line showing the aggregated value per
        category.
    ncol : int
        Number of columns in the composed plot grid when multiple plots are
        generated.
    ret : str
        Return mode for multiple plots: ``"compose"`` (default) returns a
        plotnine composition; ``"list"`` returns the individual ggplot objects.
    combine : str | None
        Overlay several variables in a *single* panel instead of producing a
        grid of separate plots. ``"x"`` combines the ``x`` variables, ``"y"``
        the ``y`` variables; the variable name becomes a colour (or fill)
        aesthetic. The combined variables must be numeric and must not appear
        on the other axis or as a facet variable, and ``color``/``fill`` cannot
        also be mapped to a column. ``None`` (default) keeps the grid
        behaviour.
    data_filter : str
        Rows to keep, as a Python expression (e.g., ``"price > 1000"``),
        applied before anything is computed. Then ``sort`` (e.g., ``"-price"``)
        and ``slice`` (e.g., ``"1:100"``), in that order, as in the model and
        basics classes.
    sort : str
        Columns to sort by, comma separated; a leading ``-`` sorts descending.
    slice : str
        Rows to keep after filtering and sorting (e.g., ``"1:100"``).

    Returns
    -------
    plotnine.ggplot, plotnine composition, or list
        A single ggplot object, a composed plot grid, or a list of ggplot
        objects if ``ret="list"``.

    Raises
    ------
    ValueError
        If ``geom`` or ``agg`` is unknown, or required aesthetics are missing.

    Examples
    --------
    >>> import polars as pl
    >>> import pyrsm as rsm
    >>> df = pl.DataFrame({"x": [1, 2, 3], "y": [1, 4, 9]})
    >>> p = rsm.eda.visualize(df, x="x", y="y")
    >>> type(p).__name__
    'ggplot'
    """
    from pyrsm.utils import named_data

    # ``{name: frame}`` names the dataset, as in the model and basics classes.
    _, df = named_data(df)

    if ret not in ("compose", "list"):
        raise ValueError("ret must be 'compose' or 'list'")
    if ncol < 1:
        raise ValueError("ncol must be >= 1")

    if isinstance(df, pl.LazyFrame):
        df = df.collect(engine="in-memory")
    if data_filter or sort or slice:
        from pyrsm.data_scope import apply_scope

        if isinstance(df, pl.LazyFrame):
            df = df.collect(engine="in-memory")
        df = apply_scope(df, data_filter, sort, slice)

    x_vars = _as_list(x, "x")
    y_vars = _as_list(y, "y")
    if not x_vars:
        raise ValueError("x is required")

    if combine is not None:
        df, x_vars, y_vars, color, fill = _apply_combine(
            df,
            combine,
            x_vars,
            y_vars,
            geom,
            color,
            fill,
            facet,
            facet_row,
            facet_col,
        )

    plot_list = []
    for x_var in x_vars:
        for y_var in y_vars or [None]:
            plot_list.append(
                _visualize_one(
                    df,
                    x=x_var,
                    y=y_var,
                    geom=geom,
                    color=color,
                    fill=fill,
                    shape=shape,
                    group=group,
                    linetype=linetype,
                    bins=bins,
                    alpha=alpha,
                    size=size,
                    position=position,
                    smooth=smooth,
                    jitter=jitter,
                    facet=facet,
                    facet_row=facet_row,
                    facet_col=facet_col,
                    title=title,
                    nobs=nobs,
                    agg=agg,
                )
            )

    if ret == "list":
        return plot_list

    return compose_plots(plot_list, ncol=ncol)


def _visualize_one(
    df: pl.DataFrame,
    x: str,
    y: str | None = None,
    geom: str | None = None,
    color: str | None = LINE,
    fill: str | None = None,
    shape: str | None = None,
    group: str | None = None,
    linetype: str | None = None,
    bins: int | None = None,
    alpha: float | None = None,
    size: int | float | None = None,
    position: str | None = None,
    smooth: str | None = None,
    jitter: bool = False,
    facet: str | None = None,
    facet_row: str | None = None,
    facet_col: str | None = None,
    title: str | None = None,
    nobs: int = 1000,
    agg: str | None = None,
):
    """Create a single plotnine plot."""
    from plotnine import (
        aes,
        facet_grid,
        facet_wrap,
        geom_bar,
        geom_boxplot,
        geom_density,
        geom_histogram,
        geom_jitter,
        geom_line,
        geom_point,
        geom_smooth,
        geom_violin,
        ggplot,
        labs,
        stat_summary,
    )

    # Aggregation function mapping using lambdas with Polars
    AGG_FUNCS = {
        "mean": lambda x: x.mean(),
        "median": lambda x: pl.Series(x).median(),
        "sum": lambda x: pl.Series(x).sum(),
        "min": lambda x: pl.Series(x).min(),
        "max": lambda x: pl.Series(x).max(),
    }
    AGG_EXPRS = {
        "mean": lambda col: pl.col(col).mean(),
        "median": lambda col: pl.col(col).median(),
        "sum": lambda col: pl.col(col).sum(),
        "min": lambda col: pl.col(col).min(),
        "max": lambda col: pl.col(col).max(),
    }

    # Validate agg argument
    if agg is not None and agg not in AGG_FUNCS:
        available = ", ".join(sorted(AGG_FUNCS.keys()))
        raise ValueError(f"Unknown agg: {agg}. Available: {available}")

    # Convert LazyFrame to DataFrame
    if isinstance(df, pl.LazyFrame):
        df = df.collect(engine="in-memory")

    # Determine geom type
    if geom is None:
        geom = "scatter" if y else "dist"

    if geom not in GEOM_CONFIG:
        available = ", ".join(sorted(GEOM_CONFIG.keys()))
        raise ValueError(f"Unknown geom: {geom}. Available: {available}")

    # Validate required aesthetics
    config = GEOM_CONFIG[geom]
    if "x" in config["required"] and not x:
        raise ValueError(f"x is required for geom={geom}")
    if "y" in config["required"] and not y:
        raise ValueError(f"y is required for geom={geom}")

    # Build aesthetics dict (column mappings only)
    aes_kwargs = {"x": x}
    if y:
        aes_kwargs["y"] = y

    # Add color/fill if they're column names
    if color and color in df.columns:
        aes_kwargs["color"] = color
    if fill and fill in df.columns:
        aes_kwargs["fill"] = fill
    if shape and shape in df.columns:
        aes_kwargs["shape"] = shape
    if group and group in df.columns:
        aes_kwargs["group"] = group
    if linetype and linetype in df.columns:
        aes_kwargs["linetype"] = linetype

    # Build geom kwargs (non-aesthetic params)
    geom_kwargs = {}

    # Apply defaults then overrides. A default colour or fill is a fixed
    # parameter, and plotnine lets a fixed parameter beat a mapping -- so the
    # slateblue default silently erased every mapped fill (``fill="sex"``, and
    # every combined plot, which maps the variable name to fill). Skip the
    # default for an aesthetic that is mapped to a column.
    for key, default in config["defaults"].items():
        if key in ("fill", "color") and key in aes_kwargs:
            continue
        geom_kwargs[key] = default

    if bins is not None:
        geom_kwargs["bins"] = bins
    if alpha is not None:
        geom_kwargs["alpha"] = alpha
    if size is not None:
        geom_kwargs["size"] = size

    # Handle literal colors (not column names)
    if color and color not in df.columns:
        geom_kwargs["color"] = color
    if fill and fill not in df.columns:
        geom_kwargs["fill"] = fill

    # A point needs x and y: drop rows missing either before sampling, so a
    # sample of nobs rows draws nobs points and the axes span the points drawn
    if geom == "scatter" and y:
        df = df.filter(complete_rows(df, [x, y]))

    # Sample data for scatter plots if needed
    nobs_caption = None
    if geom == "scatter" and nobs != -1 and len(df) > nobs:
        df = df.sample(n=nobs, seed=1234)
        nobs_caption = f"nobs={nobs} used"

    # Build base plot
    p = ggplot(df, aes(**aes_kwargs))

    # Add geom layer
    if geom in ("dist", "hist"):
        if _is_categorical(df, x):
            # Categorical: use bar chart
            bar_kwargs = {k: v for k, v in geom_kwargs.items() if k != "bins"}
            p = p + geom_bar(**bar_kwargs)
        else:
            # Numeric: use histogram
            hist_bins = geom_kwargs.pop("bins", 30)
            # Groups (a mapped fill, e.g. combined variables) overlap rather
            # than stack: stacked histograms hide each group's own shape.
            hist_pos = position or ("identity" if "fill" in aes_kwargs else "stack")
            p = p + geom_histogram(bins=hist_bins, position=hist_pos, **geom_kwargs)

    elif geom == "density":
        p = p + geom_density(**geom_kwargs)

    elif geom == "scatter":
        scatter_kwargs = {k: v for k, v in geom_kwargs.items() if k != "nobs"}
        if jitter:
            p = p + geom_jitter(width=0.2, height=0, **scatter_kwargs)
        else:
            p = p + geom_point(**scatter_kwargs)

        # Add smooth line if requested
        if smooth:
            # one fitted line in the reference colour; mapped colours keep a
            # fitted line per group
            smooth_kw = {} if "color" in aes_kwargs else {"color": REF}
            if smooth == "lm":
                p = p + geom_smooth(method="lm", se=True, alpha=0.2, **smooth_kw)
            elif smooth == "loess":
                p = p + geom_smooth(method=loess, se=True, alpha=0.2, **smooth_kw)
            elif smooth in ("true", "True", True):
                # plotnine's "auto": loess below 1,000 rows
                auto = loess if len(df) < 1000 else "auto"
                p = p + geom_smooth(method=auto, se=True, alpha=0.2, **smooth_kw)

        # Add aggregation line for categorical x
        if agg and _is_categorical(df, x):
            agg_func = AGG_FUNCS[agg]
            p = p + stat_summary(
                fun_y=agg_func,
                fun_ymin=agg_func,
                fun_ymax=agg_func,
                geom="crossbar",
                color=REF,
                linetype="solid",
                size=0.8,
                fatten=0,
            )

    elif geom == "bar":
        pos = position or "stack"
        bar_kwargs = {k: v for k, v in geom_kwargs.items() if k != "position"}
        if y:
            # Aggregate before plotting so duplicate x values become one bar
            # segment per group instead of many stacked row-level rectangles.
            agg_name = agg or "mean"
            group_cols = [x]
            for col in (fill, color, group, facet, facet_row, facet_col):
                if col and col in df.columns and col not in group_cols:
                    group_cols.append(col)
            plot_df = df.group_by(group_cols, maintain_order=True).agg(
                AGG_EXPRS[agg_name](y).alias(y)
            )
            p = ggplot(plot_df, aes(**aes_kwargs))
            p = p + geom_bar(stat="identity", position=pos, **bar_kwargs)
        else:
            p = p + geom_bar(stat="count", position=pos, **bar_kwargs)

    elif geom == "line":
        # For line plots, group by color if specified
        if "color" in aes_kwargs and "group" not in aes_kwargs:
            aes_kwargs["group"] = aes_kwargs["color"]
            p = ggplot(df, aes(**aes_kwargs))
        line_size = geom_kwargs.pop("size", 1)
        line_kwargs = {k: v for k, v in geom_kwargs.items() if k != "fill"}
        p = p + geom_line(size=line_size, **line_kwargs)

    elif geom == "box":
        p = p + geom_boxplot(**geom_kwargs)

    elif geom == "violin":
        p = p + geom_violin(**geom_kwargs)

    # Add faceting
    if facet:
        p = p + facet_wrap(f"~{facet}")
    elif facet_row or facet_col:
        row = facet_row or "."
        col = facet_col or "."
        p = p + facet_grid(f"{row}~{col}")

    # Add labels and theme
    x_lab = x
    y_lab = y or ""
    if geom in ("dist", "hist", "bar") and not y:
        y_lab = "Count"
    if geom == "density" and not y:
        y_lab = "Density"
    if y and geom == "bar":
        y_lab = f"{(agg or 'mean').capitalize()} of {y}"

    p = p + labs(x=x_lab, y=y_lab, title=title or "", caption=nobs_caption) + theme_pyrsm()

    return p
