"""Shared display utilities for basics module output formatting."""

from collections.abc import Callable

import polars as pl


def is_notebook() -> bool:
    """Detect if running in a Jupyter/IPython notebook environment."""
    try:
        from IPython import get_ipython

        ipy = get_ipython()
        if ipy is not None and "IPKernelApp" in ipy.config:
            return True
    except (ImportError, AttributeError):
        pass
    return False


def show_report(model, report, **summary_kwargs) -> None:
    """``summary(plain=False)`` in a notebook: the formatted report Radiant shows
    (:mod:`pyrsm.report`), with the plain summary as its text form."""
    from pyrsm.report import capture, display

    display(report, text=capture(model.summary, plain=True, **summary_kwargs))


def show_text_report(model, kind, **summary_kwargs) -> None:
    """``summary(plain=False)`` in a notebook for a tool whose Radiant report is
    built from its printed summary: ``kind`` names the report
    (:func:`pyrsm.report.text_report`: the header lines and boxed tables), or is
    a function of the printed text that builds it."""
    from pyrsm.report import capture, display, text_report

    text = capture(model.summary, plain=True, **summary_kwargs)
    display(kind(text) if callable(kind) else text_report(kind, text), text=text)


def has_great_tables() -> bool:
    """Styled tables need great_tables (``pip install pyrsm[tables]``); without
    it ``plain=False`` prints the plain text tables instead of failing."""
    import importlib.util

    return importlib.util.find_spec("great_tables") is not None


def format_pval(p: float, dec: int = 3) -> str:
    """Format p-value for display.

    Every p-value below 0.001 is shown as ``"< .001"``; larger values are
    rounded to ``dec`` decimals. Use this (or :func:`format_pval_expr` /
    :func:`format_pvals`) for all p-value output so the display is consistent.
    """
    if p is None:
        return ""
    if p < 0.001:
        return "< .001"
    return str(round(p, dec))


def format_pvals(pvals, dec: int = 3) -> list[str]:
    """Vectorized :func:`format_pval` for any iterable of p-values."""
    return [format_pval(p, dec) for p in pvals]


def format_pval_expr(col: str | pl.Expr = "p.value", dec: int = 3) -> pl.Expr:
    """Polars expression with exactly the behaviour of :func:`format_pval`.

    Returns a string column named after ``col`` (when ``col`` is a name), with
    ``"< .001"`` for p-values below 0.001 and the value rounded to ``dec``
    decimals otherwise (Python ``round``, so the result is identical to
    :func:`format_pval`). Nulls are shown as an empty string.
    """
    expr = pl.col(col) if isinstance(col, str) else col
    out = expr.map_batches(
        lambda s: pl.Series(s.name, format_pvals(s.to_list(), dec), dtype=pl.Utf8),
        return_dtype=pl.Utf8,
    )
    return out.alias(col) if isinstance(col, str) else out


def _r_non_finite(table: pl.DataFrame) -> pl.DataFrame:
    """Print infinite and missing-number cells as R does: Inf, -Inf, NaN.

    Polars prints ``inf``; a one-sided interval ends at infinity and
    radiant.basics shows it as ``Inf``.
    """
    exprs = []
    for name, dtype in table.schema.items():
        if not dtype.is_float():
            continue
        col = pl.col(name)
        if not table.select((col.is_infinite() | col.is_nan()).any()).item():
            continue
        exprs.append(
            pl.when(col.is_nan())
            .then(pl.lit("NaN"))
            .when(col == float("inf"))
            .then(pl.lit("Inf"))
            .when(col == float("-inf"))
            .then(pl.lit("-Inf"))
            .otherwise(col.cast(pl.Utf8))
            .alias(name)
        )
    return table.with_columns(exprs) if exprs else table


def print_plain_tables(*tables: pl.DataFrame, max_rows: int = -1) -> None:
    """Print polars DataFrames with consistent plain-text formatting."""
    with pl.Config(
        tbl_rows=max_rows,
        tbl_cols=-1,
        fmt_str_lengths=100,
        tbl_width_chars=200,
        tbl_hide_dataframe_shape=True,
        tbl_hide_column_data_types=True,
        tbl_hide_dtype_separator=True,
    ):
        for i, table in enumerate(tables):
            print(_r_non_finite(table))
            if i < len(tables) - 1:
                print()


def print_sig_codes() -> None:
    """Print significance codes footer."""
    print("\nSignif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1")


class SummaryDisplay:
    """
    Unified summary display handler for basics modules.

    Provides dual-mode output: styled tables in notebooks via great_tables,
    plain text tables in terminals via polars Config.

    Parameters
    ----------
    header_func : callable
        Function that prints the summary header (metadata block).
    plain_func : callable
        Function that prints plain text tables. Signature: (extra, dec) -> None
    styled_func : callable, optional
        Function that displays styled tables. Signature: (extra, dec) -> None
        If None, plain_func is used in all environments.
    """

    def __init__(
        self,
        header_func: Callable[[], None],
        plain_func: Callable[[bool, int], None],
        styled_func: Callable[[bool, int], None] | None = None,
    ):
        self.header_func = header_func
        self.plain_func = plain_func
        self.styled_func = styled_func

    def display(self, extra: bool = False, dec: int = 3, plain: bool = True) -> None:
        """Display summary with environment-appropriate formatting.

        Parameters
        ----------
        extra : bool
            Whether to include additional columns in the output.
        dec : int
            Number of decimal places to display.
        plain : bool
            If True (default), print plain text output. If False and running
            in a Jupyter notebook, use styled table output.
        """
        self.header_func()

        if not plain and is_notebook() and self.styled_func is not None and has_great_tables():
            self.styled_func(extra, dec)
        else:
            self.plain_func(extra, dec)

        print_sig_codes()


def style_table(
    df: pl.DataFrame,
    title: str = "",
    subtitle: str = "",
    number_cols: list[str] | None = None,
    integer_cols: list[str] | None = None,
    dec: int = 3,
):
    """
    Apply great_tables styling to a polars DataFrame.

    Parameters
    ----------
    df : pl.DataFrame
        The DataFrame to style.
    title : str
        Table title.
    subtitle : str
        Table subtitle.
    number_cols : list[str], optional
        Columns to format as decimal numbers.
    integer_cols : list[str], optional
        Columns to format as integers.
    dec : int
        Decimal places for number formatting.

    Returns
    -------
    GT object for display in notebooks.
    """
    gt = df.style.tab_header(title=title, subtitle=subtitle)

    if number_cols:
        existing = [c for c in number_cols if c in df.columns]
        if existing:
            gt = gt.fmt_number(columns=existing, decimals=dec, use_seps=False)

    if integer_cols:
        existing = [c for c in integer_cols if c in df.columns]
        if existing:
            gt = gt.fmt_integer(columns=existing, use_seps=False)

    return gt.tab_options(table_margin_left="0px")


def display_styled(*tables):
    """Display styled tables in a notebook."""
    from IPython.display import display

    for table in tables:
        display(table)
