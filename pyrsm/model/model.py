import os
import re

import numpy as np
import pandas as pd
import polars as pl
import statsmodels as sm
import statsmodels.formula.api as smf
from plotnine import (
    aes,
    geom_abline,
    geom_density,
    geom_errorbarh,
    geom_histogram,
    geom_hline,
    geom_jitter,
    geom_line,
    geom_point,
    geom_smooth,
    geom_text,
    geom_vline,
    ggplot,
    ggtitle,
    labs,
    scale_x_continuous,
    scale_x_log10,
    scale_y_continuous,
    stat_function,
    stat_qq,
    stat_qq_line,
    stat_summary,
    theme,
)
from scipy import stats

from pyrsm.plot_smooth import smooth_method
from pyrsm.plot_style import ALPHA, FILL, LINE, REF, theme_pyrsm
from scipy.special import expit
from sklearn import metrics
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    ShuffleSplit,
    StratifiedKFold,
    StratifiedShuffleSplit,
)
from statsmodels.stats.outliers_influence import variance_inflation_factor

from pyrsm.notebook import load_state, save_state
from pyrsm.stats import weighted_mean, weighted_sd
from pyrsm.basics.display_utils import format_pval, format_pvals
from pyrsm.utils import cat_levels, check_dataframe, complete_rows, expand_grid, ifelse

from .perf import auc


def to_pandas_with_categories(
    pred_data: pl.DataFrame, original_data: pl.DataFrame
) -> pd.DataFrame:
    """
    Convert polars DataFrame to pandas, preserving categorical levels from original data.

    Required for patsy/statsmodels which checks categorical levels match between
    training and prediction data.

    .. deprecated::
        Consider using Polars Enum types instead, which automatically preserve
        all category levels during pandas conversion. See convert_categoricals_to_enum().

    Parameters
    ----------
    pred_data : pl.DataFrame
        The prediction data to convert
    original_data : pl.DataFrame
        The original training data with full categorical levels

    Returns
    -------
    pd.DataFrame with categorical columns having correct levels
    """
    pred_pd = pred_data.to_pandas()
    orig_pd = original_data.to_pandas()

    for col in pred_pd.columns:
        if col in orig_pd.columns and hasattr(orig_pd[col], "cat"):
            pred_pd[col] = pd.Categorical(
                pred_pd[col], categories=orig_pd[col].cat.categories
            )

    return pred_pd


def convert_categoricals_to_enum(
    df: pl.DataFrame, columns: list[str] = None, text_order: str = "appearance"
) -> tuple[pl.DataFrame, dict]:
    """
    Convert categorical/string columns to Enum, preserving level ordering.

    - If column is already Enum: preserves its level order exactly
    - If column is String/Categorical: uses occurrence order (first-seen order),
      or, with ``text_order="r"``, a String column's values in R's alphabetical
      order (``r_text_order``), the levels R's ``factor()`` gives text -- so the
      first (base) level of a regression is R's

    This ensures consistent ordering between training and prediction.

    Parameters
    ----------
    df : pl.DataFrame
        Input DataFrame
    columns : list[str], optional
        Specific columns to convert. If None, converts all string/categorical columns.

    Returns
    -------
    tuple[pl.DataFrame, dict]
        - DataFrame with Enum columns
        - Dictionary mapping column names to their Enum types (for reuse in prediction)

    Examples
    --------
    >>> df = pl.DataFrame({"cut": ["Ideal", "Fair", "Good"], "price": [500.0, 100.0, 200.0]})
    >>> converted, enum_types = convert_categoricals_to_enum(df, ["cut"])
    >>> list(enum_types["cut"].categories)
    ['Ideal', 'Fair', 'Good']
    """
    if columns is None:
        columns = [
            c for c in df.columns if df[c].dtype in (pl.Utf8, pl.String, pl.Categorical)
        ]

    enum_types = {}
    converted = df

    for col in columns:
        if col not in df.columns:
            continue

        col_data = df[col]
        if col_data.dtype in (pl.Utf8, pl.String, pl.Categorical, pl.Enum):
            # Preserve Enum order if already Enum, else use occurrence order
            if isinstance(col_data.dtype, pl.Enum):
                levels = list(col_data.dtype.categories)
            else:
                # Use occurrence order (maintain_order=True preserves first-seen order)
                levels = (
                    col_data.cast(pl.Utf8)
                    .unique(maintain_order=True)
                    .drop_nulls()
                    .to_list()
                )
                if text_order == "r" and col_data.dtype == pl.String:
                    levels = r_text_order(levels)
            enum_type = pl.Enum(levels)
            enum_types[col] = enum_type
            converted = converted.with_columns(
                pl.col(col).cast(pl.Utf8).cast(enum_type).alias(col)
            )

    return converted, enum_types


# ---------------------------------------------------------------------------
# Unused levels and collinear (aliased) terms, handled the way R does
# ---------------------------------------------------------------------------
#
# R's lm()/glm() build the model frame with drop.unused.levels = TRUE, so a
# level that no longer occurs (e.g. after a filter) is removed and the next
# level becomes the base. statsmodels/patsy keep every Enum category: an empty
# base level leaves the dummies collinear with the intercept.
#
# For collinear columns R uses a QR decomposition with limited pivoting
# (LINPACK dqrdc2): a column whose remaining norm falls below tol x its
# original norm is moved to the end and gets an NA coefficient, so the *later*
# of two collinear terms is dropped. statsmodels instead solves with a
# pseudo-inverse, silently splitting the effect over the collinear columns
# (coefficients, standard errors and tests for those terms are meaningless).
# ``fit_like_r`` refits statsmodels on the columns R would keep.

COLLINEARITY_NOTE = (
    "The set of explanatory variables exhibit perfect multicollinearity.\n"
    "One or more variables were dropped from the estimation"
)


def check_variation(df: pl.DataFrame, cols: list[str], rows: list[str] | None = None) -> None:
    """Refuse a model with a variable that does not vary, as radiant.model's
    regress() and logistic() do (``does_vary`` on the rows the model uses):
    one value only for a categorical variable, a range below
    sqrt(machine epsilon) for a number. ``rows``: the columns that decide the
    rows (default ``cols``; logistic adds the weights)."""
    cols = [c for c in dict.fromkeys(cols) if c in df.columns]
    rows = [c for c in dict.fromkeys(rows or cols) if c in df.columns]
    data = df.filter(complete_rows(df, rows)) if rows else df
    flat = []
    for c in cols:
        s = data[c]
        if s.len() <= 1:
            flat.append(c)
        elif s.dtype.is_numeric() or s.dtype == pl.Boolean or s.dtype.is_temporal():
            x = s.to_physical().cast(pl.Float64)
            if not abs(x.max() - x.min()) > np.sqrt(np.finfo(float).eps):
                flat.append(c)
        elif s.n_unique() <= 1:
            flat.append(c)
    if flat:
        raise ValueError(
            "The following variable(s) show no variation. Please select other variables.\n\n** "
            + ", ".join(flat)
            + " **"
        )


def drop_unused_levels(df: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    """Drop Enum levels that do not occur in the rows used for estimation.

    Rows are "used" when none of ``cols`` is missing (as statsmodels drops
    rows with missing values). Level order is kept; only absent levels go.
    """
    cols = [c for c in cols if c in df.columns]
    if not cols:
        return df
    complete = df.select(cols).drop_nulls()
    exprs = []
    for c in cols:
        if not isinstance(df[c].dtype, pl.Enum):
            continue
        present = set(complete[c].cast(pl.Utf8).unique().to_list())
        levels = [lv for lv in df[c].dtype.categories.to_list() if lv in present]
        if len(levels) < len(df[c].dtype.categories):
            s = pl.col(c).cast(pl.Utf8)
            exprs.append(
                pl.when(s.is_in(levels)).then(s).otherwise(None).cast(pl.Enum(levels)).alias(c)
            )
    return df.with_columns(exprs) if exprs else df


def dates_to_numeric(df: pl.DataFrame) -> pl.DataFrame:
    """Dates as numbers, the way R's lm()/glm() use them: a Date becomes days
    since 1970-01-01 and a Datetime seconds since then. (patsy would treat a
    date column as categorical, with one dummy per distinct date.)"""
    exprs = []
    for c, dt in df.schema.items():
        if dt == pl.Date:
            exprs.append(pl.col(c).cast(pl.Int32).cast(pl.Float64))
        elif isinstance(dt, pl.Datetime):
            exprs.append(pl.col(c).dt.epoch("ms").cast(pl.Float64) / 1000)
    return df.with_columns(exprs) if exprs else df


def to_model_pandas(df: pl.DataFrame) -> pd.DataFrame:
    """pandas frame for statsmodels, with dates as numbers (see dates_to_numeric)."""
    return dates_to_numeric(df).to_pandas()


def collinearity_note(fitted) -> str:
    """R's message about perfect multicollinearity, naming the dropped terms."""
    aliased = getattr(fitted, "aliased", [])
    if not aliased:
        return ""
    names = ", ".join(a.replace("[T.", "[") for a in aliased)
    return f"{COLLINEARITY_NOTE}: {names}"


def formula_vars(model, data_columns) -> list[str]:
    """Data columns used by a statsmodels formula model (response first)."""
    used = set()
    for factor in model.data.design_info.factor_infos:
        used.update(factor.code.replace("C(", " ").replace(")", " ").replace(",", " ").split())
    ynames = model.endog_names
    used.update(str(ynames).replace("(", " ").replace(")", " ").split())
    return [c for c in data_columns if c in used]


def r_qr_rank(x: np.ndarray, tol: float = 1e-7) -> tuple[int, np.ndarray]:
    """R's LINPACK ``dqrdc2`` rank and pivot (see ``pyrsm.multivariate._lm``)."""
    from pyrsm.multivariate._lm import r_qr_rank as _r_qr_rank

    return _r_qr_rank(x, tol)


def fit_like_r(model, kind: str = "lm", weights=None, **fit_kwargs):
    """Fit a statsmodels formula model, dropping aliased columns as R does.

    One implementation for all of pyrsm lives in ``pyrsm.multivariate._lm``
    (``fit_like_r`` for OLS, ``glm_like_r`` for GLMs): R's ``model.matrix``
    column order, LINPACK ``dqrdc2`` pivoting, the kept columns estimated on
    their own and expressed on the full design (0 for aliased columns, so
    statsmodels predictions keep working), robust covariances on the kept
    columns. ``results.aliased`` names the dropped columns.

    Parameters
    ----------
    model : statsmodels model created with the formula API (smf.ols / smf.glm)
    kind : {"lm", "glm"}
        Kept for compatibility; the model type decides.
    weights : array-like, optional
        Kept for compatibility; GLM frequency weights come from the model.
    **fit_kwargs
        ``cov_type`` ("nonrobust" or e.g. "HC1") is honoured; other options
        are ignored.
    """
    from statsmodels.genmod.generalized_linear_model import GLM

    from pyrsm.multivariate._lm import fit_like_r as _ols_like_r
    from pyrsm.multivariate._lm import glm_like_r

    cov_type = fit_kwargs.get("cov_type", "nonrobust")
    if isinstance(model, GLM):
        return glm_like_r(model, robust=cov_type != "nonrobust")
    return _ols_like_r(model, cov_type=cov_type)


def apply_enum_types(df: pl.DataFrame, enum_types: dict) -> pl.DataFrame:
    """
    Apply stored Enum types to a DataFrame for prediction.

    Validates that all values in the DataFrame exist in the Enum levels.
    Raises ValueError if unseen levels are encountered.

    Parameters
    ----------
    df : pl.DataFrame
        The prediction data
    enum_types : dict
        Dictionary mapping column names to pl.Enum types (from convert_categoricals_to_enum)

    Returns
    -------
    pl.DataFrame with Enum columns applied

    Raises
    ------
    ValueError
        If prediction data contains values not seen during training

    Examples
    --------
    >>> # First convert original data
    >>> original = pl.DataFrame({"cut": ["Fair", "Good", "Ideal"]})
    >>> _, enum_types = convert_categoricals_to_enum(original, ["cut"])
    >>> # Apply to new data
    >>> pred = pl.DataFrame({"cut": ["Fair", "Good"]})
    >>> result = apply_enum_types(pred, enum_types)
    """
    result = df

    for col, enum_type in enum_types.items():
        if col in df.columns:
            # Check for unseen levels
            current_values = set(df[col].cast(pl.Utf8).unique().drop_nulls().to_list())
            valid_levels = set(enum_type.categories)
            unseen = current_values - valid_levels

            if unseen:
                raise ValueError(
                    f"Column '{col}' contains values not seen during training: {unseen}. "
                    f"Valid levels are: {sorted(valid_levels)}"
                )

            result = result.with_columns(
                pl.col(col).cast(pl.Utf8).cast(enum_type).alias(col)
            )

    return result


def make_train(
    data: pl.DataFrame | pd.DataFrame | dict[str, pd.DataFrame | pl.DataFrame],
    strat_var: str | list[str] = None,
    test_size: float = 0.2,
    random_state: int = 1234,
):
    """
    A training variable for a dataset: 1 for the rows to estimate a model on,
    0 for the ``test_size`` share of rows held out.

    With ``strat_var`` (one variable, or several as blocks) the split is
    stratified, so every group keeps its share of training rows. Without it the
    rows are drawn at random. Either way ``random_state`` alone fixes the split:
    the same seed gives the same split, and numpy's global random state is
    neither used nor changed.
    """
    data = check_dataframe(data)

    training_var = np.zeros(data.height)
    if strat_var:
        strat_values = data.select(pl.concat_str(strat_var, separator="_")).to_series()
        splits = StratifiedShuffleSplit(
            n_splits=1, test_size=test_size, random_state=random_state
        ).split(training_var, strat_values)
    else:
        splits = ShuffleSplit(
            n_splits=1, test_size=test_size, random_state=random_state
        ).split(training_var)
    for train_index, test_index in splits:
        training_var[train_index] = 1

    return pl.Series(training_var).cast(int)


def extract_evars(model, cn):
    """
    Extract a list of the names of the explanatory variables in a statsmodels model
    """
    pattern = r"\b\w+\b"
    evars = re.findall(pattern, model.formula)[1:]
    evars = [v for v in evars if v in cn]
    return [v for i, v in enumerate(evars) if v not in evars[:i]]


def extract_rvar(model, cn):
    """
    Extract name of the response variable in a statsmodels model
    """
    pattern = r"\b\w+\b"
    return re.findall(pattern, model.formula)[0]


_R_POWER = re.compile(r"I\(\s*([A-Za-z_.][\w.]*)\s*\^\s*([0-9]+)\s*\)")
_PY_POWER = re.compile(r"I\(\s*([A-Za-z_.][\w.]*)\s*\*\*\s*([0-9]+)\s*\)")


def r_powers(term):
    """R's ``I(x^2)`` as the formula engine's ``I(x ** 2)``.

    In a Python formula ``^`` is bitwise XOR, so radiant.model's squared and
    cubed terms (``qterms``) must be rewritten before estimation. Applies to a
    single term, a list of terms, or a whole formula.
    """
    if term is None:
        return None
    if isinstance(term, (list, tuple)):
        return [r_powers(t) for t in term]
    return _R_POWER.sub(lambda m: f"I({m.group(1)} ** {m.group(2)})", str(term))


def r_label(term: str) -> str:
    """``I(x ** 2)`` back to R's ``I(x^2)``, for labels a student reads."""
    return _PY_POWER.sub(lambda m: f"I({m.group(1)}^{m.group(2)})", str(term))


def r_coef_order(fitted) -> list[str]:
    """The coefficient names of a fitted formula model in R's
    ``model.matrix`` order, the order radiant.model lists them in.

    patsy puts terms with only categorical factors first (``price ~ carat +
    clarity`` gives Intercept, clarity[...], carat) and an interaction before
    a later numeric main effect; R keeps the formula's order, main effects
    before two-way interactions. Coefficient tables, interval tables and
    coefficient plots use this order.
    """
    from pyrsm.multivariate._lm import r_column_order

    model = getattr(fitted, "model", fitted)
    names = list(model.exog_names)
    return [names[i] for i in r_column_order(model)]


# The formula engine (patsy) evaluates every factor of a formula as Python, so
# a formula built from names a user chose -- column names in an uploaded file,
# interaction terms sent by a web form -- may hold only terms that cannot run
# anything: the plain name of a column, an interaction of such names, or a
# power of one. ``__import__('os').system(...)`` as a column name, or
# ``I(open('.env').read())`` as an interaction, is refused here.
_POWER_TERM = re.compile(r"I\(\s*([^()\s]+)\s*\*\*\s*([0-9]+)\s*\)\Z")


def formula_name(name, columns) -> str:
    """``name`` when it is a column of the data that is safe in a formula, else a ValueError."""
    import keyword

    name = str(name)
    if name not in set(columns):
        raise ValueError(f"{name!r} is not a variable in the data.")
    if not name.isidentifier() or keyword.iskeyword(name):
        raise ValueError(
            f"The variable name {name!r} cannot be used in a model. Rename it to "
            "letters, digits and underscores, starting with a letter."
        )
    return name


def formula_term(term, columns) -> str:
    """One term of a model: ``x``, an interaction ``x:z`` or a power ``I(x ** 2)`` (R's ``I(x^2)``)."""
    term = r_powers(str(term)).strip()
    parts = [part.strip() for part in term.split(":")] if ":" in term else [term]
    if not all(parts):
        raise ValueError(f"{term!r} is not a valid model term.")
    checked = []
    for part in parts:
        power = _POWER_TERM.match(part)
        if power:
            checked.append(f"I({formula_name(power.group(1), columns)} ** {int(power.group(2))})")
        else:
            checked.append(formula_name(part, columns))
    return ":".join(checked)


def build_formula(rvar, evar, ivar, columns) -> str:
    """``rvar ~ evar + ivar`` from checked terms (``rvar ~ 1`` without explanatory terms)."""
    lhs = formula_name(rvar, columns)
    rhs = [formula_term(t, columns) for t in (evar or [])]
    terms = [formula_term(t, columns) for t in (ivar or [])]
    return f"{lhs} ~ {' + '.join(rhs) if rhs else '1'}" + (f" + {' + '.join(terms)}" if terms else "")


def check_formula(formula, columns) -> str:
    """``formula`` (R's ``^`` powers rewritten) when every factor is a safe term, else a ValueError.

    For a formula a user typed: it is parsed, never evaluated, and each factor
    must be a column name or a power of one. Intercept terms (``- 1``, ``+ 0``)
    are allowed.
    """
    from patsy import ModelDesc

    formula = r_powers(str(formula))
    try:
        desc = ModelDesc.from_formula(formula)
    except Exception as exc:  # noqa: BLE001 - patsy's PatsyError and tokenizer errors
        raise ValueError(f"{formula!r} is not a valid model formula.") from exc
    if not desc.lhs_termlist:
        raise ValueError(f"{formula!r} has no response variable (left of ~).")
    for term in [*desc.lhs_termlist, *desc.rhs_termlist]:
        for factor in term.factors:
            code = getattr(factor, "code", None)
            if code is None:
                raise ValueError(f"{formula!r} holds a term that cannot be checked.")
            power = _POWER_TERM.match(code)
            formula_name(power.group(1) if power else code, columns)
    return formula


def check_pred_vars(evar, data=None, cmd=None, data_cmd=None) -> None:
    """
    Refuse a prediction request that does not fit the model, with Radiant's message

    Parameters
    ----------
    evar : list[str]
        Explanatory variables in the model
    data : DataFrame, optional
        Prediction data. Every explanatory variable must be a column.
    cmd, data_cmd : dict, optional
        Prediction command(s). Every name must be an explanatory variable.

    Raises
    ------
    ValueError
        Naming the variables in the model and the ones that are missing
    """
    evar = list(evar or [])
    if data is not None:
        columns = list(data.columns)
        missing = [v for v in evar if v not in columns]
        if missing:
            raise ValueError(
                "All variables in the model must also be in the prediction data\n"
                f"Variables in the model: {', '.join(evar)}\n"
                f"Variables not available in prediction data: {', '.join(missing)}"
            )
    for command in (cmd, data_cmd):
        if not command or not isinstance(command, dict):
            continue
        extra = [k for k in command if k not in evar]
        if extra:
            raise ValueError(
                "The command entered contains variable names that are not in the model\n"
                f"Variables in the model: {', '.join(evar)}\n"
                f"Variables not available in prediction data: {', '.join(extra)}"
            )


def r_text_order(values) -> list:
    """Text values in R's alphabetical order, as ``sort()`` and ``table()``
    order them in an en_US locale: ignoring case first, lowercase before
    uppercase on a tie ("a" < "A" < "b")."""
    return sorted(values, key=lambda v: (str(v).casefold(), str(v).swapcase()))


def first_level(values: pl.Series):
    """radiant.model's response level when none is given (logistic with
    ``lev = ""``): the first factor level, otherwise the first value of
    ``levels(as.factor(as.character(rv)))`` -- the values as R prints them,
    sorted as text: 0 for a 0/1 column, FALSE for a logical one, the
    alphabetically first text."""
    if isinstance(values.dtype, pl.Enum):
        return values.dtype.categories[0]
    vals = values.drop_nulls().unique().to_list()
    if not vals:
        return None

    def as_r_text(v) -> str:
        if isinstance(v, bool):
            return "TRUE" if v else "FALSE"
        if isinstance(v, float) and v.is_integer():
            return str(int(v))
        return str(v)

    first = r_text_order([as_r_text(v) for v in vals])[0]
    return next(v for v in vals if as_r_text(v) == first)


def data_cmd_value(value, dtype) -> pl.Expr:
    """A ``data_cmd`` value as a column of type ``dtype``.

    Categorical and whole-number values take the column's type; a fraction
    for an integer column (``purch = 2.5``) stays a number, as R's
    ``mutate`` keeps it, instead of being truncated to 2.
    """
    if (
        dtype.is_integer()
        and isinstance(value, float)
        and not float(value).is_integer()
    ):
        return pl.lit(value, dtype=pl.Float64)
    return pl.lit(value).cast(dtype)


def convert_to_list(v):
    if v is None:
        return []
    elif isinstance(v, list):
        return v
    elif isinstance(v, str):
        return [v]
    else:
        return list(v)


def response_level(column: pl.Series, lev):
    """``lev`` as a value of ``column``. radiant.model compares the response
    with the level as text (``dataset[[rvar]] == lev``), so a level given as
    text, as a web form sends it, picks the matching number ("1" -> 1) or
    logical ("TRUE" / "true" -> True)."""
    if not isinstance(lev, str):
        return lev
    dtype = column.dtype
    if dtype == pl.Boolean:
        if lev.strip().upper() in ("TRUE", "FALSE"):
            return lev.strip().upper() == "TRUE"
    elif dtype.is_numeric():
        try:
            value = float(lev)
        except ValueError:
            return lev
        return int(value) if dtype.is_integer() and value.is_integer() else value
    return lev


def convert_binary(data, rvar, lev):
    """Convert response variable to binary (0/1) based on level. Works with polars DataFrame."""
    lev = response_level(data[rvar], lev)
    column = pl.col(rvar)
    if isinstance(lev, str) and (data[rvar].dtype.is_numeric() or data[rvar].dtype == pl.Boolean):
        column = column.cast(pl.String)  # text that is not a value: matches nothing
    cb = (
        pl.when(column == lev)
        .then(1)
        .when(pl.col(rvar).is_null())
        .then(None)
        .otherwise(0)
    )
    return data.with_columns(cb.alias(rvar))


def is_binary(series):
    """
    Efficiently check if a series has more than 2 unique values.
    Works with both polars Series and pandas Series.
    """
    if isinstance(series, pl.Series):
        return series.drop_nulls().n_unique() > 2
    else:
        # pandas Series
        return series.dropna().nunique() > 2


def check_binary(data, rvar, lev):
    """Check and convert binary response variable. Works with polars DataFrame."""
    unique_levels = data[rvar].unique().to_list()
    data = convert_binary(data, rvar, lev)
    rvar_sum = data[rvar].sum()
    if rvar_sum == 0 or rvar_sum == data.height:
        raise ValueError(
            f"All converted response values are {1 if rvar_sum == data.height else 0}. "
            f"Available levels in {rvar}: {unique_levels} and '{lev}' was selected."
        )
    else:
        return data


def get_dummies(
    df: pd.DataFrame | pl.DataFrame,
    drop_first: bool = True,
    drop_nonvarying: bool = True,
    categories: dict[str, list] | None = None,
) -> pl.DataFrame:
    """
    Create dummy variables preserving category ordering.

    - If column is Enum: uses Enum level order
    - If column is String/Categorical: uses occurrence order (first-seen order)

    Numeric columns are placed first, dummy columns appended at end.

    Parameters
    ----------
    df : DataFrame
        Input data (pandas or polars)
    drop_first : bool
        Drop first category (default True)
    drop_nonvarying : bool
        If False, preserve all categories even if not present in data.
        Requires categories dict to know which categories to preserve.
    categories : dict[str, list] | None
        Category lists per column from training. Used during prediction.

    Returns
    -------
    pl.DataFrame with dummy columns appended after non-categorical columns
    """
    if isinstance(df, pd.DataFrame):
        df = pl.from_pandas(df)

    cat_cols = [
        c for c in df.columns if df[c].dtype in (pl.Utf8, pl.Categorical, pl.Enum)
    ]

    if not cat_cols:
        return df

    # Get non-categorical columns (keep at front, like pandas)
    non_cat_cols = [c for c in df.columns if c not in cat_cols]
    # drop(columns), not pl.DataFrame(): polars 2 keeps the height of a
    # zero-width frame, and a new frame has height 0.
    result = df.select(non_cat_cols) if non_cat_cols else df.drop(df.columns)

    # When categories provided (prediction mode), create dummies directly
    if categories:
        for col in cat_cols:
            if col in categories:
                # Create dummy columns for each category in stored list
                for cat in categories[col]:
                    col_name = f"{col}_{cat}"
                    dummy_col = (
                        (df[col].cast(pl.Utf8) == cat).cast(pl.UInt8).alias(col_name)
                    )
                    result = result.with_columns(dummy_col)
            else:
                # Column not in categories - use Enum or occurrence order
                col_dtype = df[col].dtype
                if isinstance(col_dtype, pl.Enum):
                    cats = list(col_dtype.categories)
                else:
                    cats = (
                        df[col]
                        .cast(pl.Utf8)
                        .unique(maintain_order=True)
                        .drop_nulls()
                        .to_list()
                    )
                cats_to_use = cats[1:] if drop_first else cats
                for cat in cats_to_use:
                    col_name = f"{col}_{cat}"
                    dummy_col = (
                        (df[col].cast(pl.Utf8) == cat).cast(pl.UInt8).alias(col_name)
                    )
                    result = result.with_columns(dummy_col)
        return result

    # Training mode: use Enum or occurrence order
    for col in cat_cols:
        col_dtype = df[col].dtype
        if isinstance(col_dtype, pl.Enum):
            cats = list(col_dtype.categories)
        else:
            cats = (
                df[col].cast(pl.Utf8).unique(maintain_order=True).drop_nulls().to_list()
            )
        cats_to_use = cats[1:] if drop_first else cats
        for cat in cats_to_use:
            col_name = f"{col}_{cat}"
            dummy_col = (df[col].cast(pl.Utf8) == cat).cast(pl.UInt8).alias(col_name)
            result = result.with_columns(dummy_col)

    return result


def conditional_get_dummies(
    df: pd.DataFrame | pl.DataFrame,
    drop_nonvarying: bool = True,
    categories: dict[str, list] | None = None,
) -> pl.DataFrame:
    """
    Create dummy variables conditionally (drop_first only for 3+ categories).

    Parameters
    ----------
    df : DataFrame
        Input data (pandas or polars)
    drop_nonvarying : bool
        If False, preserve all categories even if not present in data.
        Requires categories dict to know which categories to preserve.
    categories : dict[str, list] | None
        Full category lists per column. Used when drop_nonvarying=False.

    Returns
    -------
    pl.DataFrame with dummy columns replacing categorical columns
    """
    if isinstance(df, pd.DataFrame):
        df = pl.from_pandas(df)

    cat_cols = [
        c for c in df.columns if df[c].dtype in (pl.Utf8, pl.Categorical, pl.Enum)
    ]

    if not cat_cols:
        return df

    # Split into binary (drop first) and non-binary (keep all)
    binary_cols = []
    nonbinary_cols = []
    for col in cat_cols:
        n_cats = df[col].n_unique()
        if n_cats <= 2:
            binary_cols.append(col)
        else:
            nonbinary_cols.append(col)

    # Get non-categorical columns
    non_cat_cols = [c for c in df.columns if c not in cat_cols]
    # drop(columns), not pl.DataFrame(): polars 2 keeps the height of a
    # zero-width frame, and a new frame has height 0.
    result = df.select(non_cat_cols) if non_cat_cols else df.drop(df.columns)

    # Process binary columns (keep all categories)
    if binary_cols:
        binary_result = get_dummies(
            df.select(binary_cols),
            drop_first=True,
            drop_nonvarying=drop_nonvarying,
            categories={
                k: v for k, v in (categories or {}).items() if k in binary_cols
            },
        )
        result = (
            pl.concat([result, binary_result], how="horizontal")
            if result.width > 0
            else binary_result
        )

    # Process non-binary columns (drop first)
    if nonbinary_cols:
        nonbinary_result = get_dummies(
            df.select(nonbinary_cols),
            drop_first=False,
            drop_nonvarying=drop_nonvarying,
            categories={
                k: v for k, v in (categories or {}).items() if k in nonbinary_cols
            },
        )
        result = (
            pl.concat([result, nonbinary_result], how="horizontal")
            if result.width > 0
            else nonbinary_result
        )

    return result


def sig_stars(pval) -> pl.Series:
    """
    pval: list of floats/None or a pl.Series
    returns: pl.Series of significance symbols (strings)
    """
    # Build a DataFrame so we can use the expression API
    df = pl.DataFrame({"pval": pval}).fill_nan(1)

    # NaN -> 1.0 (like np.nan_to_num(..., nan=1.0)), null stays null
    # Then map to significance stars using when/then/otherwise
    return df.with_columns(
        pl.when(pl.col("pval") < 0.001)
        .then(pl.lit("***"))
        .when(pl.col("pval") < 0.01)
        .then(pl.lit("**"))
        .when(pl.col("pval") < 0.05)
        .then(pl.lit("*"))
        .when(pl.col("pval") < 0.1)
        .then(pl.lit("."))
        .otherwise(pl.lit(" "))
        .alias("sig")
    )["sig"]


def glm_nobs(fitted) -> float:
    """radiant.model's "Nr obs" for a logistic regression, also the n in its
    BIC: the sum of the weights for frequency weights (more than two values,
    or none below 1), otherwise the number of rows with a non-zero weight
    (R's ``nobs.glm``) -- without weights and with sampling weights."""
    model = fitted.model
    if getattr(model, "_has_freq_weights", False):
        w = np.asarray(model.freq_weights, dtype=float)
        if len(np.unique(w)) > 2 or w.min() >= 1:
            return float(w.sum())
        return float(np.count_nonzero(w))
    return float(np.asarray(model.endog).shape[0])


def get_mfit(fitted) -> tuple[dict | None, str | None]:
    """
    Get model fit statistics

    Parameters
    ----------
    fitted : A fitted linear or logistic 4egression model
    """

    mfit_dct = None
    model_type = None
    if isinstance(fitted, sm.genmod.generalized_linear_model.GLMResultsWrapper):
        fw = None
        if fitted.model._has_freq_weights:
            fw = fitted.model.freq_weights

        # gets same results as in R
        lrtest = -2 * (fitted.llnull - fitted.llf)
        nobs = glm_nobs(fitted)
        mfit_dct = {
            "pseudo_rsq_mcf": [1 - fitted.llf / fitted.llnull],
            "pseudo_rsq_mcf_adj": [1 - (fitted.llf - fitted.df_model) / fitted.llnull],
            "AUC": [auc(fitted.model.endog, fitted.fittedvalues, weights=fw)],
            "log_likelihood": fitted.llf,
            "AIC": [fitted.aic],
            # radiant.model: -2 logLik + log(Nr obs) * (number of coefficients)
            "BIC": [-2 * fitted.llf + np.log(nobs) * (fitted.df_model + 1)],
            # "chisq": [fitted.pearson_chi2],
            "chisq": [lrtest],
            "chisq_df": [fitted.df_model],
            # "chisq_pval": [1 - stats.chi2.cdf(fitted.pearson_chi2, fitted.df_model)],
            "chisq_pval": [stats.chi2.sf(lrtest, fitted.df_model)],
            "nobs": [nobs],
        }

        model_type = "logistic"

    elif isinstance(fitted, sm.regression.linear_model.RegressionResultsWrapper):
        mfit_dct = {
            "rsq": [fitted.rsquared],
            "rsq_adj": [fitted.rsquared_adj],
            "fvalue": [fitted.fvalue],
            "ftest_df_model": [fitted.df_model],
            "ftest_df_resid": [fitted.df_resid],
            "ftest_pval": [fitted.f_pvalue],
            "nobs": [fitted.nobs],
        }

        model_type = "regression"

    return mfit_dct, model_type


def or_ci(fitted, alpha=0.05, intercept=False, importance=False, data=None, dec=3):
    """
    Confidence interval for Odds ratios

    Parameters
    ----------
    fitted : A fitted logistic regression model
    alpha : float
        Significance level
    intercept : bool
        Include intercept in output (True or False)
    importance : int
        Calculate variable importance. Only meaningful if data
        used in estimation was standardized prior to model
        estimation
    data : Pandas dataframe
        Unstandardized data used to calculate descriptive
        statistics
    dec : int
        Number of decimal places to use in rounding

    Returns
    -------
    Pandas dataframe with Odd-ratios and confidence intervals
    """

    # R's coefficient order (r_coef_order)
    order = r_coef_order(fitted)
    pvalues = fitted.pvalues[order]
    df = pd.DataFrame(np.exp(fitted.params[order]), columns=["OR"]).dropna()
    df["OR%"] = 100 * ifelse(df["OR"] < 1, -(1 - df["OR"]), df["OR"] - 1)

    low, high = [100 * alpha / 2, 100 * (1 - (alpha / 2))]
    df[[f"{low}%", f"{high}%"]] = np.exp(fitted.conf_int(alpha=alpha).loc[df.index].values)
    df["p.values"] = format_pvals(pvalues[df.index], dec)
    df["  "] = sig_stars(pvalues[df.index].values)
    df["OR%"] = [f"{round(o, max(dec - 2, 0))}%" for o in df["OR%"]]
    df = df.reset_index()

    if importance:
        df["dummy"] = df["index"].str.contains("[T", regex=False)
        df["importance"] = (
            pd.DataFrame().assign(OR=df["OR"], ORinv=1 / df["OR"]).max(axis=1)
        )

    if isinstance(data, pd.DataFrame):
        # using a fake response variable variable
        data = data.assign(__rvar__=1).copy()
        form = "__rvar__ ~ " + fitted.model.formula.split("~", 1)[1]
        design = smf.logit(formula=form, data=data)
        exog = pd.DataFrame(design.exog, columns=design.exog_names)[list(df["index"])]
        exog.columns = range(exog.shape[1])
        weights = fitted._freq_weights
        if sum(weights) > len(weights):

            def wmean(x):
                return weighted_mean(pd.DataFrame(x), weights)[0]

            def wstd(x):
                return weighted_sd(pd.DataFrame(x), weights)[0]

            df = pd.concat(
                [df, exog.apply([wmean, wstd, "min", "max"]).T],
                axis=1,
            )
        else:
            df = pd.concat([df, exog.apply(["mean", "std", "min", "max"]).T], axis=1)

    if intercept is False:
        df = df.loc[df["index"] != "Intercept"]

    return df.round(dec)


def or_plot(fitted, alpha=0.05, intercept=False, incl=None, excl=None, figsize=None):
    """
    Odds ratio plot

    Parameters
    ----------
    fitted : A fitted logistic regression model
    alpha : float
        Significance level
    intercept : bool
        Include intercept in odds-ratio plot (True or False)
    incl : str or list of strings
        Variables to include in the odds-ratio plot. All will be included by default
    excl : str or list of strings
        Variables to exclude from the odds-ratio plot. None are excluded by default

    Returns
    -------
    plotnine.ggplot
        Plot of Odds ratios
    """

    # iloc to reverse order
    df = or_ci(fitted, alpha=alpha, intercept=intercept, dec=100).dropna().iloc[::-1]

    if incl is not None:
        incl = ifelse(isinstance(incl, str), [incl], incl)
        rx = "(" + "|".join([f"^{v}$|^{v}\\[" for v in incl]) + ")"
        incl = df["index"].str.match(rf"{rx}")
        if intercept:
            incl[0] = True
        df = df[incl]

    if excl is not None and excl != []:
        excl = ifelse(isinstance(excl, str), [excl], excl)
        rx = "(" + "|".join([f"^{v}$|^{v}\\[" for v in excl]) + ")"
        excl = df["index"].str.match(rf"{rx}")
        if intercept:
            excl[0] = False
        df = df[~excl]

    low, high = [100 * alpha / 2, 100 * (1 - (alpha / 2))]

    # Add columns for error bar bounds
    df["xmin"] = df[f"{low}%"]
    df["xmax"] = df[f"{high}%"]
    df["index"] = df["index"].str.replace("[T.", "[")

    # Create ordered categorical for y-axis (maintain row order)
    df["index"] = pd.Categorical(
        df["index"], categories=df["index"].tolist(), ordered=True
    )

    return (
        ggplot(df, aes(x="OR", y="index"))
        + geom_vline(xintercept=1, linetype="dashdot", color=REF)
        + geom_errorbarh(aes(xmin="xmin", xmax="xmax"), height=0.2, color=LINE)
        + geom_point(color=LINE)
        + scale_x_log10()
        + labs(x="Odds-ratio", y="")
        + theme_pyrsm()
    )


def vif(fitted, dec=3):
    """
    Calculate the Variance Inflation Factor (VIF) associated with each
    exogenous variable

    Status
    ------
    WIP port of VIF calculation from R's car:::vif.default to Python

    Parameters
    ----------
    fitted : A fitted (logistic) regression model
    dec : int
        Number of decimal places to use in rounding

    Returns
    -------
    Pandas dataframe sorted by VIF score
    """

    if hasattr(fitted, "model"):
        model = fitted.model
    else:
        # legacy for when only an un-fitted model was accepted
        model = fitted

    # leave out columns dropped for perfect collinearity (see fit_like_r);
    # their VIF would be infinite and R's car::vif refuses aliased models
    aliased = set(getattr(fitted, "aliased", []))
    keep = [i for i, n in enumerate(model.exog_names) if n not in aliased]
    exog_names = [model.exog_names[i] for i in keep]
    exog_all = model.exog[:, keep]

    is_categorical = {
        item.split("[T.")[0]: ("[T." in item) for item in exog_names
    }
    if sum(is_categorical.values()) > 0:
        evar = list(is_categorical.keys())[1:]
        exog = exog_all[:, 1:]
        Xcorr = np.linalg.det(np.corrcoef(exog, rowvar=False))
        df = pd.DataFrame(exog, columns=exog_names[1:])
        vif = []
        for col, cat in is_categorical.items():
            if col == "Intercept":
                continue
            elif cat:
                select = [f"{col}[T." in c for c in df.columns]
                Vcorr = np.linalg.det(df.loc[:, select].corr().values)
                drop = [f"{col}[T." not in c for c in df.columns]
                Ocorr = np.linalg.det(df.loc[:, drop].corr().values)
            else:
                Vcorr = 1
                Ocorr = np.linalg.det(df.drop(col, axis=1).corr().values)

            vif.append(Vcorr * Ocorr / Xcorr)
        df = pd.DataFrame(evar, columns=["index"])
    else:
        vif = [
            variance_inflation_factor(exog_all, i) for i in range(exog_all.shape[1])
        ]
        df = pd.DataFrame(exog_names, columns=["index"])

    df["vif"] = vif
    df["Rsq"] = 1 - 1 / df["vif"]

    if "Intercept" in exog_names:
        df = df[df["index"] != "Intercept"]

    df = df.sort_values("vif", ascending=False).set_index("index")
    df.index.name = None

    if dec is not None:
        df = df.round(dec)

    return df


def n_model_terms(fitted) -> int:
    """The number of terms of a fitted formula model besides the intercept,
    R's ``length(attr(terms(model), "term.labels"))``: ``x + I(x^2)`` has
    two. radiant.model shows VIFs when there are at least two."""
    design = fitted.model.data.design_info
    return sum(1 for t in design.terms if t.factors)


def gvif(fitted, dec: int | None = 3, round_first: bool = False) -> pd.DataFrame:
    """
    Generalized variance inflation factors as ``car::vif``

    Computed from the correlation matrix of the coefficient estimates (the
    model's covariance without the intercept), so it is right for weighted
    and GLM fits as well as OLS, and for terms with several columns (a
    categorical variable, an interaction). One row per term: ``vif`` is the
    GVIF and ``Rsq`` = 1 - 1/GVIF, sorted from largest to smallest as
    radiant.model sorts them: terms in R's order, a stable sort, so equal
    values keep that order. radiant's linear regression rounds to ``dec``
    before it sorts (``round_first=True``), its logistic regression after.
    """
    from pyrsm.multivariate._lm import r_terms

    design = fitted.model.data.design_info
    names = list(fitted.params.index)
    cov = np.asarray(fitted.cov_params())
    keep = [i for i, n in enumerate(names) if n != "Intercept"]
    cov = cov[np.ix_(keep, keep)]
    sd = np.sqrt(np.diag(cov))
    R = cov / np.outer(sd, sd)
    det_all = np.linalg.det(R)
    position = {names[i]: j for j, i in enumerate(keep)}
    rows = []
    terms = r_terms(fitted.model) or list(design.terms)
    for t in terms:
        term = t.name()
        if term == "Intercept":
            continue
        sl = design.term_name_slices[term]
        cols = [position[names[i]] for i in range(sl.start, sl.stop) if names[i] in position]
        rest = [j for j in range(len(keep)) if j not in cols]
        a = np.linalg.det(R[np.ix_(cols, cols)])
        b = np.linalg.det(R[np.ix_(rest, rest)]) if rest else 1.0
        rows.append((r_label(term), a * b / det_all))
    df = pd.DataFrame(rows, columns=["index", "vif"]).set_index("index")
    df["Rsq"] = 1 - 1 / df["vif"]
    if round_first and dec is not None:
        df = df.round(dec)
    df = df.sort_values("vif", ascending=False, kind="stable")
    df.index.name = None
    return df.round(dec) if dec is not None else df


def profile_ci(fitted, alpha: float = 0.05) -> pd.DataFrame:
    """
    Profile-likelihood confidence intervals for a GLM, as R's ``confint(glm)``

    For each coefficient the interval holds the values b at which the
    deviance of the model refit with that coefficient fixed at b (the other
    coefficients re-estimated) exceeds the minimum deviance by at most the
    chi-squared(1) quantile -- equivalently the signed root of the deviance
    difference lies within +/- z(1 - alpha/2).

    Returns
    -------
    pandas DataFrame with the lower and upper bound, indexed by coefficient
    """
    from scipy.optimize import brentq
    from statsmodels.genmod.generalized_linear_model import GLM

    model = fitted.model
    y, X = model.endog, model.exog
    w = getattr(model, "freq_weights", None)
    offset = getattr(model, "offset", None)
    base_offset = np.zeros(len(y)) if offset is None else np.asarray(offset)
    dev_hat = fitted.deviance
    q = stats.norm.ppf(1 - alpha / 2) ** 2
    params = np.asarray(fitted.params)
    bse = np.asarray(fitted.bse)

    def excess(j: int, b: float) -> float:
        others = np.delete(X, j, axis=1)
        off = base_offset + X[:, j] * b
        if others.shape[1] == 0:
            mu = model.family.link.inverse(off)
            dev = model.family.deviance(y, mu, freq_weights=w if w is not None else 1.0)
        else:
            # IRLS from its own starting values, as R's glm.fit: started at the
            # full model's estimates it can converge to a far worse fit for
            # some fixed values, and the profile then jumps (a false bound)
            fit = GLM(y, others, family=model.family, offset=off, freq_weights=w).fit()
            dev = fit.deviance
        return (dev - dev_hat) - q

    # A coefficient whose rows (non-zero in its column) are all fitted
    # perfectly has no finite estimate (quasi-separation: every row of a level
    # is a "yes"): it grows with every IRLS iteration and its profile has no
    # bound in that direction. R's confint gives NA there; so does pyrsm.
    mu = np.asarray(fitted.mu, dtype=float)
    perfect = np.abs(np.asarray(y, dtype=float) - mu) < 1e-8

    def diverges(j: int) -> bool:
        rows = np.asarray(X[:, j]) != 0
        return bool(rows.any() and perfect[rows].all())

    out = []
    for j in range(len(params)):
        bounds = []
        # no proper maximum (perfect separation: the refit with this
        # coefficient fixed at its estimate fits worse than the model did):
        # no interval, as R's NA
        at_estimate = excess(j, params[j]) < 0
        for direction in (-1, 1):
            if not at_estimate or (diverges(j) and direction == np.sign(params[j])):
                bounds.append(np.nan)
                continue
            step = max(bse[j], 1e-8) * np.sqrt(q)
            edge = params[j] + direction * step
            for _ in range(60):
                if excess(j, edge) > 0:
                    break
                step *= 2
                edge = params[j] + direction * step
            if not excess(j, edge) > 0:  # the profile never reaches the cutoff
                bounds.append(np.nan)
                continue
            lo, hi = sorted([params[j], edge])
            # the root to 1e-10 standard errors: an absolute tolerance would
            # be coarse for a coefficient on a small scale (1e-7)
            xtol = 1e-10 * max(bse[j], 1e-300)
            bounds.append(brentq(lambda b: excess(j, b), lo, hi, xtol=xtol))
        out.append(bounds)
    return pd.DataFrame(out, index=fitted.params.index)


def ols_interval(fitted, df, conf=0.95, interval="confidence"):
    """
    Predictions of a linear regression with a confidence or prediction interval

    As R's ``predict.lm(..., interval=)``: the t distribution with the
    model's residual degrees of freedom.

    Parameters
    ----------
    fitted : OLS model fitted using the statsmodels formula interface
    df : Pandas dataframe with input data for prediction
    conf : float
        Confidence level (0-1). Default is 0.95
    interval : str
        "confidence": an interval around the mean of the response at these
        values of the explanatory variables. "prediction": an interval around a
        single new value of the response, which adds the residual variance

    Returns
    -------
    Pandas DataFrame with the prediction and the lower and upper bounds
    """
    if conf < 0 or conf > 1:
        raise ValueError(
            "Confidence level (conf) must be a numeric value between 0 and 1"
        )
    low, high = (1.0 - conf) / 2.0, 1.0 - (1.0 - conf) / 2.0
    frame = fitted.get_prediction(df).summary_frame(alpha=1 - conf)
    side = "obs" if interval == "prediction" else "mean"
    return pd.DataFrame(
        {
            "prediction": frame["mean"].to_numpy(),
            f"{low * 100:.2f}%": frame[f"{side}_ci_lower"].to_numpy(),
            f"{high * 100:.2f}%": frame[f"{side}_ci_upper"].to_numpy(),
        }
    )


def predict_ci(fitted, df, conf=0.95, alpha=None):
    """
    Compute predicted probabilities with confidence intervals based on a
    logistic regression model

    Parameters
    ----------
    fitted : Logistic regression model fitted using the statsmodels formula interface
    df : Pandas dataframe with input data for prediction
    conf : float
        Confidence level (0-1). Default is 0.95
    alpha : float
        Significance level (0-1). Default is 0.05

    Returns
    -------
    Pandas DataFrame with probability predictions and lower and upper confidence bounds

    Example
    -------
    import numpy as np
    import statsmodels.formula.api as smf
    import pandas as pd

    # simulate data
    np.random.seed(1)
    x1 = np.arange(100)
    x2 = pd.Series(["a", "b", "c", "a"], dtype="category").sample(100, replace=True)
    y = (x1 * 0.5 + np.random.normal(size=100, scale=10) > 30).astype(int)
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2})

    # estimate the model
    model = smf.logit(formula="y ~ x1 + x2", data=df).fit()
    model.summary()
    pred = predict_ci(model, df)

    from plotnine import aes, geom_line, ggplot
    pdat = pred.assign(x1=x1)
    (
        ggplot(pdat, aes(x="x1"))
        + geom_line(aes(y="prediction"))
        + geom_line(aes(y="2.5%"), linetype="dashed")
        + geom_line(aes(y="97.5%"), linetype="dashed")
    )
    """

    if conf < 0 or conf > 1:
        raise ValueError(
            "Confidence level (conf) must be a numeric value between 0 and 1"
        )

    if alpha is not None:
        raise ValueError(
            "The alpha argument has been deprecated. Use the confidence level (conf) instead (1-alpha)."
        )

    # generate predictions
    prediction = fitted.predict(df)

    # set up the data in df in the same was as the exog data
    # that is part of fitted.model.exog
    # use a fake response variable
    df = df.assign(__rvar__=1).copy()
    form = "__rvar__ ~ " + fitted.model.formula.split("~", 1)[1]
    exog = smf.logit(formula=form, data=df).exog

    low, high = [(1.0 - conf) / 2.0, (1.0 - (1.0 - conf) / 2.0)]
    Xb = np.dot(exog, fitted.params)
    se = np.sqrt((exog.dot(fitted.cov_params()) * exog).sum(-1))
    is_glm = isinstance(fitted, sm.genmod.generalized_linear_model.GLMResultsWrapper)
    if not is_glm and isinstance(fitted, sm.regression.linear_model.RegressionResultsWrapper):
        # R's predict.lm: t distribution with the residual df (a GLM's
        # wrapper subclasses the OLS one, so check it first)
        me = stats.t.ppf(high, fitted.df_resid) * se
    else:
        # GLM: normal quantile on the link scale (R's predict.glm)
        me = stats.norm.ppf(high) * se

    if isinstance(fitted, sm.genmod.generalized_linear_model.GLMResultsWrapper):
        return pd.DataFrame(
            {
                "prediction": prediction,
                f"{low * 100:.2f}%": expit(Xb - me),
                f"{high * 100:.2f}%": expit(Xb + me),
            }
        )
    elif isinstance(fitted, sm.regression.linear_model.RegressionResultsWrapper):
        return pd.DataFrame(
            {
                "prediction": prediction,
                f"{low * 100:.2f}%": Xb - me,
                f"{high * 100:.2f}%": Xb + me,
            }
        )


def nobs_dropped(obj):
    if hasattr(obj, "nobs_dropped") and obj.nobs_dropped > 0:
        return f" ({obj.nobs_dropped:,.0f} obs. dropped)"
    else:
        return ""


def model_fit(fitted, dec: int = 3, prn: bool = True) -> str | pd.DataFrame:
    """
    Compute various model fit statistics for a fitted linear or logistic regression model

    Parameters
    ----------
    fitted : statmodels ols or glm object
        Regression model fitted using statsmodels
    dec : int
        Number of decimal places to use in rounding
    prn : bool
        If True, print output, else return a Pandas dataframe with the results

    Returns
    -------
        If prn is True, print output, else return a Pandas dataframe with the results
    """
    glm = isinstance(fitted, sm.genmod.generalized_linear_model.GLMResultsWrapper)
    if hasattr(fitted, "df_resid") and not glm:  # a GLM's nobs is glm_nobs
        weighted_nobs = (
            fitted.df_resid + fitted.df_model + int(hasattr(fitted.params, "Intercept"))
        )
        if weighted_nobs > fitted.nobs:
            fitted.nobs = weighted_nobs
    mfit_dct, model_type = get_mfit(fitted)
    if not mfit_dct:
        return "Only linear and logistic regression models are currently supported."

    mfit = pd.DataFrame(mfit_dct)

    if prn:
        if model_type == "logistic":
            output = f"""Pseudo R-squared (McFadden): {mfit.pseudo_rsq_mcf.values[0].round(dec)}
Pseudo R-squared (McFadden adjusted): {mfit.pseudo_rsq_mcf_adj.values[0].round(dec)}
Area under the RO Curve (AUC): {mfit.AUC.values[0].round(dec)}
Log-likelihood: {mfit.log_likelihood.values[0].round(dec)}, AIC: {mfit.AIC.values[0].round(dec)}, BIC: {mfit.BIC.values[0].round(dec)}
Chi-squared: {mfit.chisq.values[0].round(dec)}, df({mfit.chisq_df.values[0]}), p.value {format_pval(mfit.chisq_pval.values[0], dec)}
Nr obs: {mfit.nobs.values[0]:,.0f}{nobs_dropped(fitted)}"""
        elif model_type == "regression":
            output = f"""R-squared: {mfit.rsq.values[0].round(dec)}, Adjusted R-squared: {mfit.rsq_adj.values[0].round(dec)}
F-statistic: {mfit.fvalue[0].round(dec)} df({mfit.ftest_df_model.values[0]:.0f}, {mfit.ftest_df_resid.values[0]:.0f}), p.value {format_pval(mfit.ftest_pval.values[0], dec)}
Nr obs: {mfit.nobs.values[0]:,.0f}{nobs_dropped(fitted)}"""
        else:
            output = "Model type not supported"
        return output
    else:
        return mfit


def coef_plot(
    fitted,
    alpha: float = 0.05,
    intercept: bool = False,
    incl: str = None,
    excl: list = [],
    figsize: tuple = None,
):
    """
    Coefficient plot

    Parameters
    ----------
    fitted : A fitted linear regression model
    alpha : float
        Significance level
    intercept : bool
        Include intercept in coefficient plot (True or False)
    incl : str or list of strings
        Variables to include in the coefficient plot. All will be included by default
    excl : str or list of strings
        Variables to exclude from the coefficient plot. None are excluded by default

    Returns
    -------
    plotnine.ggplot
        Coefficient plot
    """
    # R's coefficient order (r_coef_order), top to bottom
    df = fitted.conf_int(alpha=alpha).loc[r_coef_order(fitted)]
    df.index.name = None
    df = df.reset_index().iloc[::-1]
    df["coefficient"] = fitted.params[df["index"]].dropna().values
    # columns dropped for perfect multicollinearity have no estimate (R: NA)
    df = df[~df["index"].isin(getattr(fitted, "aliased", []))]

    if not intercept:
        df = df.query('index != "Intercept"')

    if incl is not None:
        incl = ifelse(isinstance(incl, str), [incl], incl)
        rx = "(" + "|".join([f"^\b{v}|^{v}\\[" for v in incl]) + ")"
        incl = df["index"].str.match(rf"{rx}")
        if intercept:
            incl[0] = True
        df = df[incl]

    if len(excl) > 0 and excl is not None:
        excl = ifelse(isinstance(excl, str), [excl], excl)
        rx = "(" + "|".join([f"^\b{v}|^{v}\\[" for v in excl]) + ")"
        excl = df["index"].str.match(rf"{rx}")
        if intercept:
            excl[0] = False
        df = df[~excl]

    low, high = [100 * alpha / 2, 100 * (1 - (alpha / 2))]
    df.columns = ["index", f"{low}%", f"{high}%", "coefficient"]

    # Add columns for error bar bounds
    df["xmin"] = df[f"{low}%"]
    df["xmax"] = df[f"{high}%"]
    df["index"] = df["index"].str.replace("[T.", "[")

    # Create ordered categorical for y-axis (maintain row order)
    df["index"] = pd.Categorical(
        df["index"], categories=df["index"].tolist(), ordered=True
    )

    return (
        ggplot(df, aes(x="coefficient", y="index"))
        + geom_vline(xintercept=0, linetype="dashdot", color=REF)
        + geom_errorbarh(aes(xmin="xmin", xmax="xmax"), height=0.2, color=LINE)
        + geom_point(color=LINE)
        + labs(x="Coefficient", y="")
        + theme_pyrsm()
    )


def coef_ci(fitted, alpha: float = 0.05, intercept: bool = True, dec: int = 3):
    """
    Confidence interval for coefficient from linear regression

    Parameters
    ----------
    fitted : A fitted linear regression model
    alpha : float
        Significance level
    intercept : bool
        Include intercept in the output (True or False)
    dec : int
        Number of decimal places to use in rounding

    Returns
    -------
    Pandas dataframe with regression coefficients and confidence intervals
    """

    # R's coefficient order (r_coef_order)
    order = r_coef_order(fitted)
    pvalues = fitted.pvalues[order]
    df = pd.DataFrame({"coefficient": fitted.params[order]})
    aliased = list(getattr(fitted, "aliased", []))

    low, high = [round(100 * alpha / 2, 4), round(100 * (1 - (alpha / 2)), 4)]
    df[[f"{low:g}%", f"{high:g}%"]] = fitted.conf_int(alpha=alpha).loc[order].values

    if dec is None:
        df["p.values"] = format_pvals(pvalues, 3)
    else:
        df = df.round(dec)
        df["p.values"] = format_pvals(pvalues, dec)

    df["  "] = sig_stars(pvalues.values)
    if intercept is False:
        df = df[df.index != "Intercept"]

    return df[~df.index.isin(aliased)]


def evalreg(df, rvar: str, pred: str, dec: int = 3):
    """
    Evaluate regression models. Calculates R-squared, MSE, and MAE

    Parameters
    ----------
    df : DataFrame (polars or pandas) or a dictionary of DataFrames with keys to show results for
        multiple model predictions and datasets (training and test)
    rvar : str
        Name of the response variable column in df
    pred : str
        Name of the column, of list of column names, in df with model predictions
    dec : int
        Number of decimal places to use in rounding

    Returns
    -------
    pl.DataFrame
        Polars DataFrame with evaluation metrics
    """

    dct = ifelse(isinstance(df, dict), df, {"All": df})
    pred = ifelse(isinstance(pred, str), [pred], pred)

    def calculate_metrics(key, dfm, pm):
        dfm = check_dataframe(dfm)
        n = dfm.height
        y_true = dfm[rvar].to_numpy()
        y_pred = dfm[pm].to_numpy()
        return pl.DataFrame(
            {
                "Type": [key],
                "predictor": [pm],
                "n": [n],
                "r2": [metrics.r2_score(y_true, y_pred)],
                "mse": [metrics.mean_squared_error(y_true, y_pred)],
                "mae": [metrics.mean_absolute_error(y_true, y_pred)],
            }
        )

    result = pl.concat(
        [calculate_metrics(key, val, p) for key, val in dct.items() for p in pred]
    )
    # Round numeric columns
    numeric_cols = [c for c in result.columns if result[c].dtype == pl.Float64]
    return result.with_columns([pl.col(c).round(dec) for c in numeric_cols])


def _fit_line(method: str):
    """A dashed fit line (``method`` is "lm" or "loess") in the reference color."""
    return geom_smooth(
        method=smooth_method(method), se=False, color=REF, linetype="dashdot", size=0.75
    )


def other_level(rv, lev) -> str | None:
    """The response level that is not ``lev`` (``No`` for ``Yes``), when the
    response has exactly two levels; else None."""
    if rv is None or lev is None:
        return None
    levels = [str(v) for v in rv.drop_nulls().unique(maintain_order=True).to_list()]
    rest = [v for v in levels if v != str(lev)]
    return rest[0] if len(rest) == 1 else None


def kept_rows(data: pl.DataFrame, columns: list[str]) -> np.ndarray:
    """Which rows of ``data`` have no missing value (null or NaN) in
    ``columns`` (the rows a model is estimated on)."""
    return data.select(complete_rows(data, columns)).to_series().to_numpy()


def drop_missing_rows(pred_data: pl.DataFrame, evar: list[str]):
    """``pred_data`` without the rows that miss an explanatory value (null or
    NaN), as R's predict_model (``na.omit``), and which rows were kept (None
    when every row was complete)."""
    keep = kept_rows(pred_data, [c for c in evar if c in pred_data.columns])
    if keep.all():
        return pred_data, None
    return pred_data.filter(pl.Series(keep)), keep


def on_prediction_rows(pred: pl.DataFrame, full: pl.DataFrame, keep: np.ndarray | None) -> pl.DataFrame:
    """Predictions for the complete rows (``pred``) on every row of ``full``:
    its columns as they were and the prediction columns empty on the rows that
    were left out (``predict(..., drop_missing=False)``)."""
    if keep is None:
        return pred
    idx = np.flatnonzero(keep)
    cols = []
    for c in pred.columns:
        if c in full.columns:
            cols.append(full.get_column(c))
        else:
            s = pred.get_column(c)
            cols.append(pl.Series(c, [None] * full.height, dtype=s.dtype).scatter(idx, s))
    return pl.DataFrame(cols)


def on_all_rows(values, kept: np.ndarray | None) -> pl.Series:
    """``values`` (one per estimation row) placed back on the rows of the data
    the model was given; rows dropped for missing values stay empty."""
    values = np.asarray(values, dtype=float)
    if kept is None or len(kept) == len(values):
        return pl.Series("residuals", values)
    out = np.full(len(kept), np.nan)
    out[kept] = values
    return pl.Series("residuals", out).fill_nan(None)


def estimation_rows(data: pl.DataFrame, fitted) -> pl.DataFrame:
    """The rows of ``data`` a statsmodels formula fit was estimated on, R's
    model frame: rows with a missing response or explanatory value left out.
    The fit's row labels are those rows' positions in ``data``."""
    return data[np.asarray(fitted.model.data.row_labels, dtype=int)]


def fit_on_rows(values, fitted, n: int) -> pl.Series:
    """``values`` of a statsmodels fit (one per estimation row) placed on the
    ``n`` rows of the data the model was given; rows dropped for missing values
    stay empty. The fit's row labels are those rows' positions."""
    kept = np.zeros(n, dtype=bool)
    kept[np.asarray(fitted.model.data.row_labels, dtype=int)] = True
    return on_all_rows(values, kept)


def ml_residuals(model) -> pl.Series:
    """Actual minus predicted for a machine learning model, on its estimation
    data: the response (1 for the chosen level, 0 otherwise, in
    classification) minus the prediction (the probability of that level).
    A random forest uses its out-of-bag predictions."""
    actual = model.data.get_column(model.rvar).cast(pl.Float64).to_numpy()
    pred = model.predict().get_column("prediction").cast(pl.Float64).to_numpy()
    return on_all_rows(actual - pred, getattr(model, "_kept_rows", None))


def ml_dashboard(
    actual,
    pred,
    mod_type: str,
    lev: str | None = None,
    other: str | None = None,
    nobs: int = 1000,
    figsize=None,
):
    """
    The diagnostics dashboard of a machine learning model: the logistic
    regression dashboard (calibration, ROC, gains, predicted probabilities by
    outcome) for classification, the linear regression dashboard for
    regression.

    Parameters
    ----------
    actual : the response on the estimation data (0/1 in classification)
    pred : the model's predictions for those rows
    mod_type : "classification" or "regression"
    lev, other : labels of the two outcomes (classification)
    nobs : rows sampled for the regression dashboard (-1 for all)
    """
    from types import SimpleNamespace

    actual = np.asarray(actual, dtype=float)
    pred = np.asarray(pred, dtype=float)
    obj = SimpleNamespace(fittedvalues=pl.Series(pred), model={"endog": actual})
    if mod_type == "classification":
        return logit_dashboard(obj, lev=lev, other=other, figsize=figsize or (10, 9))
    obj.resid = pl.Series(actual - pred)
    return reg_dashboard(obj, nobs=nobs)


def corr_plot(data: pl.DataFrame, nobs: int = 1000, figsize=None):
    """
    The correlation plot of a model's variables: ``rsm.basics.correlation``'s
    plot, as the Basics > Correlation tool draws it

    Every column is kept. With a categorical column the correlations are
    heterogeneous (polychoric for two categorical variables, polyserial for a
    numeric and a categorical one), as Basics > Correlation does with "Adjust
    for categorical variables"; otherwise they are Pearson correlations.

    Parameters
    ----------
    data : polars DataFrame with the response and explanatory variables
    nobs : int
        Number of rows sampled for the scatter plots (-1 for all).
    figsize : tuple, optional
    """
    from pyrsm.basics.correlation import correlation

    data = data.with_columns(
        [pl.col(c).cast(pl.String) for c, t in data.schema.items() if t == pl.Boolean]
    )
    categorical = any(
        t == pl.String or isinstance(t, (pl.Categorical, pl.Enum)) for t in data.dtypes
    )
    method = "polychoric" if categorical else "pearson"
    return correlation(data, vars=list(data.columns), method=method).plot(
        nobs=nobs, figsize=figsize
    )


def reg_dashboard(fitted, nobs: int = 1000, lines: list[str] | None = None):
    """
    Plot regression residual dashboard

    Parameters
    ----------
    fitted : Object with fitted values and residuals
    nobs: int
        Number of observations to use for plots.
        Set to None or -1 to plot all values.
        The Residuals vs Order plot will only be valid
        if all observations are plotted
    lines : list[str] or None
        None keeps the default linear fit lines. Otherwise the lines to add,
        as in Radiant: "line" adds a 45-degree line to the Actual vs Fitted
        and Q-Q plots and a linear fit to the residual plots; "loess" adds a
        local polynomial fit to the first three plots. ``[]`` adds none.
    """
    if hasattr(fitted.model, "endog"):
        endog = fitted.model.endog
    else:
        endog = fitted.model["endog"]

    data = pl.DataFrame(
        {
            "fitted": fitted.fittedvalues,
            "actual": endog,
            "resid": fitted.resid,
            "std_resid": fitted.resid / fitted.resid.std(),
            "order": np.arange(endog.shape[0]),
        }
    )

    if (nobs != -1 and nobs is not None) and (nobs < data.height):
        data = data.sample(nobs, seed=1234)

    default_lines = lines is None
    lines = [] if lines is None else list(lines)

    # Plot 1: Actual vs Fitted values
    p1 = (
        ggplot(data, aes(x="fitted", y="actual"))
        + geom_point(alpha=ALPHA, color=FILL)
        + labs(x="Fitted values", y="Actual values")
        + ggtitle("Actual vs Fitted values")
        + theme_pyrsm()
    )

    # Plot 2: Residuals vs Fitted values
    p2 = (
        ggplot(data, aes(x="fitted", y="resid"))
        + geom_point(alpha=ALPHA, color=FILL)
        + geom_hline(yintercept=0, linetype="dashed", color=REF)
        + labs(x="Fitted values", y="Residuals")
        + ggtitle("Residuals vs Fitted values")
        + theme_pyrsm()
    )

    # Plot 3: Residuals vs Row order
    p3 = (
        ggplot(data, aes(x="order", y="resid"))
        + geom_line(color=LINE)
        + geom_hline(yintercept=0, linetype="dashed", color=REF)
        + labs(x="Row order", y="Residuals")
        + ggtitle("Residuals vs Row order")
        + theme_pyrsm()
    )

    # Plot 4: Q-Q plot
    p4 = (
        ggplot(data, aes(sample="std_resid"))
        + stat_qq(color=LINE)
        + labs(x="Theoretical quantiles", y="Sample quantiles")
        + ggtitle("Normal Q-Q plot")
        + theme_pyrsm()
    )

    if default_lines:
        p1 = p1 + geom_smooth(method="lm", color=REF)
        p2 = p2 + geom_smooth(method="lm", color=REF)
        p4 = p4 + stat_qq_line(color=REF)
    else:
        if "line" in lines:
            p1 = p1 + geom_abline(linetype="dashdot", color=REF)
            p2 = p2 + _fit_line("lm")
            p3 = p3 + _fit_line("lm")
            p4 = p4 + stat_qq_line(color=REF, linetype="dashdot")
        if "loess" in lines:
            p1 = p1 + _fit_line("loess")
            p2 = p2 + _fit_line("loess")
            p3 = p3 + _fit_line("loess")

    # Plot 5: Histogram of residuals
    p5 = (
        ggplot(data, aes(x="resid"))
        + geom_histogram(fill=FILL, color="white", bins=30)
        + labs(x="Residuals", y="Count")
        + ggtitle("Histogram of residuals")
        + theme_pyrsm()
    )

    # Plot 6: Residuals vs Normal density
    p6 = (
        ggplot(data, aes(x="std_resid"))
        + geom_density(fill=FILL, alpha=ALPHA)
        + stat_function(fun=stats.norm.pdf, color=REF, size=1)
        + labs(x="Standardized residuals", y="Density")
        + ggtitle("Residuals vs Normal density")
        + theme_pyrsm()
    )

    # Compose into 3x2 grid and set figure size
    dashboard = (p1 | p2) / (p3 | p4) / (p5 | p6) + theme(figure_size=(10, 12))
    return dashboard


def logit_dashboard_data(fitted, qnt: int = 10) -> dict[str, pl.DataFrame | float]:
    """
    The numbers behind ``logit_dashboard``.

    Parameters
    ----------
    fitted : statsmodels GLM (Binomial) results, as stored on ``pyrsm.model.logistic``
    qnt : int
        Number of predicted-probability bins for the calibration and gains views.

    Returns
    -------
    dict with
        calibration : per bin, mean predicted probability, observed rate and n
        roc : false and true positive rates per threshold
        gains : cumulative share of observations vs cumulative share of positives
        predictions : predicted probability and actual outcome per observation
        auc : area under the ROC curve
    """
    if hasattr(fitted.model, "endog"):
        actual = np.asarray(fitted.model.endog, dtype=float)
    else:
        actual = np.asarray(fitted.model["endog"], dtype=float)
    pred = np.asarray(fitted.fittedvalues, dtype=float)
    df = pl.DataFrame({"pred": pred, "actual": actual})

    # Calibration: bins of (roughly) equal size by predicted probability.
    ranks = df["pred"].rank(method="ordinal").to_numpy()
    bins = np.minimum((ranks - 1) * qnt // len(ranks), qnt - 1).astype(int) + 1
    calibration = (
        df.with_columns(pl.Series("bin", bins))
        .group_by("bin")
        .agg(
            pl.col("pred").mean().alias("predicted"),
            pl.col("actual").mean().alias("observed"),
            pl.len().alias("n"),
        )
        .sort("bin")
    )

    fpr, tpr, _ = metrics.roc_curve(actual, pred)
    roc = pl.DataFrame({"fpr": fpr, "tpr": tpr})
    auc_value = float(metrics.roc_auc_score(actual, pred))

    # Cumulative gains: contact the highest predicted probabilities first.
    order = np.argsort(-pred, kind="stable")
    cum_pos = np.cumsum(actual[order])
    cuts = np.ceil(np.arange(1, qnt + 1) * len(order) / qnt).astype(int) - 1
    gains = pl.concat(
        [
            pl.DataFrame({"cum_prop": [0.0], "cum_gains": [0.0]}),
            pl.DataFrame(
                {
                    "cum_prop": (cuts + 1) / len(order),
                    "cum_gains": cum_pos[cuts] / max(cum_pos[-1], 1.0),
                }
            ),
        ]
    )
    return {
        "calibration": calibration,
        "roc": roc,
        "gains": gains,
        "predictions": df,
        "auc": auc_value,
    }


def logit_dashboard(
    fitted, lev: str | None = None, qnt: int = 10, figsize=(10, 9), other: str | None = None
):
    """
    Diagnostic dashboard for a binary classifier (logistic regression)

    The four views applied analytics uses to decide whether a classifier can be
    relied on: are the probabilities calibrated, does the model rank well
    (ROC/AUC), how much of the response does targeting the top of the list
    capture (cumulative gains), and how well do the predicted probabilities
    separate the two outcomes.

    Parameters
    ----------
    fitted : statsmodels GLM (Binomial) results
    lev : str, optional
        Label for the positive outcome in the legend.
    qnt : int
        Number of predicted-probability bins for the calibration and gains views.
    figsize : tuple
        Figure size of the composed dashboard.
    other : str, optional
        Label for the other outcome (e.g. ``No``); ``not <lev>`` when not given.
    """
    d = logit_dashboard_data(fitted, qnt=qnt)
    positive = str(lev) if lev is not None else "1"
    negative = str(other) if other is not None else f"not {positive}"
    unit = scale_x_continuous(limits=(0, 1))
    unit_y = scale_y_continuous(limits=(0, 1))

    p1 = (
        ggplot(d["calibration"], aes(x="predicted", y="observed"))
        + geom_abline(intercept=0, slope=1, linetype="dashed", color=REF)
        + geom_line(color=LINE)
        + geom_point(color=LINE, size=2.5)
        + unit
        + unit_y
        + labs(x="Mean predicted probability", y="Observed rate")
        + ggtitle(f"Calibration ({qnt} bins)")
        + theme_pyrsm()
    )
    p2 = (
        ggplot(d["roc"], aes(x="fpr", y="tpr"))
        + geom_abline(intercept=0, slope=1, linetype="dashed", color=REF)
        + geom_line(color=LINE, size=1)
        + unit
        + unit_y
        + labs(x="False positive rate", y="True positive rate")
        + ggtitle(f"ROC curve (AUC = {d['auc']:.3f})")
        + theme_pyrsm()
    )
    p3 = (
        ggplot(d["gains"], aes(x="cum_prop", y="cum_gains"))
        + geom_abline(intercept=0, slope=1, linetype="dashed", color=REF)
        + geom_line(color=LINE)
        + geom_point(color=LINE)
        + unit
        + unit_y
        + labs(x="Share of observations targeted", y=f"Share of '{positive}' captured")
        + ggtitle("Cumulative gains")
        + theme_pyrsm()
    )
    preds = d["predictions"].with_columns(
        pl.when(pl.col("actual") == 1)
        .then(pl.lit(positive))
        .otherwise(pl.lit(negative))
        .cast(pl.Enum([positive, negative]))
        .alias("outcome")
    )
    p4 = (
        ggplot(preds, aes(x="pred", fill="outcome"))
        + geom_density(alpha=0.5)
        + unit
        + labs(x="Predicted probability", y="Density", fill="Actual")
        + ggtitle("Predicted probabilities by outcome")
        + theme_pyrsm()
        + theme(legend_position="bottom")
    )
    return (p1 | p2) / (p3 | p4) + theme(figure_size=figsize)


def sim_prediction(
    data: pd.DataFrame | pl.DataFrame,
    vary: list = [],
    nnv: int = 5,
    minq: float = 0,
    maxq: float = 1,
    text: list[str] | None = None,
) -> pl.DataFrame:
    """
    Simulate data for prediction

    Parameters
    ----------
    data : DataFrame (polars or pandas)
    vary : List of column names or Dictionary with keys and values to use
    nnv : int
        Number of values to use to simulate the effect of a numeric variable
    minq : float
        Quantile to use for the minimum value of numeric variables
    maxq : float
        Quantile to use for the maximum value of numeric variables
    text : list[str], optional
        Columns that were text in the data the model was given (and have since
        become an Enum in order of appearance). A tie for their most common
        value goes to the alphabetically first, as for a text column.

    Returns:
    ----------
    pl.DataFrame with values to use for prediction
    """
    # Convert to polars
    if isinstance(data, pd.DataFrame):
        data = pl.from_pandas(data)
    text_cols = set(text or [])

    def fix_value(col_name):
        col = data[col_name]
        if col.dtype.is_numeric():
            return col.mean()
        if col.dtype == pl.Boolean:
            # R's max_lfreq: TRUE when more than half the values are TRUE, so
            # an exact tie is FALSE (not the value that happens to come first)
            share = col.drop_nulls().cast(pl.Float64).mean()
            return bool(share is not None and share > 0.5)
        # most common value; a tie goes to the first tied value in R's order
        # for names(which.max(table(x))): the level order of an Enum (a
        # factor), alphabetical for text (table() sorts text), date order
        counts = col.drop_nulls().value_counts()
        best = counts["count"].max()
        tied = set(counts.filter(pl.col("count") == best)[col_name].to_list())
        if col.dtype.is_temporal():
            order = sorted(tied)
        elif col.dtype == pl.String or col_name in text_cols:
            order = r_text_order(tied)
        else:
            order = cat_levels(col)
        return next(v for v in order if v in tied)

    dct = {c: [fix_value(c)] for c in data.columns}

    if isinstance(vary, dict):
        # user provided values and ranges
        for key, val in vary.items():
            dct[key] = val
    else:
        # auto derived values and ranges
        vary = ifelse(isinstance(vary, str), [vary], vary)
        for v in vary:
            col = data[v]
            if col.dtype.is_numeric():
                nu = col.n_unique()
                if nu > 2:
                    min_val = col.quantile(minq)
                    max_val = col.quantile(maxq)
                    dct[v] = np.linspace(min_val, max_val, min([nu, nnv])).tolist()
                else:
                    dct[v] = [col.min(), col.max()]
            else:
                # Enum order (or order of appearance), not an arbitrary order
                dct[v] = cat_levels(col)

    # The grid keeps each column's type, except that an integer column holds
    # its mean (2000.94 square feet) or values typed for it (1500.5) as
    # numbers, as R does: it stays an integer column only when every value in
    # the grid is whole (casting would truncate 2000.94 to 2000).
    schema = {}
    for c in data.columns:
        dtype = data[c].dtype
        if dtype.is_integer() and not all(
            v is None or float(v).is_integer() for v in dct[c]
        ):
            dtype = pl.Float64
        schema[c] = dtype

    # Rows in the order of R's expand.grid: the first variable varied changes
    # fastest (product() changes the last fastest, so the varied columns go in
    # reverse); the columns keep the data's order
    varied = [c for c in vary if c in dct]
    order = [c for c in dct if c not in varied] + varied[::-1]
    return expand_grid({c: dct[c] for c in order}, schema).select(list(dct))


def scatter_plot(
    fitted,
    df,
    nobs: int = 1000,
    figsize: tuple = None,
    resid=False,
    lines: list[str] | None = None,
) -> None:
    """
    Scatter plot of explanatory and response variables from a fitted regression

    Parameters
    ----------
    fitted : A fitted linear regression model
    df : DataFrame (polars or pandas)
        Data frame with explanatory and response variables
    nobs : int
        Number of observations to use for the scatter plots. The default
        value is 1,000. To use all observations in the plots, use nobs=-1
    figsize : tuple
        A tuple that determines the figure size (ignored, kept for compatibility)
    resid : bool
        If True, use residuals as the response variable
    lines : list[str] or None
        For numeric explanatory variables: "line" adds a linear fit, "loess"
        a local polynomial fit, and "jitter" jitters the points
    """
    lines = list(lines or [])
    # Convert to polars
    if isinstance(df, pd.DataFrame):
        df = pl.from_pandas(df)

    exog_names = extract_evars(fitted.model, df.columns)

    if resid:
        endog_name = "residuals"
        if df.height != len(fitted.resid):
            raise ValueError(
                "The number of observations in the fitted model and the data frame must be the same"
            )
        df = df.select(exog_names).with_columns(pl.Series(endog_name, fitted.resid))
    else:
        endog_name = extract_rvar(fitted.model, df.columns)
        df = df.select([endog_name] + exog_names)

    if nobs < df.height and nobs != np.inf and nobs != -1:
        df = df.sample(nobs, seed=1234)

    plots = []
    for exog_name in exog_names:
        col = df[exog_name]
        if col.dtype.is_numeric():
            # Scatter plot for numeric variables
            points = (
                geom_jitter(alpha=ALPHA, color=FILL, width=0.2, height=0)
                if "jitter" in lines
                else geom_point(alpha=ALPHA, color=FILL)
            )
            p = (
                ggplot(df, aes(x=exog_name, y=endog_name))
                + points
                + labs(x=exog_name, y=endog_name)
                + theme_pyrsm()
            )
            if "line" in lines:
                p = p + _fit_line("lm")
            if "loess" in lines:
                p = p + _fit_line("loess")
        else:
            # Jitter plot for categorical variables with mean lines
            # means_df = df.group_by(exog_name).agg(pl.col(endog_name).mean().alias("mean"))
            pl_mean = lambda x: x.mean()

            p = (
                ggplot(df, aes(x=exog_name, y=endog_name))
                + geom_jitter(alpha=ALPHA, width=0.2, color=FILL)
                + stat_summary(
                    fun_y=pl_mean,
                    fun_ymin=pl_mean,
                    fun_ymax=pl_mean,
                    geom="crossbar",
                    color=REF,
                    linetype="solid",
                    width=0.5,
                    size=0.8,
                    fatten=0,
                )
                + labs(x=exog_name, y=endog_name)
                + theme_pyrsm()
            )
        plots.append(p)

    # Compose plots into a grid (2 columns, 5 x 3 inches per plot)
    from pyrsm.plot_utils import compose_plots

    result = compose_plots(plots, ncol=2, width_per_col=5, height_per_row=3)

    return result


def residual_plot(
    fitted,
    df,
    nobs: int = 1000,
    figsize: tuple = None,
    lines: list[str] | None = None,
) -> None:
    """
    Plot of variables vs residuals

    Parameters
    ----------
    fitted : A fitted linear regression model
    nobs : int
        Number of observations to use for the scatter plots. The default
        value is 1,000. To use all observations in the plots, use nobs=-1
    figsize : tuple
        A tuple that determines the figure size. If None, size is
        determined based on the number of variables in the model
    """

    return scatter_plot(fitted, df, nobs=nobs, figsize=figsize, resid=True, lines=lines)


def influence_plot(fitted, figsize: tuple = None):
    """
    Influential observations: standardized residuals by observation, with the
    point size showing Cook's distance (as in Radiant)

    Observations with an absolute standardized residual below 1 are not shown,
    except the three with the largest Cook's distance, which are labeled with
    their row number. Dashed lines mark +/- 1 and +/- 3.

    Parameters
    ----------
    fitted : A fitted linear regression model

    Returns
    -------
    plotnine.ggplot
    """
    infl = fitted.get_influence()
    if hasattr(fitted, "resid_deviance"):
        # GLM: standardized deviance residuals (R's rstandard.glm)
        h = np.asarray(infl.hat_matrix_diag, dtype=float)
        std_resid = np.asarray(fitted.resid_deviance, dtype=float) / np.sqrt(1 - h)
    else:
        std_resid = np.asarray(infl.resid_studentized_internal, dtype=float)
    cooksd = np.asarray(infl.cooks_distance[0], dtype=float)
    index = np.arange(1, len(std_resid) + 1)
    top = set(np.argsort(-np.nan_to_num(cooksd, nan=-np.inf))[:3].tolist())
    is_top = np.array([i in top for i in range(len(index))])
    keep = (np.abs(std_resid) >= 1) | is_top
    df = pd.DataFrame(
        {
            "index": index[keep],
            "std_resid": std_resid[keep],
            "cooksd": cooksd[keep],
            "label": np.where(is_top[keep], index[keep].astype(str), ""),
        }
    )
    big = np.nanmax(np.abs(std_resid)) if len(std_resid) else 0
    lim = (min(-4.0, -big - 0.5), max(4.0, big + 0.7))
    return (
        ggplot(df, aes(x="index", y="std_resid"))
        + geom_hline(yintercept=[-3, -1, 1, 3], linetype="dashed", color=REF, size=0.4)
        + geom_point(aes(size="cooksd"), alpha=0.5, color=LINE)
        + geom_text(aes(label="label"), nudge_y=0.35, size=9)
        + scale_y_continuous(breaks=list(range(-4, 5)), limits=lim)
        + labs(
            title="Influential observations",
            x="Observation index",
            y="Standardized residuals",
            size="Cook's distance",
        )
        + theme_pyrsm()
    )


def cross_validation(
    mlobj,
    name,
    param_grid,
    scoring=None,
    prn=True,
    directory="cv-objects",
    n_splits=5,
    n_jobs=2,
    verbose=1,
    random_state=1234,
):
    """
    Use cross-validation to find the best hyper parameters for a machine learning model. This function can be used with the pyrsm package to automatically save the cross-validation object to a file and load it if it already exists.

    Parameters
    ----------
    mlobj: An object created by the pyrsm package with a fitted machine learning model
    name: str
        Name of the model to use in the file name for the cross-validation object. Most likely the same as the name of the model object
    param_grid: dict
        Dictionary with parameters to use for cross-validation
    scoring: dict
        Dictionary with scoring metrics to use for cross-validation. Defaults to {"r2": "r2", "rmse": "neg_root_mean_squared_error"} for regression and {"AUC": "roc_auc", "accuracy": "accuracy"} for classification
    prn : bool
        If True print output from cross-validation
    directory : str
        Directory to save the cross-validation object. Defaults to "cv-objects"
    n_splits : int
        Number of splits to use in cross validation. Defaults to 5.
    n_jobs : int
        Number of just to start to run the cross validation. Defaults to 2.
    random_state : int:
        Random seed to use. Defaults to 1234.

    Returns:
        cv: An sklearn GridSearchCV object
    """

    if not hasattr(mlobj, "mod_type"):
        raise ValueError("mlobj must be a pyrsm object")
    if not hasattr(mlobj, "fitted"):
        raise ValueError("mlobj must be a pyrsm object with a fitted model")
    if not hasattr(mlobj, "data_onehot"):
        raise ValueError("mlobj must be a pyrsm object with data_onehot")

    if mlobj.mod_type == "classification":
        kfolds = StratifiedKFold(
            n_splits=n_splits, shuffle=True, random_state=random_state
        )
        if scoring is None:
            scoring = {"AUC": "roc_auc", "accuracy": "accuracy"}
    elif mlobj.mod_type == "regression":
        kfolds = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        if scoring is None:
            scoring = {"r2": "r2", "rmse": "neg_root_mean_squared_error"}
    else:
        raise ValueError("mlobj must be a pyrsm object with a fitted model")

    refit = list(scoring.keys())[0]

    cv_file = f"{directory}/{name}-cross-validation-object.pkl"
    if os.path.exists(cv_file):
        cv = load_state(cv_file)["cv"]
    else:
        rvar = mlobj.rvar
        if hasattr(mlobj, "data_std"):
            # mlp: the raw data and a network that standardizes inside every fit,
            # so each fold is scaled by its own training rows and regression
            # scores are in the response's units
            from pyrsm.model.mlp import fold_scaled_data

            X, y, estimator = fold_scaled_data(mlobj)
        else:
            X = mlobj.data_onehot
            X = X.to_pandas() if hasattr(X, "to_pandas") else X
            y = mlobj.data.get_column(rvar).to_pandas() if hasattr(mlobj.data, "get_column") else mlobj.data[rvar]
            estimator = mlobj.fitted
        cv = GridSearchCV(
            estimator,
            param_grid=param_grid,
            scoring=scoring,
            cv=kfolds,
            n_jobs=n_jobs,
            refit=refit,
            verbose=verbose,
        ).fit(X, y)
        if not os.path.exists(directory):
            os.mkdir(directory)
        save_state({"cv": cv}, cv_file)

    if prn:
        print("The best parameters are:", cv.best_params_)
        print("The best model fit score is:", cv.best_score_)
        print(
            "The GirdSearchCV model fit estimates:\n",
            pd.DataFrame(cv.cv_results_).sort_values(f"rank_test_{refit}").head(),
        )

    return cv


# %%


def _r_format_column(values: list, digits: int = 5) -> list[str]:
    """Format a numeric column the way R's ``print.anova`` does.

    ``zapsmall`` to ``digits``, then R's ``formatReal``: fixed notation unless
    it would be wider than scientific notation, at most ``digits``
    significant digits.
    """
    import math

    finite = [v for v in values if v is not None and math.isfinite(v)]
    if not finite:
        return ["" for _ in values]
    # print.anova zaps each column first: zapsmall(x, digits)
    mx = max(abs(v) for v in finite)
    if mx > 0:
        # R (>= 4.4) zapsmall: round(x, max(0, digits - log10(mx))), the
        # fractional number of places itself rounded to the nearest integer
        places = int(math.floor(max(0.0, digits - math.log10(mx)) + 0.5))
        values = [None if v is None or not math.isfinite(v) else round(v, places) for v in values]
        finite = [v for v in values if v is not None]
    neg = any(v < 0 for v in finite)
    sig, left, right, wide_exp = [], [], [], False
    for v in finite:
        if v == 0:
            sig.append(1), left.append(1), right.append(0)
            continue
        mant, exp = f"{abs(v):.{digits - 1}e}".split("e")
        exp = int(exp)
        wide_exp = wide_exp or abs(exp) >= 100
        s = len(mant.replace(".", "").rstrip("0")) or 1
        sig.append(s)
        left.append(max(1, exp + 1))
        right.append(max(0, s - 1 - exp))
    rgt = max(right)
    fixed_width = neg + max(left) + (rgt + 1 if rgt > 0 else 0)
    mf = max(sig) - 1
    sci_width = neg + (mf + 1 if mf > 0 else 0) + 1 + (5 if wide_exp else 4)
    out = []
    for v in values:
        if v is None or not math.isfinite(v):
            out.append("")
        elif fixed_width <= sci_width:
            out.append(f"{v:.{rgt}f}")
        else:
            out.append(f"{v:.{mf}e}")
    return out


def _r_formula_lines(formula: str, width: int = 60) -> str:
    """Wrap a formula as R's ``deparse`` does: break after ``+`` past ``width``."""
    lhs, rhs = formula.split("~", 1)
    terms = [t.strip() for t in rhs.split("+")]
    lines, line = [], f"{lhs.strip()} ~ {terms[0]}"
    for term in terms[1:]:
        if len(line) + 3 > width:
            lines.append(line + " + ")
            line = "    " + term
        else:
            line += " + " + term
    lines.append(line)
    return "\n".join(lines)


def _step_block(label: str, aic: float, formula: str, columns: list[str], table: list | None) -> str:
    """One step of R's ``step()`` trace: header, formula and the AIC table.

    ``table`` rows are ``(label, *values, aic)`` with values for ``columns``;
    a ``Df`` column prints as integers, the rest as R's ``print.anova``.
    ``table=None`` is a step R takes without a table (dropping a term with
    zero df, i.e. an aliased one).
    """
    header = f"{label}:  AIC={float(f'{round(aic, 2):.7g}'):.7g}"
    if table is None:
        return f"{header}\n{_r_formula_lines(formula)}\n"
    labels = [row[0] for row in table]
    cols = []
    for i, name in enumerate([*columns, "AIC"]):
        values = [row[1 + i] for row in table]
        if name == "Df":
            cols.append((name, ["" if v is None else str(int(round(v))) for v in values]))
        else:
            cols.append((name, _r_format_column(values)))
    lw = max(len(x) for x in labels)
    widths = [max(len(h), *(len(v) for v in vals)) for h, vals in cols]
    out = [" " * lw + "".join(" " + h.rjust(w) for (h, _), w in zip(cols, widths))]
    for i, lab in enumerate(labels):
        out.append(
            lab.ljust(lw)
            + "".join(" " + vals[i].rjust(w) for (_, vals), w in zip(cols, widths))
        )
    return f"{header}\n{_r_formula_lines(formula)}\n\n" + "\n".join(out)


def _step_record(label: str, aic: float, formula: str, columns: list[str], table: list) -> dict:
    """One step of the stepwise trace as data: what ``_step_block`` prints.

    ``rows`` are ``{"term": "- carat", <column>: value, ..., "AIC": value}``
    with raw numbers (None where R prints nothing), ordered by AIC.
    """
    names = [*columns, "AIC"]
    return {
        "label": label,
        "aic": float(aic),
        "formula": formula,
        "columns": names,
        "rows": [
            {"term": row[0], **{n: (None if v is None else float(v)) for n, v in zip(names, row[1:])}}
            for row in table
        ],
    }


def step_select(
    *,
    full_fit,
    formula: str,
    rvar: str,
    direction: str,
    pdf,
    fit_formula,
    aic,
    stats,
    columns: list[str],
) -> dict:
    """
    Stepwise selection by AIC as R's ``step()``, with its printed trace

    Parameters
    ----------
    full_fit : statsmodels results
        The model with every candidate term (the upper scope)
    formula : str
        Its formula, in the order the student listed the terms
    direction : str
        "backward" (start from the full model), "forward" or "both" (start
        from the intercept-only model)
    pdf : pandas DataFrame
        Estimation data; every model is fit on the rows complete for the full model
    fit_formula : callable
        ``fit_formula(formula, pdf)`` -> fitted results
    aic : callable
        ``aic(fit)`` -> R's ``extractAIC`` for the model type
    stats : callable
        ``stats(fit, base)`` -> values for ``columns``; ``base`` is None for
        the ``<none>`` row, else the current model the change starts from
    columns : list[str]
        Table columns before AIC, e.g. ["Df", "Sum of Sq", "RSS"] (lm) or
        ["Df", "Deviance"] (glm)

    Returns
    -------
    dict with formula, fit, current terms, removed, added, the trace (text)
    and the steps (the trace as data, see ``_step_record``)
    """
    design = full_fit.model.data.design_info
    has_intercept = any(len(t.factors) == 0 for t in design.terms)

    # Terms in R's order: by degree, then as the student listed them.
    rhs = [t.strip() for t in formula.split("~", 1)[1].split("+")]
    terms = [t for t in design.terms if len(t.factors) > 0]

    def position(name: str) -> int:
        return rhs.index(name) if name in rhs else len(rhs)

    terms.sort(key=lambda t: (len(t.factors), position(t.name())))
    upper = [t.name() for t in terms]
    factors = {t.name(): {f.name() for f in t.factors} for t in terms}

    rows = full_fit.model.data.row_labels
    if rows is not None and len(rows) < len(pdf):
        pdf = pdf.loc[rows]

    degree = {t.name(): len(t.factors) for t in terms}

    def formula_for(keep: list[str]) -> str:
        # R's update() appends an added term; terms() then orders by degree
        keep = sorted(keep, key=lambda t: degree[t])
        rhs_ = " + ".join(keep) if keep else "1"
        if not has_intercept:
            rhs_ += " - 1"
        return f"{rvar} ~ {rhs_}"

    def droppable(t: str, current: list[str]) -> bool:
        return not any(factors[t] < factors[o] for o in current if o != t)

    def addable(t: str, current: list[str]) -> bool:
        return all(o in current for o in upper if factors[o] < factors[t])

    current = list(upper) if direction == "backward" else []
    fit = fit_formula(formula_for(current), pdf)
    fit_aic = aic(fit)
    removed: list[str] = []
    added: list[str] = []
    trace: list[str] = []
    steps: list[dict] = []
    label = "Start"
    while True:
        table = [("<none>", *stats(fit, None), fit_aic, current)]
        if direction in ("backward", "both"):
            for t in current:
                if droppable(t, current):
                    keep = [x for x in current if x != t]
                    f = fit_formula(formula_for(keep), pdf)
                    table.append((f"- {t}", *stats(f, fit), aic(f), keep))
            # R's step(): a term whose removal changes no df (its columns
            # were dropped as aliased) goes first, the last such term in
            # model order, without printing a table.
            zero = [r for r in table[1:] if r[1] is not None and round(r[1]) == 0]
            if zero:
                trace.append(_step_block(label, fit_aic, r_label(formula_for(current)), columns, None))
                label = "Step"
                removed.append(zero[-1][0][2:])
                current = zero[-1][-1]
                fit = fit_formula(formula_for(current), pdf)
                fit_aic = aic(fit)
                continue
        if direction in ("forward", "both"):
            for t in upper:
                if t not in current and addable(t, current):
                    keep = current + [t]
                    f = fit_formula(formula_for(keep), pdf)
                    table.append((f"+ {t}", *stats(f, fit), aic(f), keep))
        # R drops rows with zero df (adding an aliased term changes nothing)
        table = [table[0]] + [r for r in table[1:] if r[1] is None or round(r[1]) != 0]
        table.sort(key=lambda row: row[-2])
        rows = [(r_label(r[0]), *r[1:-1]) for r in table]
        trace.append(_step_block(label, fit_aic, r_label(formula_for(current)), columns, rows))
        steps.append(_step_record(label, fit_aic, r_label(formula_for(current)), columns, rows))
        label = "Step"
        best = table[0]
        if best[0] == "<none>" or best[-2] >= fit_aic - 1e-7:
            break
        changed = best[0][2:]
        (removed if best[0].startswith("-") else added).append(changed)
        current = best[-1]
        fit = fit_formula(formula_for(current), pdf)
        fit_aic = aic(fit)

    return {
        "formula": formula_for(current),
        "fit": fit,
        "current": current,
        "removed": removed,
        "added": added,
        "trace": "\n\n".join(trace),
        "steps": steps,
    }
