"""Behaviour that differed between polars 1.36 and 2.x, pinned for both.

pyrsm runs on both while the sites on sc2 move to polars 2 one at a time.
"""

import numpy as np
import polars as pl
import pytest

from pyrsm.eda.explore import explore
from pyrsm.model.model import get_dummies
from pyrsm.utils import expand_grid, quantile_bins, table2data

PCLASS = pl.Enum(["1st", "2nd", "3rd"])


def test_a_number_names_a_level_by_its_label_never_by_position():
    # polars 1.x cast the integer 1 to the second level ("2nd").
    with pytest.raises(ValueError, match="pclass = 1 is not one of its levels: 1st, 2nd, 3rd"):
        expand_grid({"pclass": [1]}, {"pclass": PCLASS})
    grid = expand_grid({"pclass": ["1st", "3rd"]}, {"pclass": PCLASS})
    assert grid["pclass"].to_list() == ["1st", "3rd"]
    assert grid.schema["pclass"] == PCLASS


def test_numeric_labels_accept_1_and_1_point_0():
    grid = expand_grid({"price": [1, 2.0, "3"]}, {"price": pl.Enum(["1", "2", "3"])})
    assert grid["price"].to_list() == ["1", "2", "3"]


def test_dummies_of_only_categorical_columns_keep_the_rows():
    # polars 2 gives pl.DataFrame() a fixed height of 0.
    df = pl.DataFrame({"sex": ["male", "female", "male"]})
    assert get_dummies(df).height == 3


def test_grouped_summary_is_identical_run_to_run():
    # A lazy collect() runs on the streaming engine in polars 2, where group
    # means can differ in the last digits between runs.
    rng = np.random.default_rng(42)
    df = pl.DataFrame(
        {
            "price": rng.uniform(100, 1000, 1000),
            "category": rng.choice(["A", "B", "C"], 1000),
        }
    )
    first = explore(df, cols=["price"], agg=["mean", "sd"], by="category")
    for _ in range(20):
        assert explore(df, cols=["price"], agg=["mean", "sd"], by="category").equals(first)


def test_a_grouping_variable_is_not_summarised_within_its_own_groups():
    df = pl.DataFrame({"price": [1.0, 2, 3, 4], "cut": ["Fair", "Good", "Fair", "Ideal"]})
    result = explore(df, cols=["price", "cut"], by="cut")
    assert result["variable"].unique().to_list() == ["price"]
    assert result.schema["mean"] == pl.Float64
    with pytest.raises(ValueError, match="also a grouping variable"):
        explore(df, cols=["cut"], by="cut")


def test_quantile_bins_are_right_closed_and_keep_nan_missing():
    bins = quantile_bins(pl.Series([1.0, 2, 3, 4, np.nan]), [2.0], 2)
    assert bins[:4].tolist() == [1, 1, 2, 2]
    assert np.isnan(bins[4])


def test_table2data_drops_rows_with_frequency_zero():
    df = pl.DataFrame({"a": ["x", "y", "z"], "f": [2, 0, 1]})
    assert table2data(df, "f")["a"].to_list() == ["x", "x", "z"]
