"""Plotting referendum results in pandas.

In short, we want to make beautiful map to report results of a referendum. In
some way, we would like to depict results with something similar to the maps
that you can find here:
https://github.com/x-datascience-datacamp/datacamp-assignment-pandas/blob/main/example_map.png

To do that, you will load the data as pandas.DataFrame, merge the info and
aggregate them by regions and finally plot them on a map using `geopandas`.
"""
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt


def load_data():
    """Load data from the CSV files referundum/regions/departments."""
    referendum = pd.read_csv("data/referendum.csv", sep=";", dtype=str)
    regions = pd.read_csv("data/regions.csv", dtype=str)
    departments = pd.read_csv("data/departments.csv", dtype=str)
    return referendum, regions, departments


def _normalize_dep_code(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip()
    # Pad 1-digit numeric dep codes: "1" -> "01"
    is_digit = s.str.fullmatch(r"\d+", na=False)
    s = s.where(~(is_digit & (s.str.len() == 1)), s.str.zfill(2))
    return s


def merge_regions_and_departments(regions, departments):
    """Merge regions and departments in one DataFrame.

    The columns in the final DataFrame should be:
    ['code_reg', 'name_reg', 'code_dep', 'name_dep']
    """
    reg = regions.copy().rename(
        columns={"code": "code_reg", "name": "name_reg"})
    dep = departments.copy().rename(
        columns={"code": "code_dep", "name": "name_dep"})

    if "code_reg" not in dep.columns:
        if "region_code" in dep.columns:
            dep = dep.rename(columns={"region_code": "code_reg"})
        elif "code_region" in dep.columns:
            dep = dep.rename(columns={"code_region": "code_reg"})
        elif "region" in dep.columns:
            dep = dep.rename(columns={"region": "code_reg"})

    dep["code_dep"] = _normalize_dep_code(dep["code_dep"])

    merged = pd.merge(
        dep, reg[["code_reg", "name_reg"]], on="code_reg", how="left")
    return merged[["code_reg", "name_reg", "code_dep", "name_dep"]]


def merge_referendum_and_areas(referendum, regions_and_departments):
    """Merge referendum and regions_and_departments in one DataFrame.

    You can drop the lines relative to DOM-TOM-COM departments, and the
    french living abroad, which all have a code that contains `Z`.

    DOM-TOM-COM departments are departements that are remote from metropolitan
    France, like Guadaloupe, Reunion, or Tahiti.
    """
    ref = referendum.copy()
    areas = regions_and_departments.copy()

    # Keep original 'Department code' and create normalized 'code_dep'
    ref["code_dep"] = _normalize_dep_code(ref["Department code"])
    areas["code_dep"] = _normalize_dep_code(areas["code_dep"])

    df = pd.merge(ref, areas, on="code_dep", how="inner")

    mask_z = df["code_dep"].str.contains("Z", na=False)
    df = df.loc[~mask_z].copy()

    # At this point the merge should be complete => no missing values
    return df


def compute_referendum_result_by_regions(referendum_and_areas):
    """Return a table with the absolute count for each region.

    The return DataFrame should be indexed by `code_reg` and have columns:
    ['name_reg', 'Registered', 'Abstentions', 'Null', 'Choice A', 'Choice B']
    """
    df = referendum_and_areas.copy()

    count_cols = ["Registered", "Abstentions", "Null", "Choice A", "Choice B"]
    for col in count_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    out = (
        df.groupby(["code_reg", "name_reg"], as_index=False)[count_cols]
        .sum()
        .set_index("code_reg")
    )
    return out[["name_reg"] + count_cols]


def plot_referendum_map(referendum_result_by_regions):
    """Plot a map with the results from the referendum.

    * Load the geographic data with geopandas from `regions.geojson`.
    * Merge these info into `referendum_result_by_regions`.
    * Use the method `GeoDataFrame.plot` to display the result map. The results
      should display the rate of 'Choice A' over all expressed ballots.
    * Return a gpd.GeoDataFrame with a column 'ratio' containing the results.
    """
    geo_regions = gpd.read_file("data/regions.geojson")

    # GeoJSON region code column is usually 'code'
    if "code" in geo_regions.columns:
        geo_code_col = "code"
    elif "code_reg" in geo_regions.columns:
        geo_code_col = "code_reg"
    else:
        raise ValueError("regions.geojson must contain 'code' or 'code_reg'.")

    gdf = geo_regions.copy()
    gdf[geo_code_col] = gdf[geo_code_col].astype(str)

    res = referendum_result_by_regions.copy()
    res.index = res.index.astype(str)

    gdf = gdf.merge(res, left_on=geo_code_col, right_index=True, how="left")

    expressed = gdf["Choice A"].fillna(0) + gdf["Choice B"].fillna(0)
    gdf["ratio"] = gdf["Choice A"].fillna(0) / expressed.replace(0, pd.NA)

    ax = gdf.plot(column="ratio", legend=True)
    ax.set_axis_off()

    return gdf


if __name__ == "__main__":

    referendum, df_reg, df_dep = load_data()
    regions_and_departments = merge_regions_and_departments(
        df_reg, df_dep
    )
    referendum_and_areas = merge_referendum_and_areas(
        referendum, regions_and_departments
    )
    referendum_results = compute_referendum_result_by_regions(
        referendum_and_areas
    )
    print(referendum_results)

    plot_referendum_map(referendum_results)
    plt.show()
