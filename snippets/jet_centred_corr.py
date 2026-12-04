from jetutils.definitions import to_expr

odir_corr = Path(FIGURES, "Persistence/figure_data_corr")


def corr_agg(a: str | pl.Expr, b: str | pl.Expr):
    a = to_expr(a).replace([float("nan"), float("inf"), -float("inf")], None)
    b = to_expr(b).replace([float("nan"), float("inf"), -float("inf")], None)
    a_ = a - a.mean()
    b_ = b - b.mean()
    cov = (a_ * b_).sum()
    return cov / (a_.pow(2).sum() * b_.pow(2).sum()).sqrt()


n_bootstraps = 100
bs_times = create_bootstrapped_times(
    summer_summary_comp.select(
        "spell", "len", "time", "relative_time", "relative_index"
    ),
    summer,
    n_bootstraps,
).sort("sample_index", "spell", "relative_index")
huh = bs_times.join(
    summer_summary_comp[
        "spell",
        "len",
        "relative_time",
        "relative_index",
        "jet ID",
        "is_polar",
        "catd",
        "jet",
        "slowness_sum",
    ],
    on=["spell", "len", "relative_time", "relative_index"],
)
huh = huh.join(props["time", "jet ID", "is_polar"], on="time")
which_one = (pl.col("is_polar") - pl.col("is_polar_right")).abs().arg_min()
filter_ = huh.group_by("sample_index", "time", "jet ID").agg(
    pl.col("jet ID_right").get(which_one)
)
huh = filter_.join(huh, on=filter_.columns)
huh = huh.drop("is_polar").rename({"is_polar_right": "is_polar"})

for var in ["APVO", "CPVO", "PV330", "PV350", "theta", "tp", "t2m", "hor", "EKE250"]:
    ofile = odir_corr.joinpath(f"{var}.nc")
    if ofile.is_file():
        continue
    df = pl.read_parquet(basepath.joinpath(f"{var}_relative.parquet"))
    df = summer_filter.join(df, on="time")
    out = []
    for s, subhuh in tqdm(
        huh.group_by("sample_index", maintain_order=True), total=n_bootstraps + 1
    ):
        subhuh = (
            subhuh.join(df, on=["time", "jet ID"])
            .group_by("sample_index", "spell", "jet ID", "n", "norm_index")
            .agg(
                pl.col(f"{var}_interp").mean(),
                pl.col("slowness_sum").first(),
                pl.col("jet").first(),
            )
        )
        subhuh = subhuh.group_by("sample_index", "jet", "n", "norm_index").agg(
            corr_agg(f"{var}_interp", "slowness_sum")
        )
        out.append(subhuh)
    df = pl.concat(out)
    to_plot = df.filter(pl.col("sample_index") == n_bootstraps)
    da = polars_to_xarray(to_plot, ["jet", "n", "norm_index"])[f"{var}_interp"]
    pvals = df.group_by("jet", "n", "norm_index").agg(
        (pl.col(f"{var}_interp").rank().last() - 1) / n_bootstraps
    )
    da_pvals = polars_to_xarray(pvals, ["jet", "n", "norm_index"])
    da.to_netcdf(ofile)
    da.to_netcdf(odir_corr.joinpath(f"{var}_pvals.nc"))