"""Source integrity checks and descriptive analysis restricted to development rows."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from . import data

OUT = data.ROOT / "outputs/audit"
FIG = data.ROOT / "outputs/figures"
BLUE, ORANGE = "#24648A", "#C66F42"
TENURE_LABELS = ["0–6", "7–12", "13–24", "25+"]


def _save(table, name):
    table.to_csv(OUT / name, index=False, encoding="utf-8-sig")


def _margin_audit():
    """Hash-pinned full source, restricted to schema/quality checks and label margins."""
    raw = pd.read_csv(data.CSV, dtype=str, keep_default_na=False)
    if raw.columns.tolist() != data.FIELDS or raw.shape != (7043, 21):
        raise ValueError("Unexpected raw shape/columns")
    clean = raw.apply(lambda col: col.str.strip())
    blanks = clean.eq("").sum()
    counts = clean.Churn.value_counts().to_dict()
    dup = int(raw.duplicated().sum())
    uniq = raw.customerID.nunique()
    zero_at_blank = int(clean.loc[clean.TotalCharges.eq(""), "tenure"].eq("0").sum())
    if (counts != {"No": 5174, "Yes": 1869} or dup or uniq != 7043 or
            blanks.TotalCharges != 11 or blanks.sum() != 11 or zero_at_blank != 11):
        raise ValueError("Raw source does not match known audit")
    checks, dictionary = [], []
    for col in raw:
        numeric = col in data.NUMERIC
        parsed = pd.to_numeric(clean[col], errors="coerce") if numeric else None
        failed = int((parsed.isna() & clean[col].ne("")).sum()) if numeric else None
        if failed:
            raise ValueError(f"Non-numeric token in {col}")
        role = {"customerID": "identifier", "Churn": "target"}.get(col, "numeric" if numeric else "categorical")
        checks.append(dict(field=col, blank_count=int(blanks[col]), blank_rate=blanks[col]/len(raw),
                           invalid_numeric_count=failed))
        dictionary.append(dict(field=col, role=role, nonblank_values=clean[col][clean[col].ne("")].nunique(),
                               unit={"tenure": "months", "MonthlyCharges": "unspecified currency / month",
                                     "TotalCharges": "unspecified currency"}.get(col, "")))
    _save(pd.DataFrame(checks), "missing_report.csv")
    _save(pd.DataFrame(dictionary), "field_dictionary.csv")
    return dict(rows=len(raw), columns=len(raw.columns), unique_customers=int(uniq),
                duplicate_rows=dup, label_counts=counts, blank_total_charges=int(blanks.TotalCharges),
                blank_total_charges_at_tenure_zero=zero_at_blank, all_blank_cells=int(blanks.sum()))


def _finish(fig, name):
    fig.savefig(FIG / name, dpi=320, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _eda(X, y, meta):
    df = X.copy()
    for field in data.NUMERIC:
        df[field] = pd.to_numeric(df[field].replace(r"^\s*$", np.nan, regex=True), errors="raise")
    df["tenure_group"] = pd.cut(df.tenure, [-1, 6, 12, 24, np.inf], labels=TENURE_LABELS)
    df["Churn"] = y
    table = df[data.NUMERIC].describe(percentiles=[.25, .5, .75]).T.rename_axis("field").reset_index()
    _save(table, "dev_numeric_summary.csv")
    _save(y.value_counts().sort_index().rename_axis("Churn").reset_index(name="count").assign(
        fraction=lambda x: x["count"] / len(df)), "dev_label_distribution.csv")
    rows = []
    for col in ["Contract", "PaymentMethod", "tenure_group"]:
        for level, grp in df.groupby(col, observed=True):
            rows.append(dict(attribute=col, level=level, n=len(grp), churn_yes=int(grp.Churn.sum()),
                             churn_rate=grp.Churn.mean()))
    rates = pd.DataFrame(rows)
    _save(rates, "dev_group_churn.csv")
    corr = df[data.NUMERIC].copy()
    corr["Historical monthly average"] = df.TotalCharges.div(df.tenure.where(df.tenure.gt(0)))
    corr = corr.corr()
    _save(corr.rename_axis("field").reset_index(), "dev_correlations.csv")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.axisbelow": True, "savefig.dpi": 320})
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.15), constrained_layout=True)
    fig.suptitle("Source quality and development labels")
    axes[0].bar(["Other fields\n(combined)", "TotalCharges"], [meta["all_blank_cells"] - meta["blank_total_charges"], meta["blank_total_charges"]], color=BLUE)
    axes[0].set(ylabel="Blank cells", title=f"All {meta['rows']:,} source rows", ylim=(0, 13))
    n = y.value_counts().sort_index()
    bars = axes[1].bar(["Retained", "Churned"], n/len(df), color=[BLUE, ORANGE])
    axes[1].set(ylabel="Share of customers", title=f"Development (n = {len(df):,})", ylim=(0, 1))
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].bar_label(bars, labels=[f"{v:,} ({v/len(df):.1%})" for v in n], padding=4)
    _finish(fig, "audit_01_source_and_dev_labels.png")
    units = ["Months", "Fee (currency unspecified)", "Fee (currency unspecified)"]
    fig, axes = plt.subplots(1, 3, figsize=(10.7, 3.2), constrained_layout=True)
    fig.suptitle("Development distributions before imputation")
    hist = []
    for ax, col, unit in zip(axes, data.NUMERIC, units):
        values = df[col].dropna()
        counts, bins = np.histogram(values, bins=25)
        ax.stairs(counts, bins, fill=True, color=BLUE)
        ax.set(title=f"{col} (n = {len(values):,})", xlabel=unit, ylabel="Customers")
        hist.extend(dict(attribute=col, lower=l, upper=r, n=v)
                    for l, r, v in zip(bins[:-1], bins[1:], counts))
    _save(pd.DataFrame(hist), "dev_numeric_histograms.csv")
    _finish(fig, "audit_02_dev_numeric.png")
    # Give the widest labels a separate row. n and numerator are kept in the source CSV.
    fig, axes = plt.subplots(3, 1, figsize=(8.6, 7.4), constrained_layout=True)
    fig.suptitle("Development churn rates by customer group")
    for ax, (field, g) in zip(axes, rates.groupby("attribute", sort=False)):
        bars = ax.barh([str(x) for x in g.level], g.churn_rate, color=BLUE)
        ax.bar_label(bars, labels=[f"{r.churn_rate:.1%} (n={r.n:,})" for r in g.itertuples()], padding=4)
        ax.set(xlim=(0, .65), xlabel="Share churned", title=field)
        ax.invert_yaxis()
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="x", color=".9")
    _finish(fig, "audit_03_dev_group_rates.png")
    fig, ax = plt.subplots(figsize=(6, 4.2), constrained_layout=True)
    im = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="RdBu_r")
    short = ["Tenure", "Monthly fee", "Total fees", "Historical avg."]
    ax.set(xticks=range(4), yticks=range(4), xticklabels=short, yticklabels=short,
           title="Development Pearson correlations")
    plt.setp(ax.get_xticklabels(), rotation=22, ha="right")
    for (i, j), val in np.ndenumerate(corr.values):
        ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                color="white" if abs(val) > .6 else "#212121")
    fig.colorbar(im, ax=ax, label="Pearson r")
    _finish(fig, "audit_04_dev_correlations.png")
    return dict(dev_rows=len(df), dev_churn_yes=int(y.sum()), dev_blank_total_charges=int(df.TotalCharges.isna().sum()),
                dev_historical_average_monthly_fee_corr=corr.loc["MonthlyCharges", "Historical monthly average"])


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    meta = data.validate_sources()
    meta.update(_margin_audit())
    X, y, _, folds = data.load_dev()
    meta.update(_eda(X, y, meta))
    meta["outer_fold_sizes"] = [dict(fold=i, train=len(tr), validation=len(va)) for i, (tr, va) in enumerate(folds, 1)]
    meta.update(test_reserved_rows=1409, seed=42, audit_scope="Full-source marginal counts; EDA on development rows only.")
    (OUT / "data_summary.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT / "audit_report.md").write_text(
        f"# 电信客户数据审计\n\n已核验实验 CSV 与固定划分清单的 SHA-256。"
        f"共 {meta['rows']} 条、{meta['columns']} 列，客户 ID 均唯一，整行重复为 0。"
        f"全量标签边际计数为 Yes {meta['label_counts']['Yes']}、No {meta['label_counts']['No']}。"
        f"TotalCharges 有 {meta['blank_total_charges']} 个空白，均为在网月数 0 的记录。"
        "其他字段均无空白，三个数值字段的非空内容均可解析。原始记录全部保留。\n\n"
        f"开发集 {len(X)} 条，流失 {int(y.sum())} 条（{y.mean():.2%}）。"
        f"历史月均费用与 MonthlyCharges 在开发集的 Pearson r 为 {meta['dev_historical_average_monthly_fee_corr']:.6f}，"
        "计算时排除了 tenure=0 或累计费用缺失的记录。该比值未用于建模。\n\n"
        "已验证固定开发集和预留集完整互斥，每个开发样本恰有一个外层验证折。"
        "全部分组流失率、数值统计和相关系数仅使用开发集。费用币种、数据许可及标签时间窗口未确认。"
        "本数据支撑历史横截面分类研究，不能确定提前预警时间或因果效应。\n", encoding="utf-8")
    return meta
