import math
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.special import gammaln
from scipy.stats import norm

st.set_page_config(
    page_title="多列铜箔面密度正态分布与过程能力分析",
    layout="wide",
)

st.title("多列数据正态分布图与过程能力分析看板")


def c4_factor(n: int) -> float:
    """计算子组样本量为 n 时的无偏估计常数 c4"""
    if n <= 1:
        return 1.0
    log_c4 = (
        0.5 * math.log(2.0 / (n - 1.0))
        + gammaln(n / 2.0)
        - gammaln((n - 1.0) / 2.0)
    )
    return math.exp(log_c4)


def calc_single_col_capability(
    series: np.ndarray,
    usl: float | None,
    lsl: float | None,
) -> tuple[float, float, float]:
    """
    计算单列数据的 CP、CPK、PPK：
    - 组内标准差 sigma_within：采用连续样本移动极差 MR / 1.128379
    - 整体标准差 sigma_overall：样本标准差 ddof=1
    """
    if len(series) < 2:
        return np.nan, np.nan, np.nan

    mean_val = float(np.mean(series))
    sigma_overall = float(np.std(series, ddof=1))

    diffs = np.abs(np.diff(series))
    sigma_within = float(np.mean(diffs) / 1.128379167) if len(diffs) > 0 else sigma_overall

    cp = np.nan
    if (
        sigma_within > 0
        and usl is not None
        and lsl is not None
        and usl > lsl
    ):
        cp = (usl - lsl) / (6.0 * sigma_within)

    cpk_candidates = []
    if sigma_within > 0:
        if lsl is not None:
            cpk_candidates.append((mean_val - lsl) / (3.0 * sigma_within))
        if usl is not None:
            cpk_candidates.append((usl - mean_val) / (3.0 * sigma_within))
    cpk = min(cpk_candidates) if cpk_candidates else np.nan

    ppk_candidates = []
    if sigma_overall > 0:
        if lsl is not None:
            ppk_candidates.append((mean_val - lsl) / (3.0 * sigma_overall))
        if usl is not None:
            ppk_candidates.append((usl - mean_val) / (3.0 * sigma_overall))
    ppk = min(ppk_candidates) if ppk_candidates else np.nan

    return cp, cpk, ppk


def fmt_num(val: float | None, digits: int = 4) -> str:
    if val is None or (isinstance(val, float) and (np.isnan(val) or np.isinf(val))):
        return "-"
    return f"{val:.{digits}f}"


def filter_rows_by_col_6sigma(
    df: pd.DataFrame,
    cols: list[str],
    sigma_mult: float = 6.0,
    iterative: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    每一行数据中，若任意选定列的值超过该总体列的 mean ± sigma_mult * std，
    则将该整行剔除。
    """
    current = df.copy()
    while True:
        mask = pd.Series(True, index=current.index)
        for col in cols:
            valid = current[col].dropna()
            if len(valid) > 1:
                col_mean = float(valid.mean())
                col_std = float(valid.std(ddof=1))
                if col_std > 0:
                    low = col_mean - sigma_mult * col_std
                    high = col_mean + sigma_mult * col_std
                    mask &= current[col].isna() | (
                        (current[col] >= low) & (current[col] <= high)
                    )
        next_df = current[mask]
        if not iterative or len(next_df) == len(current):
            current = next_df
            break
        current = next_df

    removed = df.loc[~df.index.isin(current.index)].copy()
    return current.reset_index(drop=True), removed


def build_histogram_edges(
    values: np.ndarray,
    bin_width: float,
    x_min_override: float | None = None,
    x_max_override: float | None = None,
) -> np.ndarray:
    """按指定柱宽生成分箱边界"""
    v_min = float(np.min(values)) if x_min_override is None else float(x_min_override)
    v_max = float(np.max(values)) if x_max_override is None else float(x_max_override)
    if v_max <= v_min:
        v_max = v_min + max(bin_width, 1e-4)
    bw = max(float(bin_width), 1e-6)
    start = math.floor(v_min / bw) * bw
    stop = math.ceil(v_max / bw) * bw + bw * 0.5
    edges = np.arange(start, stop, bw, dtype=float)
    if len(edges) < 2:
        edges = np.array([v_min, v_max], dtype=float)
    return edges


def apply_axes_limits(
    fig: go.Figure,
    x_min: float | None,
    x_max: float | None,
    y_min: float | None,
    y_max: float | None,
) -> go.Figure:
    """应用手动设定的 X、Y 轴范围"""
    if x_min is not None and x_max is not None:
        if x_min < x_max:
            fig.update_xaxes(range=[float(x_min), float(x_max)], autorange=False)
        else:
            st.warning("X 轴下限需小于上限，已保持自动 X 轴范围。")
    if y_min is not None and y_max is not None:
        if y_min < y_max:
            fig.update_yaxes(range=[float(y_min), float(y_max)], autorange=False)
        else:
            st.warning("Y 轴下限需小于上限，已保持自动 Y 轴范围。")
    return fig


# ---------------- 侧边栏：1. 数据上传与列选择 ----------------
st.sidebar.header("1. 数据上传与列选择")
uploaded_file = st.sidebar.file_uploader(
    "上传 Excel 或 CSV 文件", type=["xlsx", "xls", "csv"]
)

if uploaded_file is None:
    st.info("请在左侧上传 Excel（.xlsx / .xls）或 CSV 数据文件以生成图表。")
    st.stop()

file_name = uploaded_file.name.lower()
if file_name.endswith(".csv"):
    raw_df = pd.read_csv(uploaded_file)
else:
    xls = pd.ExcelFile(uploaded_file)
    selected_sheet = st.sidebar.selectbox("选择工作表 (Sheet)", xls.sheet_names)
    raw_df = pd.read_excel(uploaded_file, sheet_name=selected_sheet)

for c in raw_df.columns:
    if raw_df[c].dtype == object:
        converted = pd.to_numeric(raw_df[c], errors="coerce")
        if converted.notna().sum() > 0 and converted.notna().sum() >= raw_df[c].notna().sum() * 0.5:
            raw_df[c] = converted

numeric_cols = raw_df.select_dtypes(include=[np.number]).columns.tolist()
if not numeric_cols:
    st.error("未在数据中找到可用的数值列，请检查文件内容。")
    st.stop()

selected_cols = st.sidebar.multiselect(
    "选择要分析的多列数据",
    options=numeric_cols,
    default=numeric_cols[: min(2, len(numeric_cols))],
)

if not selected_cols:
    st.error("请至少选择一列数据。")
    st.stop()

# ---------------- 侧边栏：2. 总体列 6σ 剔除 ----------------
st.sidebar.header("2. 总体列 6σ 异常剔除")
sigma_mult = st.sidebar.number_input(
    "剔除阈值倍数 (σ)", min_value=1.0, max_value=10.0, value=6.0, step=0.5
)
iterative_6sigma = st.sidebar.checkbox(
    "启用迭代 6σ 剔除（逐步剔除极端离群点）", value=False
)

clean_df, removed_df = filter_rows_by_col_6sigma(
    raw_df, selected_cols, sigma_mult=sigma_mult, iterative=iterative_6sigma
)

if len(clean_df) == 0:
    st.error("剔除后无剩余数据，请调大 σ 倍数或检查数据。")
    st.stop()

# ---------------- 侧边栏：3. Mean、上限、下限输入 ----------------
st.sidebar.header("3. 参数填写（规格 Mean / 上下限）")
all_clean_vals = clean_df[selected_cols].to_numpy(dtype=float).ravel()
all_clean_vals = all_clean_vals[~np.isnan(all_clean_vals)]

default_mean = float(np.mean(all_clean_vals)) if len(all_clean_vals) > 0 else 0.0
default_std = float(np.std(all_clean_vals, ddof=1)) if len(all_clean_vals) > 1 else 1.0
default_usl = round(default_mean + 3 * default_std, 4)
default_lsl = round(default_mean - 3 * default_std, 4)

target_mean = st.sidebar.number_input(
    "填写规格 Mean 值",
    value=float(f"{default_mean:.4f}"),
    format="%.4f",
)

use_usl = st.sidebar.checkbox("启用规格上限 (USL)", value=True)
usl_val: float | None = None
if use_usl:
    usl_val = st.sidebar.number_input(
        "填写规格上限 (USL)",
        value=float(f"{default_usl:.4f}"),
        format="%.4f",
    )

use_lsl = st.sidebar.checkbox("启用规格下限 (LSL)", value=True)
lsl_val: float | None = None
if use_lsl:
    lsl_val = st.sidebar.number_input(
        "填写规格下限 (LSL)",
        value=float(f"{default_lsl:.4f}"),
        format="%.4f",
    )

# ---------------- 侧边栏：4. 柱状图宽度与坐标轴调节 ----------------
st.sidebar.header("4. 柱状宽度与坐标轴调节")

data_min_all = float(np.min(all_clean_vals))
data_max_all = float(np.max(all_clean_vals))
data_span = max(data_max_all - data_min_all, 1e-4)
suggested_width = float(f"{data_span / 25:.5f}") if data_span / 25 >= 1e-5 else 0.001

multi_bin_width = st.sidebar.number_input(
    "多组合图 - 柱状宽度 (Bin Width)",
    min_value=1e-6,
    value=suggested_width,
    format="%.5f",
)
overall_bin_width = st.sidebar.number_input(
    "整体分布图 - 柱状宽度 (Bin Width)",
    min_value=1e-6,
    value=suggested_width,
    format="%.5f",
)
bar_gap = st.sidebar.slider(
    "柱体间隙 (Bargap)", min_value=0.0, max_value=0.8, value=0.05, step=0.05
)

adjust_axes = st.sidebar.checkbox("手动调节坐标轴范围 (X / Y)", value=False)

multi_x_min = multi_x_max = multi_y_min = multi_y_max = None
overall_x_min = overall_x_max = overall_y_min = overall_y_max = None

if adjust_axes:
    ref_low = min(data_min_all, lsl_val if lsl_val is not None else data_min_all)
    ref_high = max(data_max_all, usl_val if usl_val is not None else data_max_all)
    pad = max((ref_high - ref_low) * 0.08, 1e-4)

    with st.sidebar.expander("多组合正态分布图 坐标设置", expanded=True):
        mx1, mx2 = st.columns(2)
        multi_x_min = mx1.number_input("多组合 X 下限", value=float(f"{ref_low - pad:.4f}"), format="%.4f", key="mx_min")
        multi_x_max = mx2.number_input("多组合 X 上限", value=float(f"{ref_high + pad:.4f}"), format="%.4f", key="mx_max")
        my1, my2 = st.columns(2)
        multi_y_min = my1.number_input("多组合 Y 下限", value=0.0, format="%.2f", key="my_min")
        multi_y_max = my2.number_input("多组合 Y 上限 (0=自动)", value=0.0, format="%.2f", key="my_max")
        if multi_y_max <= multi_y_min:
            multi_y_max = None

    with st.sidebar.expander("整体分布图 坐标设置", expanded=True):
        ox1, ox2 = st.columns(2)
        overall_x_min = ox1.number_input("整体图 X 下限", value=float(f"{ref_low - pad:.4f}"), format="%.4f", key="ox_min")
        overall_x_max = ox2.number_input("整体图 X 上限", value=float(f"{ref_high + pad:.4f}"), format="%.4f", key="ox_max")
        oy1, oy2 = st.columns(2)
        overall_y_min = oy1.number_input("整体图 Y 下限", value=0.0, format="%.2f", key="oy_min")
        overall_y_max = oy2.number_input("整体图 Y 上限 (0=自动)", value=0.0, format="%.2f", key="oy_max")
        if overall_y_max <= overall_y_min:
            overall_y_max = None

# ---------------- 顶部数据清洗概览 ----------------
k1, k2, k3, k4 = st.columns(4)
k1.metric("原始总行数", f"{len(raw_df)}")
k2.metric(f"超出 {sigma_mult:g}σ 剔除行数", f"{len(removed_df)}")
k3.metric("保留有效行数", f"{len(clean_df)}")
k4.metric("有效样本总点数", f"{len(all_clean_vals)}")

with st.expander(f"查看已剔除的 {len(removed_df)} 行异常数据"):
    if removed_df.empty:
        st.write("当前阈值下未发现超出单列 6σ 范围的行。")
    else:
        st.dataframe(removed_df, use_container_width=True)

# ==============================================================================
# 一、 多组合正态分布图（多列对比 + 右侧统计 / CP-CPK-PPK / 规格上下限与规格Mean）
# ==============================================================================
st.markdown("---")
st.subheader("一、 多列组合正态分布图")

col_colors = [
    ("#2B6CB0", "rgba(66, 153, 225, 0.35)", "solid"),
    ("#C53030", "rgba(245, 101, 101, 0.35)", "dash"),
    ("#2F855A", "rgba(72, 187, 120, 0.35)", "dot"),
    ("#B7791F", "rgba(236, 201, 75, 0.35)", "dashdot"),
    ("#6B46C1", "rgba(159, 122, 234, 0.35)", "longdash"),
]

fig_multi = go.Figure()
stats_rows = []
cap_rows = []

for idx, col in enumerate(selected_cols):
    s = clean_df[col].dropna().to_numpy(dtype=float)
    if len(s) < 2:
        continue
    c_mean = float(np.mean(s))
    c_std = float(np.std(s, ddof=1))
    c_n = int(len(s))
    c_cp, c_cpk, c_ppk = calc_single_col_capability(s, usl_val, lsl_val)

    stats_rows.append(
        {
            "变量": col,
            "均值": f"{c_mean:.4f}",
            "标准差": f"{c_std:.5f}",
            "N": c_n,
        }
    )
    cap_rows.append(
        {
            "变量": col,
            "CP": fmt_num(c_cp, 3),
            "CPK": fmt_num(c_cpk, 3),
            "PPK": fmt_num(c_ppk, 3),
        }
    )

    line_color, fill_color, dash_style = col_colors[idx % len(col_colors)]
    edges = build_histogram_edges(s, multi_bin_width, multi_x_min, multi_x_max)
    counts, _ = np.histogram(s, bins=edges)
    bw = float(edges[1] - edges[0]) if len(edges) > 1 else multi_bin_width
    centers = 0.5 * (edges[:-1] + edges[1:])

    fig_multi.add_trace(
        go.Bar(
            x=centers,
            y=counts,
            width=bw * (1.0 - bar_gap),
            name=f"{col} (直方图)",
            marker_color=fill_color,
            marker_line_color=line_color,
            marker_line_width=1.0,
        )
    )

    if c_std > 0:
        x_curve_min = float(edges[0]) if multi_x_min is None else float(multi_x_min)
        x_curve_max = float(edges[-1]) if multi_x_max is None else float(multi_x_max)
        x_grid = np.linspace(x_curve_min, x_curve_max, 400)
        y_curve = norm.pdf(x_grid, loc=c_mean, scale=c_std) * c_n * bw
        fig_multi.add_trace(
            go.Scatter(
                x=x_grid,
                y=y_curve,
                mode="lines",
                name=f"{col} (正态)",
                line=dict(color=line_color, width=2.4, dash=dash_style),
            )
        )

fig_multi.add_vline(
    x=target_mean,
    line_dash="dashdot",
    line_color="#553C9A",
    line_width=1.8,
    annotation_text=f"规格Mean={target_mean:.4f}",
    annotation_position="top",
)
if lsl_val is not None:
    fig_multi.add_vline(
        x=lsl_val,
        line_dash="dash",
        line_color="#D53F8C",
        line_width=1.8,
        annotation_text=f"下限={lsl_val:.4f}",
        annotation_position="top left",
    )
if usl_val is not None:
    fig_multi.add_vline(
        x=usl_val,
        line_dash="dash",
        line_color="#E53E3E",
        line_width=1.8,
        annotation_text=f"上限={usl_val:.4f}",
        annotation_position="top right",
    )

fig_multi.update_layout(
    title=dict(text=f"{'、'.join(selected_cols)} 多组合正态分布图", x=0.5, font=dict(size=18)),
    xaxis_title="数据",
    yaxis_title="频数",
    barmode="overlay",
    height=560,
    template="plotly_white",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
)
fig_multi = apply_axes_limits(fig_multi, multi_x_min, multi_x_max, multi_y_min, multi_y_max)

tol_str = (
    f"{usl_val - lsl_val:.4f}"
    if (usl_val is not None and lsl_val is not None)
    else "-"
)
spec_rows = [
    {"项目": "规格上限 (USL)", "数值": fmt_num(usl_val, 4) if usl_val is not None else "-"},
    {"项目": "规格下限 (LSL)", "数值": fmt_num(lsl_val, 4) if lsl_val is not None else "-"},
    {"项目": "规格 Mean 值", "数值": fmt_num(target_mean, 4)},
    {"项目": "规格公差", "数值": tol_str},
]

chart_col, right_panel_col = st.columns([3.0, 1.3])
with chart_col:
    st.plotly_chart(fig_multi, use_container_width=True)

with right_panel_col:
    st.markdown("**各列统计汇总**")
    if stats_rows:
        st.dataframe(pd.DataFrame(stats_rows), hide_index=True, use_container_width=True)

    st.markdown("**各列过程能力 (CP / CPK / PPK)**")
    if cap_rows:
        st.dataframe(pd.DataFrame(cap_rows), hide_index=True, use_container_width=True)

    st.markdown("**规格上下限与规格 Mean 值**")
    st.dataframe(pd.DataFrame(spec_rows), hide_index=True, use_container_width=True)

# ==============================================================================
# 二、 整体分布图（体现 CP, CPK, PPK, Mean, Sigma, 上、下限）
# ==============================================================================
st.markdown("---")
st.subheader("二、 整体分布图与过程能力（CP / CPK / PPK）")

overall_mean = float(np.mean(all_clean_vals))
sigma_overall = float(np.std(all_clean_vals, ddof=1)) if len(all_clean_vals) > 1 else np.nan

within_variances = []
within_dfs = []
for col in selected_cols:
    s_col = clean_df[col].dropna().to_numpy(dtype=float)
    if len(s_col) >= 2:
        within_variances.append(float(np.var(s_col, ddof=1)))
        within_dfs.append(len(s_col) - 1)

if within_variances and sum(within_dfs) > 0:
    pooled_var = sum(v * df_i for v, df_i in zip(within_variances, within_dfs)) / sum(within_dfs)
    sigma_within = math.sqrt(pooled_var)
else:
    diffs = np.abs(np.diff(all_clean_vals))
    sigma_within = float(np.mean(diffs) / 1.128379167) if len(diffs) > 0 else sigma_overall

cp_val = np.nan
cpk_val = np.nan
ppk_val = np.nan

if sigma_within and sigma_within > 0 and (usl_val is not None) and (lsl_val is not None) and (usl_val > lsl_val):
    cp_val = (usl_val - lsl_val) / (6.0 * sigma_within)

cpl_within = (overall_mean - lsl_val) / (3.0 * sigma_within) if (lsl_val is not None and sigma_within and sigma_within > 0) else np.nan
cpu_within = (usl_val - overall_mean) / (3.0 * sigma_within) if (usl_val is not None and sigma_within and sigma_within > 0) else np.nan
within_caps = [x for x in [cpl_within, cpu_within] if not np.isnan(x)]
if within_caps:
    cpk_val = min(within_caps)

ppl_overall = (overall_mean - lsl_val) / (3.0 * sigma_overall) if (lsl_val is not None and sigma_overall and sigma_overall > 0) else np.nan
ppu_overall = (usl_val - overall_mean) / (3.0 * sigma_overall) if (usl_val is not None and sigma_overall and sigma_overall > 0) else np.nan
overall_caps = [x for x in [ppl_overall, ppu_overall] if not np.isnan(x)]
if overall_caps:
    ppk_val = min(overall_caps)

m_row1 = st.columns(4)
m_row1[0].metric("CP（潜在能力）", fmt_num(cp_val, 3))
m_row1[1].metric("CPK（组内过程能力）", fmt_num(cpk_val, 3))
m_row1[2].metric("PPK（整体过程能力）", fmt_num(ppk_val, 3))
m_row1[3].metric("样本均值 (Mean)", fmt_num(overall_mean, 4))

m_row2 = st.columns(4)
m_row2[0].metric("Sigma (整体 σ / 组内 σ)", f"{fmt_num(sigma_overall, 5)} / {fmt_num(sigma_within, 5)}")
m_row2[1].metric("规格 Mean 值", fmt_num(target_mean, 4))
m_row2[2].metric("规格上限 (USL)", fmt_num(usl_val, 4) if usl_val is not None else "未启用")
m_row2[3].metric("规格下限 (LSL)", fmt_num(lsl_val, 4) if lsl_val is not None else "未启用")

fig_overall = go.Figure()
o_edges = build_histogram_edges(all_clean_vals, overall_bin_width, overall_x_min, overall_x_max)
o_counts, _ = np.histogram(all_clean_vals, bins=o_edges)
o_bw = float(o_edges[1] - o_edges[0]) if len(o_edges) > 1 else overall_bin_width
o_centers = 0.5 * (o_edges[:-1] + o_edges[1:])

fig_overall.add_trace(
    go.Bar(
        x=o_centers,
        y=o_counts,
        width=o_bw * (1.0 - bar_gap),
        name="整体直方图",
        marker_color="rgba(66, 153, 225, 0.45)",
        marker_line_color="#2B6CB0",
        marker_line_width=1.0,
    )
)

if sigma_overall and sigma_overall > 0:
    ox_min = float(o_edges[0]) if overall_x_min is None else float(overall_x_min)
    ox_max = float(o_edges[-1]) if overall_x_max is None else float(overall_x_max)
    ox_grid = np.linspace(ox_min, ox_max, 400)
    oy_curve = norm.pdf(ox_grid, loc=overall_mean, scale=sigma_overall) * len(all_clean_vals) * o_bw
    fig_overall.add_trace(
        go.Scatter(
            x=ox_grid,
            y=oy_curve,
            mode="lines",
            name=f"整体正态曲线 (σ={sigma_overall:.5f})",
            line=dict(color="#1A365D", width=2.5),
        )
    )

fig_overall.add_vline(
    x=target_mean,
    line_dash="dashdot",
    line_color="#553C9A",
    line_width=1.8,
    annotation_text=f"规格Mean={target_mean:.4f}",
    annotation_position="top",
)
if lsl_val is not None:
    fig_overall.add_vline(
        x=lsl_val,
        line_dash="dash",
        line_color="#D53F8C",
        line_width=1.8,
        annotation_text=f"下限={lsl_val:.4f}",
        annotation_position="top left",
    )
if usl_val is not None:
    fig_overall.add_vline(
        x=usl_val,
        line_dash="dash",
        line_color="#E53E3E",
        line_width=1.8,
        annotation_text=f"上限={usl_val:.4f}",
        annotation_position="top right",
    )

summary_annotation = (
    f"CP: {fmt_num(cp_val, 3)} | CPK: {fmt_num(cpk_val, 3)} | PPK: {fmt_num(ppk_val, 3)}<br>"
    f"Mean(样本): {fmt_num(overall_mean, 4)} | 规格Mean: {fmt_num(target_mean, 4)} | σ: {fmt_num(sigma_overall, 5)}<br>"
    f"下限: {fmt_num(lsl_val, 4) if lsl_val is not None else '-'} | 上限: {fmt_num(usl_val, 4) if usl_val is not None else '-'}"
)

fig_overall.add_annotation(
    xref="paper",
    yref="paper",
    x=0.99,
    y=0.97,
    xanchor="right",
    yanchor="top",
    align="left",
    text=summary_annotation,
    showarrow=False,
    bgcolor="rgba(255, 255, 255, 0.9)",
    bordercolor="#CBD5E0",
    borderwidth=1,
    font=dict(size=12),
)

fig_overall.update_layout(
    title=dict(text="整体分布图（含 CP / CPK / PPK / Mean / Sigma / 上下限）", x=0.5, font=dict(size=18)),
    xaxis_title="数据",
    yaxis_title="频数",
    height=500,
    template="plotly_white",
)
fig_overall = apply_axes_limits(
    fig_overall, overall_x_min, overall_x_max, overall_y_min, overall_y_max
)
st.plotly_chart(fig_overall, use_container_width=True)

st.markdown("---")
csv_export = clean_df.to_csv(index=False).encode("utf-8-sig")
st.download_button(
    label="下载剔除 6σ 异常行后的数据 (CSV)",
    data=csv_export,
    file_name="cleaned_normal_dist_data.csv",
    mime="text/csv",
)