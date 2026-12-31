"""商标无效宣告请求人、被请求人代理机构双榜（统一机构名与增量版）。"""
import json, math, sys
from pathlib import Path
import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

P = Path(__file__).parent
OUT = Path(sys.argv[1])
import rank_core as rc

M = json.loads((OUT / "meta.json").read_text())
mapping = pd.read_csv(P / "brand_merge_map.csv")
assert not mapping["成员机构"].duplicated().any()
name_map = dict(zip(mapping["成员机构"].map(rc.norm_name), mapping["品牌"]))

def prepare(path):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    frame = frame[frame.outcome.isin(["win", "loss", "partial"])].copy()
    frame["s"] = frame.outcome.map(dict(win=1.0, partial=.5, loss=0.0))
    slash_date = frame.verdict_date.str.contains("/", regex=False)
    frame["dt"] = pd.NaT
    frame.loc[slash_date, "dt"] = pd.to_datetime(
        frame.loc[slash_date, "verdict_date"], errors="coerce", dayfirst=True)
    frame.loc[~slash_date, "dt"] = pd.to_datetime(
        frame.loc[~slash_date, "verdict_date"], errors="coerce")
    assert frame.case_number.is_unique and frame.dt.notna().all()
    for role, field in [("app", "plaintiff"), ("res", "defendant")]:
        frame[role + "_firms"] = frame[field + "_lawfirm"].map(
            lambda value: list(dict.fromkeys(
                name_map.get(rc.norm_name(x), rc.norm_name(x)) for x in rc.parse_list(value))))
        frame[role + "_clients"] = frame[field].map(rc.parse_list)
    return frame

d = prepare(OUT / "cases.csv")
assert len(d) == M["valid"]
previous_path = OUT / "previous_cases.csv"
previous = prepare(previous_path) if previous_path.exists() else None

def pct(series):
    if len(series) <= 1:
        return pd.Series(.5, index=series.index)
    return (series.rank(method="average") - 1) / (len(series) - 1)

def fit_prior(frame, role):
    prior = rc.eb_prior(rc.long_side(frame, role), min_n=10)
    prior["K_raw"] = prior["K"]
    prior["K"] = float(np.clip(prior["K"], 5.0, 100.0))
    return prior

def aggregate(frame, role, prior):
    mask = frame.res_firms.str.len().eq(0) if role == "app" else frame.app_firms.str.len().eq(0)
    base = float((1-frame.s[mask]).mean() if role == "app" else frame.s[mask].mean())
    if not np.isfinite(base):
        base = 1-prior["mu"] if role == "app" else prior["mu"]
    out, long = rc.aggregate(frame, role, dict(mu=prior["mu"], K=prior["K"], unrep_baseline=base))
    alpha = out.score + prior["mu"]*prior["K"]
    beta = out.n-out.score+(1-prior["mu"])*prior["K"]
    out["posterior_mean"] = alpha/(alpha+beta)
    out["posterior_sd"] = np.sqrt(alpha*beta/((alpha+beta)**2*(alpha+beta+1)))
    z80 = 1.2815515655446004
    out["credible_lo80"] = np.clip(out.posterior_mean-z80*out.posterior_sd, 0, 1)
    out["credible_hi80"] = np.clip(out.posterior_mean+z80*out.posterior_sd, 0, 1)
    out["top_client_share"] = out.top_client_share.fillna(1.0)
    return out, long

def rank_table(all_firms):
    eligible = all_firms.n.ge(30) & all_firms.clients.ge(5) & all_firms.top_client_share.lt(.8)
    ranked = all_firms[eligible].copy()
    ranked["p_posterior"] = pct(ranked.posterior_mean)
    ranked["p_conservative"] = pct(ranked.credible_lo80)
    ranked["p_volume"] = pct(ranked.n)
    ranked["p_clients"] = pct(ranked.clients)
    ranked["result_component"] = 100*(.60*ranked.p_posterior+.20*ranked.p_conservative)
    ranked["experience_component"] = 100*(.15*ranked.p_volume+.05*ranked.p_clients)
    ranked["score"] = ranked.result_component+ranked.experience_component
    ranked["result_only_rank"] = ranked.posterior_mean.rank(method="min", ascending=False).astype(int)
    ranked["conservative_rank"] = ranked.credible_lo80.rank(method="min", ascending=False).astype(int)
    ranked = ranked.sort_values(["score", "posterior_mean", "n", "firm"], ascending=[False, False, False, True])
    ranked["rank"] = np.arange(1, len(ranked)+1)
    n = len(ranked)
    cuts = [math.ceil(n*x) for x in (.10, .30, .60)]
    ranked["tier"] = np.select(
        [ranked["rank"].le(cuts[0]), ranked["rank"].le(cuts[1]), ranked["rank"].le(cuts[2])],
        ["T1", "T2", "T3"], default="T4")
    ranked["rank_gap_result"] = ranked["rank"]-ranked["result_only_rank"]
    return ranked

def calculate(frame, role, prior):
    all_firms, long = aggregate(frame, role, prior)
    ranked = rank_table(all_firms)
    watch = all_firms[
        all_firms.n.ge(20) & all_firms.n.lt(30) &
        all_firms.clients.ge(5) & all_firms.top_client_share.lt(.8)
    ].sort_values(["posterior_mean", "n"], ascending=False)
    return dict(all=all_firms, ranked=ranked, watch=watch, long=long)

def add_changes(current, prior_period):
    ranked = current["ranked"].copy()
    watch = current["watch"].copy()
    if prior_period is None:
        ranked["prev_rank"] = np.nan
        ranked["prev_tier"] = ""
        ranked["rank_change"] = np.nan
        ranked["change_text"] = "基线"
        ranked["tier_change"] = "基线"
        watch["watch_status"] = "基线"
        return ranked, watch, pd.DataFrame()
    old = prior_period["ranked"]
    ranked["prev_rank"] = old["rank"].reindex(ranked.index)
    ranked["prev_tier"] = old["tier"].reindex(ranked.index).fillna("")
    ranked["rank_change"] = ranked.prev_rank-ranked["rank"]
    ranked["change_text"] = np.where(
        ranked.prev_rank.isna(), "新入主榜",
        np.where(ranked.rank_change.gt(0), "上升"+ranked.rank_change.fillna(0).astype(int).astype(str)+"名",
        np.where(ranked.rank_change.lt(0), "下降"+(-ranked.rank_change.fillna(0).astype(int)).astype(str)+"名", "持平")))
    ranked["tier_change"] = np.where(
        ranked.prev_rank.isna(), "新入"+ranked.tier,
        np.where(ranked.prev_tier.eq(ranked.tier), "—", ranked.prev_tier+" → "+ranked.tier))
    watch["watch_status"] = np.select(
        [watch.index.isin(old.index), watch.index.isin(prior_period["watch"].index)],
        ["主榜转观察", "继续观察"], default="新入观察")
    old_top = old[old.tier.isin(["T1", "T2"])]
    current_top = ranked[ranked.tier.isin(["T1", "T2"])]
    gone = old_top[~old_top.index.isin(current_top.index)].copy()
    gone["current_rank"] = ranked["rank"].reindex(gone.index)
    gone["current_tier"] = ranked["tier"].reindex(gone.index).fillna("未入主榜")
    return ranked, watch, gone

def calc_side(role):
    prior = fit_prior(d, role)
    current = calculate(d, role, prior)
    old = calculate(previous, role, prior) if previous is not None else None
    current["ranked"], current["watch"], current["gone"] = add_changes(current, old)
    current.update(role=role, prior=prior, old=old)
    return current

A, R = calc_side("app"), calc_side("res")
sides = [("请求人代理", A), ("被请求人代理", R)]

wb = Workbook()
ws = wb.active
ws.title = "方法与参数"
increment = len(set(d.case_number)-set(previous.case_number)) if previous is not None else None
notes = [
    ("样本", f'原始 {M["raw"]:,} 条，案号去重减少 {M["dup"]:,} 条，剔除 {M["proc"]:,} 条程序性记录及 {M["unknown"]} 条待核验记录，可计分 {M["valid"]:,} 件，裁定日期 {M["min"]} 至 {M["max"]}。'),
    ("机构合并", "主榜按统一机构品牌口径统计；同一机构的知识产权代理公司、律师事务所、分支机构等仅在有明确对照时合并，例如正理、华进、高沃、品源。品牌不等同于统一法人，成员详见品牌对照。"),
    ("发布期次", f'本期为第1期，作为算法与榜单基线，不展示名次升降。后续期次使用第1期快照和相同算法计算名次、档位变化。' if previous is None else f'上一期可计分 {len(previous):,} 件，本期新增案号 {increment:,} 件。上期和本期使用相同算法及相同先验参数重算，名次变化可比。'),
    ("结果计分", "请求人侧全部无效/部分无效/维持或不支持=1/0.5/0；被请求人侧反向。多家代理均分案量。部分无效0.5是统计规则。"),
    ("先验估计", f'当期经验贝叶斯：请求人 μ={A["prior"]["mu"]:.8f}, K={A["prior"]["K"]:.4f}；被请求人 μ={R["prior"]["mu"]:.8f}, K={R["prior"]["K"]:.4f}。比较期使用相同参数。'),
    ("综合分", "60%×后验结果率百分位+20%×80%可信下限百分位+15%×案量百分位+5%×客户数百分位；结果表现80%，经验规模20%。"),
    ("门槛", "主榜：折算案量≥30、客户数≥5、最大客户占比<80%；观察名单：20≤案量<30且符合客户门槛。"),
    ("档位", "前10%为T1、累计前30%为T2、累计前60%为T3，其余为T4；边界人数向上取整。"),
    ("限制", "榜单是指定期间公开案件的同期相对指数，不是胜率或代理能力保证；两侧得分不可互比。"),
]
ws.append(["项目", "说明"])
for note in notes: ws.append(note)
ws.column_dimensions["A"].width = 16
ws.column_dimensions["B"].width = 120
for row in ws.iter_rows(min_row=2):
    row[1].alignment = Alignment(wrap_text=True, vertical="top")
    ws.row_dimensions[row[1].row].height = 48

def add_sheet(name, frame, columns, headers):
    sh = wb.create_sheet(name)
    sh.append(["机构"]+headers)
    for i, row in enumerate(frame[columns].reset_index().itertuples(index=False, name=None), 2):
        sh.append([None if pd.isna(value) else value for value in row])
        for j, key in enumerate(columns, 2):
            cell = sh.cell(i, j)
            if key in {"wr", "posterior_mean", "credible_lo80", "credible_hi80", "top_client_share", "p_posterior", "p_conservative", "p_volume", "p_clients", "hhi"}:
                cell.number_format = "0.0%"
            elif key in {"score", "result_component", "experience_component", "n", "win", "partial", "loss"}:
                cell.number_format = "0.00"
    sh.column_dimensions["A"].width = 48
    for j in range(2, len(columns)+2): sh.column_dimensions[get_column_letter(j)].width = 15
    sh.auto_filter.ref = sh.dimensions
    sh.freeze_panes = "B2"

if previous is None:
    rank_cols = ["rank", "tier", "score", "result_component", "experience_component", "n", "win", "partial", "loss", "wr", "posterior_mean", "credible_lo80", "credible_hi80", "clients", "top_client_share", "p_posterior", "p_conservative", "p_volume", "p_clients", "result_only_rank", "conservative_rank", "rank_gap_result"]
    rank_headers = ["名次", "档位", "综合分", "结果表现贡献", "经验规模贡献", "折算案量", "有利", "部分无效", "不利", "规则化结果率", "后验结果率", "80%下限", "80%上限", "客户数", "最大客户占比", "后验率百分位", "保守下限百分位", "案量百分位", "客户数百分位", "纯结果名次", "保守名次", "综合-纯结果名次差"]
else:
    rank_cols = ["rank", "tier", "prev_rank", "prev_tier", "rank_change", "change_text", "tier_change", "score", "result_component", "experience_component", "n", "win", "partial", "loss", "wr", "posterior_mean", "credible_lo80", "credible_hi80", "clients", "top_client_share", "p_posterior", "p_conservative", "p_volume", "p_clients", "result_only_rank", "conservative_rank", "rank_gap_result"]
    rank_headers = ["名次", "档位", "上期名次", "上期档位", "名次变动", "变化", "档位变化", "综合分", "结果表现贡献", "经验规模贡献", "折算案量", "有利", "部分无效", "不利", "规则化结果率", "后验结果率", "80%下限", "80%上限", "客户数", "最大客户占比", "后验率百分位", "保守下限百分位", "案量百分位", "客户数百分位", "纯结果名次", "保守名次", "综合-纯结果名次差"]
all_cols = ["n", "win", "partial", "loss", "wr", "posterior_mean", "credible_lo80", "credible_hi80", "clients", "top_client", "top_client_share", "hhi"]
all_headers = ["折算案量", "有利", "部分无效", "不利", "规则化结果率", "后验结果率", "80%下限", "80%上限", "客户数", "最大客户", "最大客户占比", "客户集中度HHI"]

for side, z in sides:
    add_sheet(side+"主榜", z["ranked"], rank_cols, rank_headers)
    add_sheet(side+"观察名单", z["watch"], ["n", "wr", "posterior_mean", "credible_lo80", "clients", "top_client_share", "watch_status"], ["折算案量", "规则化结果率", "后验结果率", "80%下限", "客户数", "最大客户占比", "观察状态"])
    if previous is not None:
        add_sheet(side+"退出T1T2", z["gone"], ["rank", "tier", "current_rank", "current_tier"] if len(z["gone"]) else [], ["上期名次", "上期档位", "本期名次", "本期档位"] if len(z["gone"]) else [])
    add_sheet(side+"全部机构", z["all"].sort_values("n", ascending=False), all_cols, all_headers)

sh = wb.create_sheet("品牌对照")
sh.append(["统一机构名", "成员机构", "参考案件数"])
for values in mapping[["品牌", "成员机构", "原始案件数"]].itertuples(index=False, name=None): sh.append(values)
sh.column_dimensions["A"].width = 20
sh.column_dimensions["B"].width = 56
sh.column_dimensions["C"].width = 16
sh.freeze_panes = "A2"
sh.auto_filter.ref = sh.dimensions

for sh in wb:
    sh.sheet_view.showGridLines = False
    for cell in sh[1]:
        cell.fill = PatternFill("solid", fgColor="183C55")
        cell.font = Font(color="FFFFFF", bold=True)
        cell.alignment = Alignment(vertical="center")
    sh.row_dimensions[1].height = 28

book = OUT/("商标无效宣告代理机构双榜_第1期.xlsx" if previous is None else "商标无效宣告代理机构双榜_增量版.xlsx")
wb.save(book)
check = load_workbook(book, read_only=True, data_only=True)
for side, z in sides:
    sh = check[side+"主榜"]
    assert sh.max_row == len(z["ranked"])+1
    assert sh["A2"].value == z["ranked"].index[0]
    score_column = "D" if previous is None else "I"
    assert np.isclose(sh[score_column+"2"].value, z["ranked"].iloc[0].score)
    assert (z["ranked"].n >= 30).all() and (z["ranked"].clients >= 5).all()
    assert np.allclose(z["ranked"].result_component+z["ranked"].experience_component, z["ranked"].score)
check.close()
print(book)
