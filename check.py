"""indicator.py の関数を 1 つずつ確認する。

    python check.py          # 全部
    python check.py 3        # 3 番の関数だけ
    python check.py 1 2 5    # 1・2・5 番だけ

小さな手計算できる例で確かめたあと、実データでの結果も確認する。
"""
import io
import sys
import traceback

import numpy as np
import pandas as pd

import indicator as m

RATES = "data/us_rates.csv"
CLOSE = "data/szci_close.csv"


def near(a, b, tol=1e-6):
    return abs(float(a) - float(b)) <= tol


def expect(cond, msg):
    if not cond:
        raise AssertionError(msg)


# ---------------------------------------------------------------- 1
def check_1():
    csv = io.StringIO("date,DGS3MO,DFF\n2020-01-03,1.52,1.55\n2020-01-01,,1.55\n2020-01-02,1.54,1.55\n")
    df = m.load_rates(csv)
    expect(isinstance(df, pd.DataFrame), "DataFrame を返してください")
    expect(list(df.columns) == ["DGS3MO", "DFF"], f"列は DGS3MO, DFF の順。いまは {list(df.columns)}")
    expect(isinstance(df.index, pd.DatetimeIndex), "index を日付（datetime）にしてください。parse_dates を使う")
    expect(df.index.is_monotonic_increasing, "日付の昇順に並べてください（sort_index）")
    expect(np.isnan(df.loc["2020-01-01", "DGS3MO"]), "空欄は NaN のまま残す（ここでは埋めない）")
    expect(near(df.loc["2020-01-02", "DGS3MO"], 1.54), "値が違います")
    real = m.load_rates(RATES)
    expect(len(real) > 6000, f"実データの行数が少なすぎます：{len(real)}")


# ---------------------------------------------------------------- 2
def check_2():
    csv = io.StringIO("date,close\n2020-01-03,102\n2020-01-02,100\n")
    s = m.load_close(csv)
    expect(isinstance(s, pd.Series), "Series を返してください（DataFrame ではなく）")
    expect(isinstance(s.index, pd.DatetimeIndex), "index を日付にしてください")
    expect(s.index.is_monotonic_increasing, "日付の昇順に並べてください")
    expect(near(s.iloc[0], 100) and near(s.iloc[1], 102), "値が違います")


# ---------------------------------------------------------------- 3
def check_3():
    # 米国：1/1(水) 休日で DGS3MO 空欄、1/2(木)、1/3(金)、1/4-5 は週末で DFF だけ、1/6(月)
    us = pd.DataFrame(
        {"DGS3MO": [np.nan, 1.50, 1.60, np.nan, np.nan, 1.70],
         "DFF":    [1.55,   1.55, 1.55, 1.55,   1.55,   1.60]},
        index=pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04", "2020-01-05", "2020-01-06"]))
    cn = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"])
    out = m.align_to_ashare(us, cn)
    expect(list(out.index) == list(cn), "index は A 株の営業日にしてください")
    expect(np.isnan(out.loc["2020-01-02", "DGS3MO"]),
           "1/2 の A 株が使えるのは 1/1 まで。1/1 は空欄で、それより前もないので NaN のはず。"
           f"いまは {out.loc['2020-01-02', 'DGS3MO']}（1/2 当日の 1.50 を使っていませんか）")
    expect(near(out.loc["2020-01-03", "DGS3MO"], 1.50),
           f"1/3 の A 株が使うのは 1/2 の 1.50。いまは {out.loc['2020-01-03', 'DGS3MO']}")
    expect(near(out.loc["2020-01-06", "DGS3MO"], 1.60),
           f"1/6(月) の A 株が使うのは、週末を埋めた 1/5 の値 = 1/3 の 1.60。いまは {out.loc['2020-01-06', 'DGS3MO']}")
    expect(near(out.loc["2020-01-06", "DFF"], 1.55),
           f"1/6 の DFF は 1/5 の 1.55（1/6 当日の 1.60 は使えない）。いまは {out.loc['2020-01-06', 'DFF']}")
    expect(near(out.loc["2020-01-07", "DGS3MO"], 1.70) and near(out.loc["2020-01-07", "DFF"], 1.60),
           "1/7 は 1/6 の値（1.70 と 1.60）")


# ---------------------------------------------------------------- 4
def check_4():
    # 2 進数でぴったり表せる数だけを使う（0.25、0.125 など）。境界の「ちょうど」を確かめるため
    al = pd.DataFrame({"DGS3MO": [1.125, 1.25, 1.5, np.nan], "DFF": [1.0, 1.0, 1.0, 1.0]},
                      index=pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"]))
    sp, lit = m.spread_and_lamp(al, 0.25)
    expect(near(sp.iloc[0], 0.125) and near(sp.iloc[1], 0.25) and near(sp.iloc[2], 0.5),
           f"spread が違います：{list(sp.round(4))}")
    expect(list(lit) == [False, True, True, False],
           f"lit は [False, True, True, False] のはず（ちょうど threshold は点灯、NaN は消灯）。いまは {list(lit)}")
    expect(lit.dtype == bool, "lit は bool 型にしてください")


# ---------------------------------------------------------------- 5
def check_5():
    c = pd.Series([100.0, 110.0, 121.0, 100.0], index=pd.date_range("2020-01-01", periods=4))
    f = m.forward_return(c, horizon=2)
    expect(near(f.iloc[0], 21.0) and near(f.iloc[1], 100 * (100 / 110 - 1)),
           f"値が違います：{list(f.round(3))}。% 表示（100 倍）にしていますか")
    expect(np.isnan(f.iloc[2]) and np.isnan(f.iloc[3]), "最後の horizon 日は NaN のはず")


# ---------------------------------------------------------------- 6
def _toy():
    idx = pd.to_datetime(["2019-12-31", "2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07", "2020-01-08"])
    fwd = pd.Series([9.0, 1.0, -3.0, 2.0, -5.0, np.nan], index=idx)
    spread = pd.Series([0.3, 0.0, 0.2, np.nan, 0.3, 0.3], index=idx)
    lit = spread >= 0.15
    return fwd, lit, spread


def check_6():
    fwd, lit, spread = _toy()
    r = m.lit_vs_unlit(fwd, lit, spread, start="2020-01-01", end="2020-12-31")
    expect(isinstance(r, dict), "dict を返してください")
    for k in ("n", "n_lit", "n_unlit", "mean_lit", "mean_unlit", "diff"):
        expect(k in r, f"キー {k} がありません")
    expect(r["n"] == 3, f"集計に入るのは 3 日（期間外 1 日、spread が NaN 1 日、fwd が NaN 1 日を除く）。いまは {r['n']}")
    expect(r["n_lit"] == 2 and r["n_unlit"] == 1, f"点灯 2 日・非点灯 1 日のはず。いまは {r['n_lit']} / {r['n_unlit']}")
    expect(near(r["mean_lit"], -4.0) and near(r["mean_unlit"], 1.0) and near(r["diff"], -5.0),
           f"平均が違います：{r}")


# ---------------------------------------------------------------- 7
def check_7():
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2010-01-01", "2019-12-31")
    lit = pd.Series(idx.year % 2 == 0, index=idx)            # 偶数年だけ点灯
    fwd = pd.Series(rng.normal(0, 1, len(idx)), index=idx) + np.where(lit, -2.0, 0.0)
    spread = pd.Series(0.0, index=idx)
    lo, hi = m.yearly_block_bootstrap(fwd, lit, spread, start="2010-01-01", end="2019-12-31", n_boot=500, seed=0)
    expect(lo < hi, "lo < hi のはず")
    expect(-2.5 < lo < -1.95 and -2.2 < hi < -1.5, f"真の差は −2。区間 [{lo:.2f}, {hi:.2f}] がおかしい")
    lo2, hi2 = m.yearly_block_bootstrap(fwd, lit, spread, start="2010-01-01", end="2019-12-31", n_boot=500, seed=0)
    expect(near(lo, lo2) and near(hi, hi2), "同じ seed なら同じ結果になるはず。np.random.default_rng(seed) を関数の中で作る")


# ---------------------------------------------------------------- 実データ
def check_real():
    rates = m.load_rates(RATES)
    try:
        close = m.load_close(CLOSE)
    except FileNotFoundError:
        print("      （data/szci_close.csv がないので実データの確認は飛ばします。data/README.md を参照）")
        return
    aligned = m.align_to_ashare(rates, close.index)
    spread, lit = m.spread_and_lamp(aligned)
    fwd = m.forward_return(close)
    r = m.lit_vs_unlit(fwd, lit, spread)
    expect(r["n"] == 4316, f"対象は 4,316 日のはず。いまは {r['n']}")
    expect(r["n_lit"] == 640 and r["n_unlit"] == 3676, f"点灯 640 日・非点灯 3,676 日のはず。いまは {r['n_lit']} / {r['n_unlit']}")
    expect(near(r["mean_lit"], -3.15, 0.005) and near(r["mean_unlit"], 1.16, 0.005),
           f"平均は −3.15% と +1.16% のはず。いまは {r['mean_lit']:.2f} / {r['mean_unlit']:.2f}")
    expect(near(r["diff"], -4.31, 0.005), f"差は −4.31 のはず。いまは {r['diff']:.2f}")
    lo, hi = m.yearly_block_bootstrap(fwd, lit, spread)
    expect(near(lo, -7.06, 0.5) and near(hi, -2.50, 0.4),
           f"区間はおよそ [−7.1, −2.5] のはず。いまは [{lo:.2f}, {hi:.2f}]")
    print(f"      実データ：差 {r['diff']:.2f}、95% 区間 [{lo:.2f}, {hi:.2f}]")


CHECKS = [("1", "load_rates", check_1), ("2", "load_close", check_2), ("3", "align_to_ashare", check_3),
          ("4", "spread_and_lamp", check_4), ("5", "forward_return", check_5), ("6", "lit_vs_unlit", check_6),
          ("7", "yearly_block_bootstrap", check_7), ("all", "実データでの結果", check_real)]


def main():
    want = set(sys.argv[1:])
    ok = todo = ng = 0
    for key, name, fn in CHECKS:
        if want and key not in want:
            continue
        try:
            fn()
            print(f"  OK    {key:>3}  {name}")
            ok += 1
        except NotImplementedError:
            print(f"  未着手 {key:>3}  {name}")
            todo += 1
        except AssertionError as e:
            print(f"  NG    {key:>3}  {name}\n        → {e}")
            ng += 1
        except Exception:
            print(f"  NG    {key:>3}  {name}（エラーで止まりました）")
            print("        " + traceback.format_exc().strip().replace("\n", "\n        "))
            ng += 1
    print(f"\n  OK {ok} / NG {ng} / 未着手 {todo}")


if __name__ == "__main__":
    main()
