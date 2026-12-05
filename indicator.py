"""利上げ織り込み指標：米国 3 か月物国債利回り − 実効 FF 金利

「市場が近いうちの利上げを織り込んでいるか」を金利差で測り、
点灯している日とそうでない日で、深セン成分指数のその後 20 営業日のリターンを比べる。

    python check.py        # 関数ごとの確認
    python indicator.py    # 全体を実行
"""
import numpy as np
import pandas as pd

THRESHOLD = 0.15   # 単位は %ポイント（= 15bp）。これ以上で「点灯」
HORIZON = 20       # 何営業日先のリターンを見るか
START, END = "2009-01-01", "2026-10-14"   # 集計に使う期間（研究で登録した期間）


# ---------------------------------------------------------------- 1
def load_rates(path):
    """米国金利の CSV を読む。列は date, DGS3MO, DFF（DGS3MO は休日が空欄）。

    戻り値：index が日付（昇順）、列が DGS3MO と DFF の DataFrame。空欄は NaN のまま残す。
    """
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.set_index("date").sort_index()
    return df[["DGS3MO", "DFF"]].astype(float)


# ---------------------------------------------------------------- 2
def load_close(path):
    """指数の終値 CSV を読む。列は date, close。

    戻り値：index が日付（昇順）、値が終値の Series。
    """
    df = pd.read_csv(path, parse_dates=["date"])
    s = df.set_index("date")["close"].sort_index()
    return s.astype(float)


# ---------------------------------------------------------------- 3
def align_to_ashare(rates, ashare_dates):
    """米国の金利を A 株の営業日に合わせる。先の情報を使わないことが一番大事。

    米国の t 日の値は、A 株の t 日の取引時間にはまだ出ていない。
    だから A 株の t 日には、t 日より前（t−1 日まで）の米国の値だけを使う。
    """
    # ① 米国側の欠測（休日）は直前の値で埋める
    filled = rates.ffill()
    # ② 日付を 1 日うしろへずらす：「t 日の行」に入っているのは t−1 日までに分かっていた値になる
    shifted = filled.shift(1, freq="D")
    # ③ A 株の営業日に合わせる。ちょうどの日付がなければ、それより前で一番近い行を使う
    return shifted.reindex(ashare_dates, method="ffill")


# ---------------------------------------------------------------- 4
def spread_and_lamp(aligned, threshold=THRESHOLD):
    """金利差と、点灯しているかどうかを返す。

    spread = DGS3MO − DFF、lit = spread が threshold 以上なら True（NaN の日は False）。
    """
    spread = aligned["DGS3MO"] - aligned["DFF"]
    lit = spread >= threshold          # NaN >= 0.15 は False になる
    return spread, lit


# ---------------------------------------------------------------- 5
def forward_return(close, horizon=HORIZON):
    """その日の終値から horizon 営業日後の終値までのリターン（%）。最後の horizon 日は NaN。"""
    # shift(-20) は「20 営業日あとの値をいまの行に持ってくる」
    return 100 * (close.shift(-horizon) / close - 1)


# ---------------------------------------------------------------- 6
def lit_vs_unlit(fwd, lit, spread, start=START, end=END):
    """点灯している日と、していない日で、その後のリターンの平均を比べる。

    集計に入れる日：start 以上 end 以下、かつ fwd と spread がどちらも NaN でない日。
    """
    idx = fwd.index
    mask = (idx >= start) & (idx <= end) & fwd.notna().values & spread.notna().values
    y = fwd[mask]
    flag = lit[mask]
    mean_lit = y[flag].mean()
    mean_unlit = y[~flag].mean()
    return {
        "n": int(mask.sum()),
        "n_lit": int(flag.sum()),
        "n_unlit": int((~flag).sum()),
        "mean_lit": float(mean_lit),
        "mean_unlit": float(mean_unlit),
        "diff": float(mean_lit - mean_unlit),
    }


# ---------------------------------------------------------------- 7
def yearly_block_bootstrap(fwd, lit, spread, start=START, end=END,
                           n_boot=3000, seed=0, min_days=20):
    """diff の 95% 区間を、年単位のブロック・ブートストラップで出す。

    20 日リターンは隣の日とほとんど同じ値になる（19 日分が重なる）。
    日単位で引き直すと、同じ情報を何度も数えて区間が狭く出すぎる。
    だから 1 年分をひとかたまりとして、年を重複ありで引き直す。
    """
    idx = fwd.index
    mask = (idx >= start) & (idx <= end) & fwd.notna().values & spread.notna().values
    y = fwd[mask].values
    flag = lit[mask].values
    years = idx[mask].year.values
    uniq = np.unique(years)
    rows_of = {yr: np.where(years == yr)[0] for yr in uniq}   # 年 → その年の行番号

    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        picked = rng.choice(uniq, size=len(uniq))             # 年を重複ありで引く
        rows = np.concatenate([rows_of[yr] for yr in picked])
        yy, ff = y[rows], flag[rows]
        if ff.sum() < min_days or (~ff).sum() < min_days:     # 片方が少なすぎる回は捨てる
            continue
        diffs.append(yy[ff].mean() - yy[~ff].mean())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(lo), float(hi)


# ---------------------------------------------------------------- main
def main():
    rates = load_rates("data/us_rates.csv")
    try:
        close = load_close("data/szci_close.csv")
    except FileNotFoundError:
        print("data/szci_close.csv がありません。指数データは再配布できないため、このリポジトリには含めていません。")
        print("data/README.md の形式で用意してから、もう一度実行してください。")
        return
    aligned = align_to_ashare(rates, close.index)
    spread, lit = spread_and_lamp(aligned)
    fwd = forward_return(close)
    res = lit_vs_unlit(fwd, lit, spread)
    lo, hi = yearly_block_bootstrap(fwd, lit, spread)
    print(f"対象 {res['n']} 日（点灯 {res['n_lit']} 日 / 非点灯 {res['n_unlit']} 日）")
    print(f"その後 {HORIZON} 営業日のリターン：点灯 {res['mean_lit']:.2f}% / 非点灯 {res['mean_unlit']:.2f}%")
    print(f"差 {res['diff']:.2f} ポイント、95% 区間 [{lo:.2f}, {hi:.2f}]（年単位のブロック・ブートストラップ）")


if __name__ == "__main__":
    main()
