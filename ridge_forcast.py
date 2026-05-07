from __future__ import annotations

import argparse
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from pandas_datareader import data as pdr

from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, accuracy_score
from sklearn.preprocessing import StandardScaler

import time

warnings.filterwarnings("ignore")


# =========================
# 1) 下载数据
# =========================

def download_yahoo_prices(
    ticker: str,
    start: str = "2010-01-01",
    end: str | None = None,
    cache_dir: str = "cache",
    max_retries: int = 5,
    retry_sleep: int = 5,
) -> pd.DataFrame:
    """
    从 Yahoo Finance 下载日频行情。
    带本地缓存 + 重试 + 退避等待。
    """
    cache_path = Path(cache_dir)
    cache_path.mkdir(exist_ok=True, parents=True)

    cache_file = cache_path / f"yahoo_{ticker}_{start}_{end or 'none'}.csv"
    if cache_file.exists():
        print(f"读取缓存: {cache_file}")
        return pd.read_csv(cache_file, parse_dates=["date"])

    yf_end = None
    if end is not None:
        yf_end = (pd.to_datetime(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    last_error = None

    for i in range(max_retries):
        try:
            # 每次请求前稍微停一下，降低频率
            if i > 0:
                wait = retry_sleep * i
                print(f"第 {i+1} 次尝试，先等待 {wait} 秒再请求 Yahoo ...")
                time.sleep(wait)

            df = yf.download(
                ticker,
                start=start,
                end=yf_end,
                auto_adjust=False,
                progress=False,
                threads=False,
            )

            if df.empty:
                last_error = RuntimeError("下载结果为空")
                continue

            df = df.reset_index()
            df.columns = [c.lower().replace(" ", "_") for c in df.columns]

            if "date" not in df.columns and "datetime" in df.columns:
                df = df.rename(columns={"datetime": "date"})

            df.to_csv(cache_file, index=False)
            print(f"已保存缓存: {cache_file}")
            return df

        except Exception as e:
            last_error = e
            print(f"Yahoo 下载失败，第 {i+1}/{max_retries} 次：{e}")

    raise RuntimeError(f"多次重试后仍未下载到 {ticker} 的数据，最后错误：{last_error}")


def download_fred_series(
    series_id: str,
    start: str = "2010-01-01",
    end: str | None = None,
    cache_dir: str = "cache",
    sleep_seconds: float = 1.5,
) -> pd.DataFrame:
    """
    从 FRED 下载单个宏观时间序列。
    带本地缓存和请求间隔。
    """
    cache_path = Path(cache_dir)
    cache_path.mkdir(exist_ok=True, parents=True)

    cache_file = cache_path / f"fred_{series_id}_{start}_{end or 'none'}.csv"
    if cache_file.exists():
        print(f"读取缓存: {cache_file}")
        return pd.read_csv(cache_file, parse_dates=["date"])

    # 每次请求前暂停一下
    time.sleep(sleep_seconds)

    fred_end = None
    if end is not None:
        fred_end = (pd.to_datetime(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    s = pdr.get_data_fred(series_id, start=start, end=fred_end)
    s = s.reset_index().rename(columns={series_id: series_id.lower()})
    s.columns = [c.lower() for c in s.columns]

    s.to_csv(cache_file, index=False)
    print(f"已保存缓存: {cache_file}")
    return s


def build_dataset(
    ticker: str = "SPY",
    start: str = "2010-01-01",
    end: str | None = None,
    fred_names: list[str] | None = None,
) -> pd.DataFrame:
    """
    把价格数据和宏观数据合并在一起。
    """
    if fred_names is None:
        fred_names = ["FEDFUNDS", "CPIAUCSL", "GS10"]

    price = download_yahoo_prices(ticker=ticker, start=start, end=end)
    
    fred_frames = []
    for s in fred_names:
        fred_frames.append(download_fred_series(s, start=start, end=end))
        time.sleep(1)  # 每个 FRED 请求之间再停 1 秒

    df = price.copy()
    df["date"] = pd.to_datetime(df["date"])

    for fr in fred_frames:
        fr["date"] = pd.to_datetime(fr["date"])
        df = df.merge(fr, on="date", how="left")

    df = df.sort_values("date").reset_index(drop=True)
    fred_cols = [c.lower() for c in fred_names]
    df[fred_cols] = df[fred_cols].ffill()

    return df


# =========================
# 2) 特征工程
# =========================

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    先做最简单、最可解释的特征。
    """
    out = df.copy()

    out["close"] = out["close"].astype(float)
    out["ret_1"] = np.log(out["close"]).diff()
    out["target_next_ret"] = out["ret_1"].shift(-1)

    # 滞后收益
    for lag in [1, 2, 3, 5]:
        out[f"ret_lag_{lag}"] = out["ret_1"].shift(lag)

    # 滚动波动率
    for window in [5, 10, 20]:
        out[f"vol_{window}"] = out["ret_1"].rolling(window).std()
        out[f"mean_ret_{window}"] = out["ret_1"].rolling(window).mean()

    # 趋势类特征
    out["ma_5"] = out["close"].rolling(5).mean()
    out["ma_20"] = out["close"].rolling(20).mean()
    out["ma_gap"] = out["ma_5"] / out["ma_20"] - 1.0

    # 宏观变量变化
    for c in ["fedfunds", "cpiaucsl", "gs10"]:
        if c in out.columns:
            out[f"{c}_chg_1"] = out[c].diff()
            out[f"{c}_lag_1"] = out[c].shift(1)

    # 日历特征
    out["dow"] = out["date"].dt.dayofweek

    return out


# =========================
# 3) 滚动回测
# =========================

@dataclass
class PredictionRow:
    date: pd.Timestamp
    y_true: float
    y_pred: float


def rolling_ridge_forecast(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = "target_next_ret",
    train_size: int = 500,
) -> pd.DataFrame:
    """
    每次用过去 train_size 天训练，预测下一天。
    """
    work = df.dropna(subset=feature_cols + [target_col]).copy().reset_index(drop=True)

    rows: list[PredictionRow] = []

    for end in range(train_size, len(work)):
        train = work.iloc[end - train_size:end]
        test = work.iloc[end:end + 1]

        X_train = train[feature_cols].values
        y_train = train[target_col].values
        X_test = test[feature_cols].values

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        model = Ridge(alpha=1.0)
        model.fit(X_train_s, y_train)
        pred = float(model.predict(X_test_s)[0])

        rows.append(
            PredictionRow(
                date=pd.to_datetime(test["date"].iloc[0]),
                y_true=float(test[target_col].iloc[0]),
                y_pred=pred,
            )
        )

    return pd.DataFrame([r.__dict__ for r in rows])


def evaluate_predictions(pred_df: pd.DataFrame) -> dict:
    y_true = pred_df["y_true"].values
    y_pred = pred_df["y_pred"].values

    metrics = {
        "mse": mean_squared_error(y_true, y_pred),
        "mae": mean_absolute_error(y_true, y_pred),
        "directional_accuracy": accuracy_score(
            (y_true > 0).astype(int),
            (y_pred > 0).astype(int),
        ),
    }
    return metrics


# =========================
# 4) 参数解析
# =========================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Yahoo Finance + FRED rolling forecast baseline")

    parser.add_argument("--ticker", type=str, default="SPY", help="市场标的 ticker，例如 SPY, QQQ, AAPL")
    parser.add_argument("--start-date", type=str, default="2010-01-01", help="起始日期，格式 YYYY-MM-DD")
    parser.add_argument("--end-date", type=str, default="2026-01-01", help="截止日期，格式 YYYY-MM-DD")
    parser.add_argument(
        "--fred-series",
        type=str,
        nargs="+",
        default=["FEDFUNDS", "CPIAUCSL", "GS10"],
        help="FRED 序列名，多个用空格分隔",
    )
    parser.add_argument("--train-size", type=int, default=500, help="滚动训练窗口长度")
    parser.add_argument("--output-dir", type=str, default="outputs", help="输出目录")

    return parser.parse_args()


# =========================
# 5) 主程序
# =========================

def main() -> None:
    args = parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(exist_ok=True, parents=True)

    print("Downloading data ...")
    df = build_dataset(
        ticker=args.ticker,
        start=args.start_date,
        end=args.end_date,
        fred_names=args.fred_series,
    )
    print(f"Raw rows: {len(df)}")

    print("Building features ...")
    feat = add_features(df)

    feature_cols = [
        "ret_lag_1", "ret_lag_2", "ret_lag_3", "ret_lag_5",
        "vol_5", "vol_10", "vol_20",
        "mean_ret_5", "mean_ret_10", "mean_ret_20",
        "ma_gap", "dow",
        "fedfunds", "cpiaucsl", "gs10",
        "fedfunds_chg_1", "cpiaucsl_chg_1", "gs10_chg_1",
        "fedfunds_lag_1", "cpiaucsl_lag_1", "gs10_lag_1",
    ]
    feature_cols = [c for c in feature_cols if c in feat.columns]

    print(f"Using {len(feature_cols)} features")

    print("Running rolling forecast ...")
    pred_df = rolling_ridge_forecast(
        feat,
        feature_cols=feature_cols,
        train_size=args.train_size,
    )
    metrics = evaluate_predictions(pred_df)

    print("\nEvaluation")
    for k, v in metrics.items():
        print(f"{k}: {v:.6f}")

    feat.to_csv(out_dir / "dataset_with_features.csv", index=False)
    pred_df.to_csv(out_dir / "rolling_predictions.csv", index=False)

    print(f"\nSaved to: {out_dir.resolve()}")
    print("Next step: plot y_true vs y_pred, or split by regime later.")


if __name__ == "__main__":
    main()