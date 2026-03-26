import os
import uuid
from numba.core.target_extension import current_target
import pytz
import talib
import joblib
import optuna
import gspread
from math import floor
from time import sleep
from scipy import stats
import numpy as np
import pandas as pd
import configparser
import pymannkendall as mk
from oandapyV20 import API
from gspread.utils import rowcol_to_a1
from oandapyV20.exceptions import V20Error
import oandapyV20.endpoints.trades as trades
from xgboost import XGBClassifier, XGBRegressor
from dateutil.relativedelta import relativedelta
import oandapyV20.endpoints.accounts as accounts
from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
from google_auth_oauthlib.flow import InstalledAppFlow
from datetime import date, datetime, timezone, timedelta, UTC
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, mean_absolute_error
from oandapyV20.endpoints import pricing, instruments, orders, transactions


# Load config file
config = configparser.ConfigParser()
config_path = os.path.join(os.path.dirname(__file__), "..", "config.ini")
config.read(os.path.abspath(config_path))

# set up credentials for API
access_token = config["API"]["access_token"]
api = API(access_token=access_token, environment='practice')

# Google api access
G_TOKEN_PATH = config['GOOGLE']['TOKEN']
G_CREDS_PATH = config['GOOGLE']['CREDS']
SCOPES = ["https://www.googleapis.com/auth/spreadsheets",
          "https://www.googleapis.com/auth/drive"]

def google_api_authentication():
    """Refreshes access tokens for Google API."""
    creds = None
    if os.path.exists(G_TOKEN_PATH):
        creds = Credentials.from_authorized_user_file(G_TOKEN_PATH, SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(G_CREDS_PATH, SCOPES)
            creds = flow.run_local_server(port=0, prompt="consent")
        with open(G_TOKEN_PATH, "w") as f:
            f.write(creds.to_json())

    return gspread.authorize(creds), creds

def sanitize_for_sheets(df):
    df = df.copy()
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            df[col] = df[col].dt.strftime("%Y-%m-%d %H:%M:%S")
        elif pd.api.types.is_timedelta64_dtype(df[col]):
            df[col] = df[col].astype(str)
    df = df.astype(object).where(pd.notna(df), "")
    df = df.map(lambda v: v.isoformat() if isinstance(v, (datetime, date)) else v)
    return df

def write_df_in_chunks(ws, df, chunk_rows=500):
    ws.clear()
    ws.resize(rows=len(df) + 1, cols=len(df.columns))
    ws.update("A1", [df.columns.tolist()])

    for i in range(0, len(df), chunk_rows):
        chunk = df.iloc[i:i + chunk_rows]
        start_row = i + 2
        end_row = start_row + len(chunk) - 1
        end_col = len(df.columns)
        rng = f"A{start_row}:{rowcol_to_a1(end_row, end_col)}"
        chunk = chunk.copy()
        ws.update(rng, chunk.values.tolist(), value_input_option="RAW")

def build_rsi(df, close, end_window=14):

    df = df.sort_values('datetime').copy()

    for window_period in range(2,end_window+1):
        df[f'rsi_{window_period}'] = talib.RSI(df[close], timeperiod=window_period)
    return df

def measure_market_volatility(df, close, merge_col='custom_id'):

    tf_df = df.sort_values('datetime').copy()
    tf_df = tf_df.set_index('datetime')

    horizons = {
        '30m': 3,
        '1h': 6,
        '2h': 12,
        '6h': 36,
        '18h': 108
    }

    for name, window in horizons.items():
        tf_df[f'market_volatility_{name}'] = (
            tf_df[close]
            .rolling(window, closed='left')
            .std()
        )
    tf_df = tf_df.reset_index()

    df = df.merge(
        tf_df[[merge_col] + [f'market_volatility_{h}' for h in horizons.keys()]], # iter through field names for column selection
        on=merge_col,
        how='left'
    )

    return df

def build_macd(df, close, fast_window=[2, 3, 4, 5, 6], slow_window=[9, 12, 15, 18, 21]):

    df = df.sort_values('datetime').copy()

    windows = pd.DataFrame({'fast':fast_window, 'slow':slow_window})
    for window in windows.iterrows():
        fast = window[1].iloc[0]
        slow = window[1].iloc[1]

        macd, macdsignal, macdhist = talib.MACD(df[close], fastperiod=fast, slowperiod=slow, signalperiod=1)
        df[f'fast_macd_{fast}'] = macd
        df[f'slow_macd_signal_{slow}'] = macdsignal
        df[f'slow_macd_hist{slow}'] = macdhist

    return df

def build_adx(df, high, low, close , end_window=14):

    df = df.sort_values('datetime').copy()

    for window_period in range(2,end_window+1):
        df[f'adx_{window_period}'] = talib.ADX(df[high], df[low], df[close],timeperiod=window_period)
    return df

def build_adxr(df, high, low, close , end_window=14):

    df = df.sort_values('datetime').copy()

    for window_period in range(2,end_window+1):
        df[f'adxr_{window_period}'] = talib.ADXR(df[high], df[low], df[close],timeperiod=window_period)
    return df

def build_average_true_range (df, high, low, close, end_window=14):

    df = df.sort_values('datetime').copy()

    for window_period in range(2,end_window+1):
        df[f'atr_{window_period}'] = talib.ATR(df[high], df[low], df[close],timeperiod=window_period)
    return df

def build_std(df, close, end_window=14):

    df = df.sort_values('datetime').copy()

    for window_period in range(2, end_window+1):
        df[f'std_{window_period}'] = df[close].rolling(window_period).std()
        df[f'std_ewm_{window_period}'] = df[close].ewm(span=window_period, adjust=False).std()
    return df

def build_william_r (df, high, low, close, end_window=28):

    df = df.sort_values('datetime').copy()

    for window_period in range(2, end_window+1):
        df[f'willr_{window_period}'] = talib.WILLR(df[high], df[low], df[close], window_period)
    return df

def build_channel_commodity_index (df, high, low, close, end_window=28):

    df = df.sort_values('datetime').copy()

    for window_period in range(2, end_window+1):
        df[f'cci_{window_period}'] = talib.CCI(df[high], df[low], df[close], window_period)
    return df

def build_money_flow_index (df, high, low, close, volume, end_window=28):

    df = df.sort_values('datetime').copy()

    for window_period in range(2, end_window+1):
        df[f'mfi_{window_period}'] = talib.MFI(df[high], df[low], df[close], df[volume], window_period)
    return df

def build_moving_averages (df, close, start_window=14, end_window=28):

    df = df.sort_values('datetime').copy()

    for window_period in range(start_window, end_window+1):
        # Simple moving averages
        df[f"sma_{window_period}"] = df[close].rolling(window_period).mean()
        df[f"dist_sma_{window_period}"] = (df[close] - df[f"sma_{window_period}"]) / df[f"sma_{window_period}"]

        # Weighted averages
        df[f"ema_{window_period}"] = df[close].ewm(span=window_period, adjust=False).mean()
        df[f"dist_ema_{window_period}"] = (df[close] - df[f"ema_{window_period}"]) / df[f"ema_{window_period}"]

    return df

def build_parabolic_sar (df, high, low, end_window=24):

    df = df.sort_values('datetime').copy()

    sar_values = talib.SAR(df[high], df[low])
    df['psar'] = sar_values

    for window in range(2, end_window+1):
        df[f"psar_change_{window}"] = df['psar'].pct_change(window)
    return df

def build_stochastic (df, high, low, close, fast_window=[3, 6, 9, 12, 15, 18], slow_window=[12, 15, 18, 21, 24, 27]):

    df = df.sort_values('datetime').copy()

    group = 1
    windows = pd.DataFrame({'fast':fast_window, 'slow':slow_window})

    for window in windows.iterrows():
        fast = window[1].iloc[0]
        slow = window[1].iloc[1]

        slowk, slowd = talib.STOCH(df[high],
                            df[low],
                            df[close],
                            fastk_period=fast,
                            slowk_period=slow,
                            slowk_matype=0,
                            slowd_period=slow,
                            slowd_matype=0)
        df[f'stoch_k_{slow}_group{group}'] = slowk
        df[f'stoch_d_{slow}_group{group}'] = slowd

        group += 1

    return df

def build_bollinger_bands (df, close, start_window=15, end_window=30):

    df = df.sort_values('datetime').copy()

    for window_period in range(start_window,end_window+1):
        upper, middle, lower = talib.BBANDS(df[close], timeperiod=window_period, nbdevup=2, nbdevdn=2)
        df[f'bb_upper_{window_period}'] = upper
        df[f'bb_lower_{window_period}'] = lower
        df[f'bb_middle_{window_period}'] = middle
        df[f'bb_width_{window_period}'] = (df[f'bb_upper_{window_period}'] - df[f'bb_lower_{window_period}']) / df[f'bb_middle_{window_period}']
        df[f'bb_position_{window_period}'] = (df[close] - df[f'bb_lower_{window_period}']) / (df[f'bb_upper_{window_period}'] - df[f'bb_lower_{window_period}'])

    return df

def build_pct_change(df, close, end_window=12):

    df = df.sort_values('datetime').copy()

    for window_period in range(2, end_window+1):
        df[f'pct_change_{window_period}'] = df[close].pct_change(window_period)
        df[f'pct_change_volatility_{window_period}'] = df[close].pct_change().rolling(window_period).std()
    return df

def add_shifted_candles (df, high, low, close):

    df = df.sort_values('datetime').copy()

    df[f"prev_{high}"] = df[high].shift(1)
    df[f"prev_{low}"] = df[low].shift(1)
    df[f"prev_{close}"] = df[close].shift(1)

    return df

def build_previous_extreme_close (df, close, merge_col='custom_id', time_freq='1h'):

    tf_df = df.sort_values('datetime').copy()
    tf_df = tf_df.set_index('datetime')

    # Past 1-hour rolling extrema of close
    tf_df[f"prev_{time_freq}_max_close"] = tf_df[close].rolling(time_freq, closed='left').max()
    tf_df[f"prev_{time_freq}_min_close"] = tf_df[close].rolling(time_freq, closed='left').min()

    # Past 1-hour return, this time based percent change similar to pct_change but used on a rolling time series
    tf_df[f"prev_{time_freq}_return"] = tf_df[close].rolling(time_freq, closed='left').apply(lambda x:  x.iloc[-1] / x.iloc[0] - 1)

    # Past 1-hour trend (Mann-Kendall)
    def trend_func(x):
        if len(x) < 4:
            return 0
        t = mk.original_test(x)[0]
        return 1 if t=='increasing' else -1 if t=='decreasing' else 0

    # compute trend for previous hour, construct table to merger
    tf_df[f"prev_{time_freq}_trend"] = (tf_df[close].rolling(time_freq, closed='left').apply(lambda x: trend_func(x)))
    tf_df = tf_df.reset_index()

    tf_df = tf_df[[merge_col,
                   f"prev_{time_freq}_max_close",
                   f"prev_{time_freq}_min_close",
                   f"prev_{time_freq}_return",
                   f"prev_{time_freq}_trend"]]

    # Merge hourly extremes to original df
    df = df.merge(tf_df, on=merge_col, how='left')

    return df

def build_generic_exit_targets (df, close, merge_col='custom_id', time_freq='1h'):

    tf_df = df.sort_values('datetime').copy()
    tf_df = tf_df.set_index('datetime')

    # Future window extrema
    tf_df['future_max'] = tf_df[close].rolling(time_freq, closed='right').max().shift(-1)
    tf_df['future_min'] = tf_df[close].rolling(time_freq, closed='right').min().shift(-1)
    tf_df = tf_df.reset_index()

    # Merge future max/min
    df = df.merge(tf_df[[merge_col, 'future_max', 'future_min']], on=merge_col, how='left')

    df['take_profit'] = df.apply(lambda x:
           (x['future_max'] if (abs(x['future_max'] - x[close]) > abs(x['future_min'] - x[close])) else
            x['future_min'] if (abs(x['future_max'] - x[close]) < abs(x['future_min'] - x[close])) else
            np.nan), axis=1)

    df['stop_loss'] = df.apply(lambda x:
           (x['future_min'] if (abs(x['future_max'] - x[close]) > abs(x['future_min'] - x[close])) else
            x['future_max'] if (abs(x['future_max'] - x[close]) < abs(x['future_min'] - x[close])) else
            np.nan), axis=1)

    return df

def add_side_conditioned_exit_targets(data, strategies=['base_line', 'return_buildup', 'skew', 'bounce']):
    """
    Build side-conditioned target prices + distance targets per strategy.
    This is only used in trainig and tuning for proper direction alignment.
    """
    df = data.copy()

    pos_col_by_strategy = {
        "base_line": "base_line_position_encoded",
        "bounce": "bounce_position_encoded",
        "return_buildup": "return_buildup_position_encoded",
        "skew": "skew_position_encoded",
    }

    for strat in strategies:
        pos_col = pos_col_by_strategy.get(strat)
        if pos_col not in df.columns:
            continue

        # price targets conditioned by side
        df[f"{strat}_tp_target_price"] = np.where(
            df[pos_col] == 1, df["future_max"],
            np.where(df[pos_col] == 2, df["future_min"], np.nan)
        )
        df[f"{strat}_sl_target_price"] = np.where(
            df[pos_col] == 1, df["future_min"],
            np.where(df[pos_col] == 2, df["future_max"], np.nan)
        )

        # create a series dynamically definig pip size
        pip_size = df["instrument"].apply(get_pip_size)

        # distance targets in pips
        df[f"{strat}_tp_dist_pips"] = (df[f"{strat}_tp_target_price"] - df["mid.c"]).abs() / pip_size
        df[f"{strat}_sl_dist_pips"] = (df[f"{strat}_sl_target_price"] - df["mid.c"]).abs() / pip_size

        # stability caps/floors
        df[f"{strat}_tp_dist_pips"] = df[f"{strat}_tp_dist_pips"].clip(lower=0.5, upper=300)
        df[f"{strat}_sl_dist_pips"] = df[f"{strat}_sl_dist_pips"].clip(lower=0.5, upper=300)

    return df

def feature_selection (df, exclude_list=None):

    # patterns to look for in column
    patterns = (
        'rsi','market_volatility', 'macd','adx','adxr','atr',
        'std','willr','cci','mfi', 'ema','sma','ewm','psar',
        'stoch','bb','pct','prev', 'complete_encoded',
    )

    # match patterns
    columns = [
        col for col in df.columns
        if any(p in col.lower() for p in patterns)
    ]

    # if a eclsuion list was provided
    if exclude_list is not None:
        columns = [col for col in columns if col not in exclude_list]

    return columns

def clean_order_id(v):
    if pd.isna(v):
        return pd.NA
    s = str(v).strip()
    if s in {"", "<NA>", "nan", "None", "0", "0.0"}:
        return pd.NA
    try:
        return str(int(float(s)))
    except Exception:
        return s

def enforce_datatype(df):
    df = df.copy()

    if "datetime" in df.columns:
        df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce", utc=True)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce", utc=True)
    if "open_time" in df.columns:
        df["open_time"] = pd.to_datetime(df["open_time"], errors="coerce", utc=True)
    if "close_time" in df.columns:
        df["close_time"] = pd.to_datetime(df["close_time"], errors="coerce", utc=True)

    # Protect ID cols first
    if "submit_txn_id" in df.columns:
        df["submit_txn_id"] = df["submit_txn_id"].map(clean_order_id).astype("string")
    if "fill_txn_id" in df.columns:
        df["fill_txn_id"] = df["fill_txn_id"].map(clean_order_id).astype("string")
    if "trade_opened_id" in df.columns:
        df["trade_opened_id"] = df["trade_opened_id"].map(clean_order_id).astype("string")
    if "fill_order_id" in df.columns:
        df["fill_order_id"] = df["fill_order_id"].map(clean_order_id).astype("string")
    if "cancel_txn_id" in df.columns:
        df["cancel_txn_id"] = df["cancel_txn_id"].map(clean_order_id).astype("string")
    if "last_txn_id" in df.columns:
        df["last_txn_id"] = df["last_txn_id"].map(clean_order_id).astype("string")
    for c in ["account_id", "custom_id", "submit_txn_id", "fill_txn_id", "trade_opened_id",
              "fill_order_id", "cancel_txn_id", "last_txn_id"]:
        if c in df.columns:
            df[c] = df[c].astype("string")

    float_col_patterns = (
        "volume", "mid.", "rsi", "market_volatility", "macd", "adx", "adxr", "atr",
        "std", "willr", "cci", "mfi", "ema", "sma", "ewm", "psar", "stoch", "bb",
        "pct", "prev", "candle_trigger", "predicted_", "planned_",
        "_usd", "_size", "_price", "slippage"
    )
    for col in df.columns:
        col_l = col.lower()
        if col in {"order_id", "account_id", "custom_id"}:
            continue
        if any(pat in col_l for pat in float_col_patterns):
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

    str_col_patterns = (
        "instrument", "str_date", "utc", "str_utc", "base_line_position", "log_position", "bounce_position", "skew_position",
        "return_buildup_position", "entry_model_used", "entry_exec_state", "base_line_position",
        "submit_txn_type", "fill_txn_type", "cancel_txn_type", "skip_reason", "tp_model_used", "sl_model_used"
    )
    for col in df.columns:
        if any(pat in col.lower() for pat in str_col_patterns):
            df[col] = df[col].astype("string")

    int_col_patterns = ("_encoded",)
    for col in df.columns:
        if any(pat in col.lower() for pat in int_col_patterns):
            s = df[col].astype("string").replace({"<NA>": None, "nan": None, "None": None, "": None})
            df[col] = pd.to_numeric(s, errors="coerce").round(0).astype("float64")

    return df

def get_pip_size(instrument):
    return 0.01 if str(instrument).upper().endswith("JPY") else 0.0001

def encode_completed_candles(df, completed_candle_col):
    df = df.copy()
    df['complete_encoded'] = df[completed_candle_col].map({True: 0, False: 1})

    return df

def build_blc_trend(df, close, merge_col, hours, candle_type):

    '''Used to identify trend line for base line classifier,
    CANDLE TYPE MUST BE IN THE UNITS OF MINUTES'''

    tf_df = df.sort_values('datetime').copy()

    # Calculate proper rolling window
    window = int(hours * 60 / candle_type)

    def trend_func(x):
        if len(x) < 6:
            return 0
        t = mk.original_test(x)[0]
        return 1 if t=='increasing' else -1 if t=='decreasing' else 0

    tf_df['blc_trend'] = (
        tf_df[close]
        .rolling(window, closed='left')
        .apply(lambda x: trend_func(x))
        .fillna(0)
    )

    df = df.merge(tf_df[[merge_col, 'blc_trend']], on=merge_col, how='left')

    return df

def baseline_classifier_position (df):
    '''Thise function defines the position to take based on the old systems logic
    predicting the bounce of the market, only used for base_line_classifier function'''

    df = df.copy()

    def decide (x):

        # Step 1 - safe guard for NaNs
        if pd.isna(x['blc_rsi']) or pd.isna(x['blc_stoch']) or pd.isna(x['blc_adx']):
            return 'hold'

        # step 2 - account for trend logic
        base_condition = ( # Base condition from old system entry
                            (x['blc_rsi'] > 30) and (x['blc_rsi'] < 70) and
                            ((x['blc_stoch'] > 60) or (x['blc_stoch'] < 40)) and
                            (x['blc_adx'] <= 45)
                        )

        if not base_condition:
            return 'hold'

        if x['blc_trend'] == 1:
            return 'sell'
        elif x['blc_trend'] == -1:
            return 'buy'
        else:
            return 'hold'

    df['base_line_position'] = df.apply(decide, axis=1)
    return df

def position_encoder (x):
    # -1 may not work with some ml models
    return 1 if x == 'buy' else 2 if x == 'sell' else 0

def create_classifier_position (df, close, target_max_col, target_min_col, baseline_hours=None, base_line_candle_type=None,
                                merge_col='custom_id', base_line_classifier=True, logistic_classifier=True,
                                return_build_up_classifier=True):
    '''This classifier is based on my old trade entry logic'''


    # ===== 1. Baseline classifier =====
    if base_line_classifier:
        classify_data = df.copy()
        # Compute average across each row for each indicator
        classify_data['blc_rsi'] = classify_data[[c for c in df.columns if 'rsi' in c]].apply(np.mean, axis=1)
        classify_data['blc_stoch'] = classify_data[[c for c in df.columns if 'stoch' in c]].apply(np.mean, axis=1)
        classify_data['blc_adx'] = classify_data[[c for c in df.columns if 'adx_' in c]].apply(np.mean, axis=1)
        classify_data = build_blc_trend(classify_data, close , merge_col, hours=baseline_hours, candle_type=base_line_candle_type)
        classify_data = baseline_classifier_position(classify_data)

        # position encoder
        classify_data['base_line_position_encoded'] = classify_data['base_line_position'].apply(position_encoder)

        # Base line postition
        df = df.merge(classify_data[[merge_col, 'base_line_position', 'base_line_position_encoded']], on=merge_col, how='left')

    # ===== 2. Logistic-style direction classifier =====
    if logistic_classifier:
        classify_data = df.copy()

        # ===== 2.A. Base Logistic position =====
        classify_data['log_position'] = classify_data.apply(lambda x:
                                     (
                                         'buy' if abs(x[target_max_col]-x[close]) > abs(x[target_min_col] - x[close]) else
                                         'sell' if abs(x[target_max_col]-x[close]) < abs(x[target_min_col] - x[close]) else
                                         'hold'
                                     ), axis=1
                                     )
        # simple position encoder
        classify_data['log_position_encoded'] = classify_data['log_position'].apply(lambda x: position_encoder(x))

        # ===== 2.B Logistic-style skew position =====

        log_ret = np.log(classify_data['mid.c']/classify_data['mid.c'].shift(1))
        log_ret = np.clip(log_ret, -3, 3) # Clip extremes

        classify_data['log_ret_skew'] = (
            log_ret
            .rolling(12) # <----- POSSIBLY CHANGE TO BE DYNAMIC??????????
            .apply(lambda x: stats.skew(x), raw=True)
        )

        def apply_skew_filter(row):
            pos = row['log_position']
            skew = row['log_ret_skew']

            # Always respect hold
            if pos == 'hold' or pd.isna(skew):
                return 'hold'

            # Veto logic
            if pos == 'buy' and skew < -0.3:
                return 'hold'  # cancel buy
            if pos == 'sell' and skew > 0.3:
                return 'hold'  # cancel sell

            # Extreme risk → flatten
            if abs(skew) > 1.0:
                return 'hold'

            return pos

        classify_data['skew_position'] = (
            classify_data
            .apply(apply_skew_filter, axis=1)
        )

        classify_data['skew_position_encoded'] = classify_data['skew_position'].apply(lambda x: position_encoder(x))

        # ===== 2.C Logistic-style bounce position =====

        def bounce_decide (x):
            '''This function attempts to predict the bounce in market change,
            it is built on top of the base logistic position'''

            if x.iloc[0] > x.iloc[1] < x.iloc[2] < x.iloc[3] < x.iloc[4]:
                return -1 # bearish bounce
            elif x.iloc[0] < x.iloc[1] > x.iloc[2] > x.iloc[3] > x.iloc[4] :
                return 1 # bullish bounce
            else:
                return 0

        classify_data['log_position_bounce'] = (
            log_ret  # or whatever series this is
            .rolling(5)
            .apply(bounce_decide, raw=False)
        ).map({1:'buy', -1:'sell', 0:'hold'}).fillna('hold')

        classify_data['log_position_bounce'] = (classify_data
                                                .apply(lambda row:
                                                       'hold'
                                                       if row['log_position'] == 'hold' else
                                                       row['log_position'] if row['log_position'] == row['log_position_bounce']
                                                       else 'hold', axis=1))

        classify_data['bounce_position_encoded'] = classify_data['log_position_bounce'].apply(lambda x: position_encoder(x))

        df = df.merge(classify_data[[merge_col, 'log_position', 'skew_position_encoded',
                                    'log_position_bounce', 'bounce_position_encoded']],
                      on=merge_col, how='left')




    # ===== 3. Return buildup classifier =====
    if return_build_up_classifier:
        classify_data = df.copy()

        # return build-up position decision
        def rbu_decide (x):
            '''This function decide the posiiton based on 3 consecutive returns in a direction'''
            if x.iloc[0] > x.iloc[1] > x.iloc[2]:
                return -1
            elif x.iloc[0] < x.iloc[1] < x.iloc[2]:
                return 1
            else:
                return 0

        # Filter for proper pct change column
        pct_cols = [c for c in df.columns if 'pct_change' in c]

        # Compute average across each row
        classify_data['rbu_pct_change'] = classify_data[[c for c in pct_cols if 'pct_change_volatility' not in c]].apply(np.mean, axis=1)
        classify_data['return_buildup_position'] = (classify_data['rbu_pct_change']
                                                    .rolling(3, closed='left')
                                                    .apply(rbu_decide)
                                                    .map({1:'buy', -1:'sell', 0:'hold'})).fillna('hold')
        # position encoder
        classify_data['return_buildup_position_encoded'] = classify_data['return_buildup_position'].apply(lambda x: position_encoder(x))


        df = df.merge(classify_data[[merge_col, 'return_buildup_position', 'return_buildup_position_encoded']],
                      on=merge_col, how='left')

    return df

def get_latest_model_in_log(model_type, position, exit_type):

	# If folder or no files exist in XGBOOST calibration go to base model
	if os.path.exists(f'./models/all_models'):
		# path exists, get latest calibrated xgboost models
		path = f'./models/all_models/{model_type}'
		models = [f for f in os.listdir(path) if os.path.isfile(os.path.join(path, f))]
		models_path = [f for f in models if position.lower() in f.lower() if exit_type.lower() in f.lower()]
		models_path.sort(reverse=True) # Sort for most recent
	else:
		models_path = []

	if models_path != []:
		model_path = models_path[0] # grab latest model
		model_path = path + '/' + model_path
		current_xgb_model = joblib.load(model_path)

	else:
		# start with base model
		path = f'./models/base_models'
		models = [f for f in os.listdir(path) if os.path.isfile(os.path.join(path, f))]
		model_path = [f for f in models if position.lower() in f.lower() if exit_type.lower() in f.lower()][0]
		model_path = path + '/' + model_path

		# Assume booster file does not exist the same base name as the pkl file
		current_xgb_model = joblib.load(model_path)

	return current_xgb_model, model_path

def get_active_exit_model_for_production(model_type, position, exit_type):
    '''Active models are the models that performs the best on a weekly basis per stat'''

    # If folder or no files exist in XGBOOST calibration go to base model
    if os.path.exists(f'./models/production/{model_type}'):
        path = f'./models/production/{model_type}'
        models = [f for f in os.listdir(path) if os.path.isfile(os.path.join(path, f))]
        models_path = [f for f in models if position.lower() in f.lower() if exit_type.lower() in f.lower()]

        if models_path != []:
            model_path = models_path[0]
            model_path = path + '/' + model_path
            production_model = joblib.load(model_path)

            return (production_model, model_path)
        else:
            print('No active models in production path')
            return None
    else:
        print('No active models in production path')
        return None

def get_active_entry_model_for_production(model_type):
    '''Active models are the models that performs the best on a weekly basis per stat'''

    # If folder or no files exist in XGBOOST calibration go to base model
    if os.path.exists(f'./models/production/{model_type}'):
        path = f'./models/production/{model_type}'
        models = [f for f in os.listdir(path) if os.path.isfile(os.path.join(path, f))]
        models_path = [f for f in models if 'classification' in f.lower()]

        if models_path != []:
            model_path = models_path[0]
            model_path = path + '/' + model_path
            production_model = joblib.load(model_path)

            return (production_model, model_path)
        else:
            print('No active models in production path')
            return None
    else:
        print('No active models in production path')
        return None

def convert_candles_to_dataframe(data):

    instrument = data["instrument"]
    data = pd.DataFrame(pd.json_normalize(data["candles"]))

    # parse once from OANDA ISO timestamp
    ts = pd.to_datetime(data["time"],
        format="ISO8601",   # explicit parser, no per-row inference
        utc=True,
        errors="coerce"
    ).dt.tz_convert(None)

    # keep your expected fields
    data["str_date"] = ts.dt.strftime("%Y-%m-%d")
    data["str_utc"] = ts.dt.strftime("%H:%M:%S")
    data["instrument"] = instrument

    # numeric conversions
    data["mid.o"] = pd.to_numeric(data["mid.o"], errors="coerce")
    data["mid.h"] = pd.to_numeric(data["mid.h"], errors="coerce")
    data["mid.l"] = pd.to_numeric(data["mid.l"], errors="coerce")
    data["mid.c"] = pd.to_numeric(data["mid.c"], errors="coerce")

    # derived datetime fields (same shape as before)
    data["utc"] = ts.dt.time
    data["date"] = ts.dt.date
    data["datetime"] = ts

    # optional: drop original time after parsing
    data.drop("time", axis=1, inplace=True)

    return data.reindex(columns = ['instrument','date','utc','complete','volume','mid.o',
                                  'mid.h','mid.l','mid.c','str_date','str_utc','datetime'])

def get_candles(data_lookback_in_hours, candle_type_in_mins, exclude_targets=True):

    r = instruments.InstrumentsCandles(instrument='EUR_USD', params={"granularity": "M" + str(candle_type_in_mins)})

    look_back = int(np.ceil(data_lookback_in_hours * 60 / candle_type_in_mins))

    # retry wrapper
    for i in range(3):
        try:
            raw = api.request(r)
            break
        except V20Error as e:
            print(f"Oanda error (attempt {i+1}/3): {e}")
            sleep(5 * (i + 1))
    else:
        raise

    # Convert data and establish inidcators and analysis
    data = convert_candles_to_dataframe(raw)[-look_back:]

    data['custom_id'] = [str(uuid.uuid4()) for _ in range(len(data))]
    # Label Encoding
    data = encode_completed_candles(data, 'complete')

    # Add indicator collumns
    data = build_rsi(data, 'mid.c')
    data = measure_market_volatility(data, 'mid.c')
    data = build_macd(data, 'mid.c')
    data = build_adx(data, 'mid.h', 'mid.l', 'mid.c')
    data = build_adxr(data, 'mid.h', 'mid.l', 'mid.c')
    data = build_average_true_range(data, 'mid.h', 'mid.l', 'mid.c')
    data = build_std(data, 'mid.c')
    data = build_william_r(data, 'mid.h', 'mid.l', 'mid.c')
    data = build_channel_commodity_index(data, 'mid.h', 'mid.l', 'mid.c')
    data = build_money_flow_index(data, 'mid.h', 'mid.l', 'mid.c', 'volume')
    data = build_moving_averages(data, 'mid.c')
    data = build_parabolic_sar(data, 'mid.h', 'mid.l')
    data = build_stochastic(data, 'mid.h', 'mid.l', 'mid.c')
    data = build_bollinger_bands(data, 'mid.c')
    data = build_pct_change(data, 'mid.c')
    data = add_shifted_candles(data, 'mid.h', 'mid.l', 'mid.c')

    # dataset formatting
    data = build_previous_extreme_close(data, 'mid.c')
    data = build_generic_exit_targets(data, 'mid.c')

    # Classifications
    data = create_classifier_position(data, 'mid.c', 'future_max', 'future_min', 1.5, candle_type_in_mins)

    if exclude_targets:
        data = data.drop(['take_profit', 'stop_loss', 'future_max', 'future_min'], axis=1)

    return data

def get_model_training_data (lookback_period_months, candle_type_in_mins):

    chunks = []
    to_dt = datetime.now(pytz.utc)
    cutoff_dt = to_dt - relativedelta(months=lookback_period_months)

    while to_dt > cutoff_dt:

        end = to_dt.astimezone(pytz.utc)
        start = max((end - relativedelta(days=7)), cutoff_dt)

        r = instruments.InstrumentsCandles(
            instrument='EUR_USD',
            params={
                "granularity": "M" + str(candle_type_in_mins),
                "from": start.isoformat().replace("+00:00", "Z"),
                "to": end.isoformat().replace("+00:00", "Z"),
            }
        )

        raw = None
        for attempt in range(3):
            try:
                raw = api.request(r)
                break
            except Exception as e:
                print(f"candle request failed ({attempt+1}/3): {e}")
                sleep(5 * (attempt + 1))

        if (raw is None) or ("candles" not in raw) or (not raw["candles"]) or (not isinstance(raw["candles"][0], dict)) or ("time" not in raw["candles"][0]):
            to_dt = start - relativedelta(minutes=candle_type_in_mins)
            print(f"Skipping window {start} -> {end} (no candles)")
            continue

        df = convert_candles_to_dataframe(raw)
        if df.empty:
            to_dt = start - relativedelta(minutes=candle_type_in_mins)
            continue

        chunks.append(df)
        to_dt = start - relativedelta(minutes=candle_type_in_mins)

    data = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
    data['custom_id'] = [str(uuid.uuid4()) for _ in range(len(data))]
    # Label Encoding
    data = encode_completed_candles(data, 'complete')

    # Add indicator collumns
    data = build_rsi(data, 'mid.c')
    data = measure_market_volatility(data, 'mid.c')
    data = build_macd(data, 'mid.c')
    data = build_adx(data, 'mid.h', 'mid.l', 'mid.c')
    data = build_adxr(data, 'mid.h', 'mid.l', 'mid.c')
    data = build_average_true_range(data, 'mid.h', 'mid.l', 'mid.c')
    data = build_std(data, 'mid.c')
    data = build_william_r(data, 'mid.h', 'mid.l', 'mid.c')
    data = build_channel_commodity_index(data, 'mid.h', 'mid.l', 'mid.c')
    data = build_money_flow_index(data, 'mid.h', 'mid.l', 'mid.c', 'volume')
    data = build_moving_averages(data, 'mid.c')
    data = build_parabolic_sar(data, 'mid.h', 'mid.l')
    data = build_stochastic(data, 'mid.h', 'mid.l', 'mid.c')
    data = build_bollinger_bands(data, 'mid.c')
    data = build_pct_change(data, 'mid.c')
    data = add_shifted_candles(data, 'mid.h', 'mid.l', 'mid.c')

    # dataset formatting
    data = build_previous_extreme_close(data, 'mid.c')
    data = build_generic_exit_targets(data, 'mid.c')

    # Classifications
    data = create_classifier_position(data, 'mid.c', 'future_max', 'future_min', 1.5, candle_type_in_mins)
    data = add_side_conditioned_exit_targets(data) # creates <strat>_tp_dist_pips / <strat>_sl_dist_pips

    return data

def entry_strategy_tuning(df, strategy, target_col, current_best_params, save_date, seed=42, n_trials=50):

    test_data = df.copy()
    features = feature_selection(test_data)
    X = test_data[features].replace([np.inf, -np.inf], np.nan)
    y = pd.to_numeric(test_data[target_col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    valid = y.notna()
    X = X.loc[valid] # Filter rows where taget is not inf to avoid errors
    y = y.loc[valid].astype(int) # Filter rows where taget is not inf to avoid errors

    print(y.value_counts(normalize=True))

    x_train_full, x_test, y_train_full, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    x_train, x_valid, y_train, y_valid = train_test_split(x_train_full, y_train_full, test_size=0.2, shuffle=False)

    # ============ Step 1 - Set up parameters ============

    def objective (trial):

        new_params = {
                "n_estimators": trial.suggest_int("n_estimators",
                                                  max(100, current_best_params['n_estimators']-150),
                                                  current_best_params['n_estimators']+150),
                "max_depth": trial.suggest_int("max_depth",
                                               max(2, current_best_params["max_depth"]-2),
                                               current_best_params['max_depth']+2),
                "learning_rate": trial.suggest_float("learning_rate",
                                                     max(0.007, current_best_params["learning_rate"] * 0.5),
                                                     current_best_params['learning_rate'] * 1.5, log=True),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
                "gamma": trial.suggest_float("gamma", 0, 5),
                "reg_alpha": trial.suggest_float("reg_alpha", 0, 5),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10, log=True),

                # fixed useful settings
                "objective": "multi:softprob",
                "num_class": 3,
                "tree_method": "hist",
                "eval_metric": "mlogloss"
            }

        new_model = XGBClassifier(**new_params)

        new_model.fit(
            x_train, y_train,
            eval_set=[(x_valid, y_valid)],
            verbose=False,
            early_stopping_rounds=50 # <-- Helps with quicker testing
        )

        preds = new_model.predict(x_valid)
        score = f1_score(y_valid, preds, average="macro")

        return score

    # ============ Step 2 - Run Study ============

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    base_line_params = dict(current_best_params)
    base_line_params.update({
        "objective":"multi:softprob",
        "num_class":3,
        "tree_method":"hist",
        "eval_metric":"mlogloss"})
    study.enqueue_trial(base_line_params)
    study.optimize(objective, n_trials=n_trials)

    print("Best Score:", study.best_value)
    print("Best Params:", study.best_params)

    # ============ Step 3 - fit and test ============

    # baseline test score using current params
    baseline_model = XGBClassifier(**base_line_params)
    baseline_model.fit(x_train_full, y_train_full)
    baseline_preds = baseline_model.predict(x_test)
    baseline_f1 = f1_score(y_test, baseline_preds, average="macro")

    # candidate score
    candidate_params = dict(study.best_params)
    candidate_params.update({
        "objective":"multi:softprob",
        "num_class":3,
        "tree_method":"hist",
        "eval_metric":"mlogloss"
    })
    candidate_model = XGBClassifier(**candidate_params)
    candidate_model.fit(x_train_full, y_train_full)
    candidate_preds = candidate_model.predict(x_test)
    candidate_f1 = f1_score(y_test, candidate_preds, average="macro")

    # ============ Step 4 - promote best models ============

    if candidate_f1 > baseline_f1 + 0.002: #<--- add buffer to only update if candidate model is significant
        best_params = candidate_params
        print(f"New {strategy} classification model accepted")
    else:
        best_params = base_line_params
        print(f"Current {strategy} classification accepted")

    # refit full dataset
    final_model = XGBClassifier(**best_params)
    final_model.fit(X, y)


    # ============ Step 5 - Delete production models and save winners  ============
    # Collect all files in production per strategy
    all_files_to_remove = []
    production_path = Path(f"./models/production/{strategy}")
    models = [str(item) for item in production_path.iterdir() if '.pkl' in str(item)]
    files_to_remove = [str(m) for m in models if 'classification' in str(m).lower()] # Avoid exit models
    all_files_to_remove.extend(files_to_remove)

    # Remove models in production path
    for path in all_files_to_remove:
        if path is not None:
            os.remove(path)
    print("Production Paths Cleared")

    # Save new model
    os.makedirs(f'./models/all_models/{strategy}', exist_ok=True) # <--- Make sure directory exists
    joblib.dump(final_model, f'./models/all_models/{strategy}/{strategy}_classification_{save_date}.pkl')
    os.makedirs(f'./models/production/{strategy}', exist_ok=True)
    joblib.dump(final_model, f'./models/production/{strategy}/{strategy}_classification_{save_date}.pkl')

    return study.best_value, best_params, candidate_f1 > baseline_f1

def exit_strategy_tuning (df, strategy, target_col, position_encoded, current_best_params, save_date, seed=42, n_trials=50):

    # filter for proper trade direction col
    if strategy == 'base_line':
        pos_enc_col = 'base_line_position_encoded'
    elif strategy == 'bounce':
        pos_enc_col = 'bounce_position_encoded'
    elif strategy == 'return_buildup':
        pos_enc_col = 'return_buildup_position_encoded'
    elif strategy == 'skew':
        pos_enc_col = 'skew_position_encoded'
    else:
        print(f"Given strategy, {strategy}, is not unknown")
        return np.nan, np.nan, np.nan

    pos_data  = df[df[pos_enc_col] == position_encoded].copy()

    features = feature_selection(pos_data)
    X = pos_data[features].replace([np.inf, -np.inf], np.nan)
    y_raw = pd.to_numeric(pos_data[target_col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    valid = y_raw.notna()
    X = X.loc[valid] # Filter rows where taget is not inf to avoid errors
    y_raw = y_raw.loc[valid] # Filter rows where taget is not inf to avoid errors
    y = np.log1p(y_raw) # log results since it is now in distance


    x_train_full, x_test, y_train_full, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    x_train, x_valid, y_train, y_valid = train_test_split(x_train_full, y_train_full, test_size=0.2, shuffle=False)

    # ============ Step 1 - Set up parameters ============
    def objective(trial):
        new_params = {
            "n_estimators": trial.suggest_int("n_estimators",
                                              max(150, current_best_params['n_estimators']-150),
                                              current_best_params['n_estimators']+150),
            "max_depth": trial.suggest_int("max_depth",
                                           max(2, current_best_params["max_depth"]-2),
                                           current_best_params['max_depth']+2),
            "learning_rate": trial.suggest_float("learning_rate",
                                                 max(0.02, current_best_params["learning_rate"] * 0.5),
                                                 current_best_params['learning_rate'] * 1.5, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 5, 30),
            "gamma": trial.suggest_float("gamma", 0, 5),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.5, 5),
            "reg_lambda": trial.suggest_float("reg_lambda", 1, 10),
            "objective": "reg:pseudohubererror",
            "eval_metric": "mae",
            "tree_method": "hist",
        }

        new_model = XGBRegressor(**new_params)

        new_model.fit(
            x_train, y_train,
            eval_set=[(x_valid, y_valid)],
            verbose=False,
            early_stopping_rounds=50 # <-- Helps with quicker testing
        )

        preds = new_model.predict(x_valid)
        return -mean_absolute_error(np.expm1(y_valid), np.expm1(preds))

    # ============ Step 2 - Run Study ============
    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    base_line_params = dict(current_best_params)
    base_line_params.update({
        "objective": "reg:pseudohubererror",
        "eval_metric": "mae",
        "tree_method": "hist"})
    study.enqueue_trial(base_line_params)
    study.optimize(objective, n_trials=n_trials)

    print("Best Score:", study.best_value)
    print("Best Params:", study.best_params)

    # ============ Step 3 - Final fit and test ============

    # baseline test score using current params
    baseline_model = XGBRegressor(**base_line_params)
    baseline_model.fit(x_train_full, y_train_full)
    baseline_preds = baseline_model.predict(x_test)
    baseline_mae = mean_absolute_error(np.expm1(y_test), np.expm1(baseline_preds))

    # candidate score
    candidate_params = dict(study.best_params)
    candidate_params.update({
        "objective": "reg:pseudohubererror",
        "eval_metric": "mae",
        "tree_method": "hist"
    })
    candidate_model = XGBRegressor(**candidate_params)
    candidate_model.fit(x_train_full, y_train_full)
    candidate_preds = candidate_model.predict(x_test)
    candidate_mae = mean_absolute_error(np.expm1(y_test), np.expm1(candidate_preds))

    # ============ Step 4 - promote best models ============

    # organize file name set up
    if position_encoded == 1:
        pos = 'buy'
    elif position_encoded == 2:
        pos = 'sell'

    if "_tp_" in target_col.lower():
        exit_type = "TP"
    elif "_sl_" in target_col.lower():
        exit_type = "SL"
    else:
        raise ValueError(f"Unknown exit target_col: {target_col}")

    # Compare tests
    if baseline_mae > candidate_mae * 1.002: #<--- add buffer to only update if candidate model is significant
        best_params = candidate_params
        print(f"New Strategy:{strategy}, Encoded Position:{position_encoded}, target:{target_col} model accepted")
    else:
        best_params = base_line_params
        print(f"Current Strategy:{strategy}, Encoded Position:{position_encoded}, target:{target_col} model accepted")

    # refit full dataset
    final_model = XGBRegressor(**best_params)
    final_model.fit(X, y)

    # ============ Step 5 - Delete production models and save winners  ============
    # Collect all files in production per strategy
    all_files_to_remove = []
    production_path = Path(f"./models/production/{strategy}")
    models = [str(item) for item in production_path.iterdir() if '.pkl' in str(item)]
    files_to_remove = [str(m) for m in models if 'regression' in str(m).lower()] # Avoid exit models
    all_files_to_remove.extend(files_to_remove)

    # Remove models in production path
    for path in all_files_to_remove:
        if path is not None:
            os.remove(path)
    print("Production Paths Cleared")

    # Save new model
    os.makedirs(f'./models/all_models/{strategy}', exist_ok=True) # <--- Make sure directory exists
    joblib.dump(final_model, f'./models/all_models/{strategy}/{strategy}_regression_{pos}_{exit_type}_{save_date}.pkl')
    os.makedirs(f'./models/production/{strategy}', exist_ok=True)
    joblib.dump(final_model, f'./models/production/{strategy}/{strategy}_regression_{pos}_{exit_type}_{save_date}.pkl')

    return candidate_params, best_params, baseline_mae > candidate_mae

def position_size_units(
    entry_price,
    stop_price,
    instrument="EUR_USD",
    account_balance=1000.0,
    risk_pct=0.002,
    lot_size=1000,
    fx_rate_to_usd=None
):
    """
    Returns position size in *units* (what Oanda expects).

    Notes:
    - `risk_pct` is fraction of account balance you are willing to lose.
    - `lot_size` lets you round the final units to a flexible trade size.
    - For USD account:
        * If USD is quote (EUR/USD), pip value in USD is straightforward.
        * If USD is base (USD/JPY), pip value depends on price.
        * If USD is neither (EUR/GBP), you need fx_rate_to_usd for the quote currency.
    """

    entry_price = float(entry_price)
    stop_price = float(stop_price)

    # Risk in USD
    risk_usd = account_balance * risk_pct

    # Pip size (JPY pairs use 0.01)
    pip_size = 0.01 if instrument.endswith("JPY") else 0.0001

    # Stop distance in pips
    stop_pips = abs(entry_price - stop_price) / pip_size
    if stop_pips == 0:
        raise ValueError("Stop distance is zero.")

    # Figure out pip value per unit (in USD)
    base, quote = instrument.split("_")

    if quote == "USD":
        # EUR/USD, GBP/USD etc.
        pip_value_per_unit_usd = pip_size

    elif base == "USD":
        # USD/JPY etc. USD is base, pip value depends on price
        pip_value_per_unit_usd = pip_size / entry_price

    else:
        # Crosses like EUR/GBP: convert quote currency pip value to USD
        if fx_rate_to_usd is None:
            raise ValueError("fx_rate_to_usd required for non-USD crosses.")
        pip_value_per_unit_usd = pip_size * fx_rate_to_usd

    # Units required to match the risk
    units = risk_usd / (stop_pips * pip_value_per_unit_usd)

    # Round to your lot_size granularity
    units = int(units // lot_size * lot_size) # <---"//" divides and rounds down

    return max(units, lot_size), lot_size, risk_usd, pip_value_per_unit_usd, risk_pct  # ensures minimum size

def margin_cap_position_size_units(
    entry_price,
    stop_price,
    account_id,
    instrument="EUR_USD",
    risk_pct=0.002,
    lot_steps=(1000, 500, 100, 50, 25, 10, 1),
    margin_cap_pct=0.08,
    margin_rate=0.02,  # set per account/instrument
    fx_rate_to_usd=None
):
    # Risk in USD
    entry_price = float(entry_price)
    stop_price = float(stop_price)

    # Pip size (JPY pairs use 0.01)
    pip_size = 0.01 if instrument.endswith("JPY") else 0.0001
    stop_pips = abs(entry_price - stop_price) / pip_size # Stop distance in pips
    if stop_pips <= 0:
        raise ValueError("Stop distance is zero.")

    # Account status
    acc = api.request(accounts.AccountDetails(accountID=str(account_id)))["account"]
    nav = float(acc["NAV"])
    margin_used = float(acc["marginUsed"])

    risk_usd = nav * risk_pct

    # Figure out pip value per unit (in USD)
    base, quote = instrument.split("_")
    if quote == "USD":
        pip_value_per_unit_usd = pip_size # EUR/USD, GBP/USD etc.
    elif base == "USD":
        pip_value_per_unit_usd = pip_size / entry_price # USD/JPY etc. USD is base, pip value depends on price
    else:
        if fx_rate_to_usd is None:
            raise ValueError("fx_rate_to_usd required for non-USD crosses.")
        pip_value_per_unit_usd = pip_size * fx_rate_to_usd

    units_by_risk = risk_usd / (stop_pips * pip_value_per_unit_usd)

    # margin-cap units
    margin_cap_usd = nav * margin_cap_pct
    margin_headroom = max(0.0, margin_cap_usd - margin_used)
    margin_per_unit_usd = entry_price * margin_rate
    units_by_margin = margin_headroom / margin_per_unit_usd if margin_per_unit_usd > 0 else 0.0

    raw_units = min(units_by_risk, units_by_margin)

    # choose largest allowed step that can fit within from calculated risk and margic cap
    for step in lot_steps:
        units = int(raw_units // step * step)
        if units >= step:
            return units, step, risk_usd, pip_value_per_unit_usd, risk_pct

    return 0, min(lot_steps), risk_usd, pip_value_per_unit_usd, risk_pct # Skip

def generate_forex_order(position, position_size, take_profit, stop_loss, accountID, is_trailing, instrument="EUR_USD", entry_price=None):
    '''Keep in mind, if there are multiple positions opened opened for a single pair (in the same direction)
       the unit size will just be added on. So there fore, a StopOrderRequest '''

    from decimal import Decimal

    # convert to native types + round
    take_profit = str(Decimal(str(take_profit)).quantize(Decimal("0.00001")))
    stop_loss = str(Decimal(str(stop_loss)).quantize(Decimal("0.00001")))

    if position == 'buy':
        units = str(int(position_size))
    elif position == 'sell':
        units = "-" + str(int(position_size))
    else:
        raise ValueError("position must be 'buy' or 'sell'.")

    if is_trailing:
        # latest candle
        r = instruments.InstrumentsCandles(instrument="EUR_USD", params={"count": 5, "granularity": "M1"})
        candles = api.request(r).get("candles")
        # normalize response, filter for completed candles, sort by time for latest candle
        last_closed_candle = float(pd.json_normalize([c for c in candles if c['complete'] == True]).sort_values('time', ascending=False).iloc[0]['mid.c'])

        # broker min trailing distance (price units)
        ir = accounts.AccountInstruments(accountID=accountID, params={"instruments": instrument})
        api.request(ir)
        min_dist = float(ir.response["instruments"][0]["minimumTrailingStopDistance"])


        #calculate trailing distance
        sl_key = "trailingStopLossOnFill"
        if position == 'buy':
            distance = float(last_closed_candle) - float(stop_loss)
        else:
            distance = float(stop_loss) - float(last_closed_candle)

        distance = max(distance, min_dist + 0.00001)  # floor; tune per instrument rules
        distance = f"{distance:.5f}"
        sl_param = {"distance": distance, # Create params
                    "timeInForce": "GTC"}

    else:
        sl_key = "stopLossOnFill"
        sl_param = {"price": stop_loss,
                    "timeInForce": "GTC"}

    data = {
      "order": {
        "instrument": instrument,
        "units": units,
        "type": "MARKET",
        "positionFill": "DEFAULT",
        "takeProfitOnFill": {
          "timeInForce": "GTC",
          "price": take_profit,
        },
        sl_key: sl_param
        }
    }

    order_request = orders.OrderCreate(accountID=accountID, data=data)
    api.request(order_request)

    return order_request.response

def get_fill_price(order_response):
    # order_response is the dict returned by Oanda
    fill = order_response.get("orderFillTransaction")
    if not fill:
        return None  # not filled immediately

    # primary fill price
    price = fill.get("price")
    if price:
        return float(price)

    # fallback (sometimes nested)
    trade_opened = fill.get("tradeOpened", {})
    price = trade_opened.get("price")
    return float(price) if price else None

def compute_realized_gains(row):
    if row["strategy"] == "base_line":
            position_col = "base_line_position"
    elif row["strategy"] == "bounce":
        position_col = "bounce_position"
    elif row["strategy"] == "rbu":
        position_col = "return_buildup_position"
    elif row["strategy"] == "skew":
        position_col = "skew_position"
    else:
        return pd.nan

    if pd.isna(row.get("entry_price")) or pd.isna(row.get("exit_price")):
        return np.nan
    elif row[position_col] == 'buy':
        return row['exit_price'] - row['entry_price']
    elif row[position_col] == 'sell':
        return row['entry_price'] - row['exit_price']
    else:
        return np.nan

def convert_position_to_usd(units_eur, price, instrument='eur_usd', lot_size=1000):
    """Convert EUR units to USD notional for EUR/USD."""
    if instrument.lower() == 'eur_usd':
        return (float(units_eur) * float(price))
    else:
        print("Cannot convert instruemnt provided: {}")

def build_order_lifecycle(entries_df, merge_col):

    # Helper functions
    def fetch_account_transactions(account_id, from_id, to_id, chunk=2000):
        out = []
        start = int(from_id)
        to_id = int(to_id)

        while start <= to_id:
            end = min(start + chunk - 1, to_id)
            r = transactions.TransactionIDRange(
                accountID=str(account_id),
                params={"from": str(start), "to": str(end)}
            )
            resp = api.request(r)
            out.extend(resp.get("transactions", []))
            start = end + 1

        return out

    m1_cache = {}  # (instrument, minute) -> close

    def nearest_m1_close(instrument, dt):
        if pd.isna(dt):
            return np.nan
        if dt.tzinfo is None:
            dt = dt.tz_localize("UTC")

        frm = dt.floor("min")
        key = (instrument, frm)

        if key in m1_cache:
            return m1_cache[key]

        to_ = frm + pd.Timedelta(minutes=1)

        rr = instruments.InstrumentsCandles(
            instrument=instrument,
            params={
                "granularity": "M1",
                "from": frm.isoformat().replace("+00:00", "Z"),
                "to": to_.isoformat().replace("+00:00", "Z"),
            },
        )

        raw = None
        for attempt in range(3):
            try:
                raw = api.request(rr)
                break
            except V20Error as e:
                print(f"nearest_m1_close failed ({attempt+1}/3): {e}")
                sleep(2 * (attempt + 1))

        if not raw:
            m1_cache[key] = np.nan
            return np.nan

        cc = raw.get("candles", [])
        cc = [c for c in cc if c.get("complete") is True]

        if not cc:
            m1_cache[key] = np.nan
            return np.nan

        close = float(pd.json_normalize(cc).sort_values("time", ascending=False).iloc[0]["mid.c"])
        m1_cache[key] = close
        return close

    # only actual entries
    e = entries_df[
        entries_df["entry_exec_state"].eq("filled")
        & entries_df["submit_txn_type"].eq("MARKET_ORDER")
        & entries_df["fill_txn_type"].eq("ORDER_FILL")
        & entries_df["trade_opened_id"].notna()
    ].copy()

    # pull ledger once per account
    ledgers = []
    for acc_id, g in e.groupby("account_id"):
        min_id = pd.to_numeric(g["submit_txn_id"], errors="coerce").min()
        if pd.isna(min_id):
            continue

        a = accounts.AccountDetails(accountID=str(acc_id))
        resp = api.request(a)
        max_id = int(resp["account"]["lastTransactionID"])

        txs = fetch_account_transactions(acc_id, int(min_id), max_id)
        for t in txs:
            ledgers.append({
                "account_id": t.get("accountID"),
                "tx_id": t.get("id"),
                "time": pd.to_datetime(t.get("time"), utc=True, errors="coerce"),
                "type": t.get("type"),
                "reason": t.get("reason"),
                "order_id": t.get("orderID"),
                "batch_id": t.get("batchID"),

                # trade links
                "trade_id_setup": t.get("tradeID"),
                "trade_opened_id_tx": (t.get("tradeOpened") or {}).get("tradeID"),
                "trade_reduced_id_tx": (t.get("tradeReduced") or {}).get("tradeID"),
                "trades_closed": t.get("tradesClosed") or [],

                # pricing fields
                "price": pd.to_numeric(t.get("price"), errors="coerce"),
                "distance": pd.to_numeric(t.get("distance"), errors="coerce"),
                "units": pd.to_numeric(t.get("units"), errors="coerce"),
                "instrument": t.get("instrument"),
            })

    txn_ledger_df = pd.DataFrame(ledgers).sort_values(["account_id", "time", "tx_id"])

    SL_ORDER_TYPES = {"STOP_LOSS_ORDER", "GUARANTEED_STOP_LOSS_ORDER", "TRAILING_STOP_LOSS_ORDER"}

    # summarize per entry row
    rows = []
    for _, r in e.iterrows():
        acc_id = r["account_id"]
        submit_id = r["submit_txn_id"]
        trade_id = r["trade_opened_id"]

        tx = txn_ledger_df[txn_ledger_df["account_id"].eq(acc_id)]

        entry_fill = tx[
            tx["type"].eq("ORDER_FILL")
            & tx["order_id"].eq(submit_id)
            & tx["trade_opened_id_tx"].eq(trade_id)
        ].sort_values("time").head(1)

        if entry_fill.empty:
            rows.append({
                merge_col: r.get(merge_col),
                "account_id": acc_id,
                "trade_opened_id": trade_id,
                "open_time": pd.NaT,
                "close_time": pd.NaT,
                "exit_reason": pd.NA,
                "exit_txn_id": pd.NA,
                "trade_state_now": "missing_entry_fill",
                "latest_sl_type": pd.NA,
                "latest_sl_price_set": np.nan,
            })
            continue

        open_time = entry_fill["time"].iloc[0]

        # close = first ORDER_FILL reducing/closing same trade after open_time
        candidates = tx[
            tx["type"].eq("ORDER_FILL") & (tx["time"] >= open_time)
        ].copy()

        def closes_trade(x):
            if x["trade_reduced_id_tx"] == trade_id:
                return True
            closed = x["trades_closed"]
            if isinstance(closed, list):
                return any(str(i.get("tradeID")) == str(trade_id) for i in closed if isinstance(i, dict))
            return False

        exit_fill = candidates[candidates.apply(closes_trade, axis=1)].sort_values("time").head(1)

        if exit_fill.empty:
            close_time = pd.NaT
            exit_reason = pd.NA
            exit_txn_id = pd.NA
            exit_price = np.nan
            state_now = "open"
        else:
            close_time = exit_fill["time"].iloc[0]
            exit_reason = exit_fill["reason"].iloc[0]
            exit_txn_id = exit_fill["tx_id"].iloc[0]
            exit_price = exit_fill["price"].iloc[0]
            state_now = "closed"

        # latest SL set before close (or now if still open)
        sl_cutoff = close_time if pd.notna(close_time) else pd.Timestamp.max.tz_localize("UTC")
        sl_events = tx[
            tx["type"].isin(SL_ORDER_TYPES)
            & tx["trade_id_setup"].eq(trade_id)
            & (tx["time"] >= open_time)
            & (tx["time"] <= sl_cutoff)
        ].sort_values("time")

        if sl_events.empty:
            latest_sl_type = pd.NA
            latest_sl_price_set = np.nan
        else:
            last_sl = sl_events.iloc[-1]
            latest_sl_type = last_sl["type"]
            latest_sl_price_set = last_sl["price"]

            # trailing fallback (derive price from nearest M1 close + distance)
            if pd.isna(latest_sl_price_set) and pd.notna(last_sl.get("distance")):
                try:
                    m1 = nearest_m1_close(r.get("instrument", "EUR_USD"), last_sl["time"])
                except Exception:
                    m1 = np.nan

                if pd.notna(m1):
                    side = "buy" if float(entry_fill["units"].iloc[0]) > 0 else "sell"
                    latest_sl_price_set = (
                        m1 - float(last_sl["distance"]) if side == "buy"
                        else m1 + float(last_sl["distance"])
                    )

        rows.append({
            merge_col: r.get(merge_col),
            "account_id": acc_id,
            "trade_opened_id": trade_id,
            "open_time": open_time,
            "close_time": close_time,
            "trade_duration": (close_time - open_time) if pd.notna(close_time) else pd.NaT,
            "exit_reason": exit_reason,
            "exit_txn_id": exit_txn_id,
            "trade_state_now": state_now,
            "exit_price": exit_price,
            "latest_sl_type": latest_sl_type,
            "latest_sl_price_set": latest_sl_price_set,
        })

    trade_lifecycle_df = pd.DataFrame(rows)
    return txn_ledger_df, trade_lifecycle_df

def granularity_to_seconds(g):
    unit = g[0].upper()
    n = int(g[1:]) if len(g) > 1 else 1
    if unit == "S": return n
    if unit == "M": return n * 60
    if unit == "H": return n * 3600
    if unit == "D": return n * 86400
    raise ValueError(f"Unsupported granularity: {g}")

def add_exit_candle_hl(entries_df, time_col="close_time", instrument="EUR_USD", gran="M1"):
    rows = []
    for _, r in entries_df.iterrows():
        dt = r.get(time_col)
        if pd.isna(dt):
            rows.append({"custom_id": r.get("custom_id"), "exit_high": np.nan, "exit_low": np.nan})
            continue

        if dt.tzinfo is None:
            dt = dt.tz_localize("UTC")
        frm = dt.floor("min")
        to_ = frm + pd.Timedelta(minutes=1)

        req = instruments.InstrumentsCandles(
            instrument=instrument,
            params={"granularity": gran, "from": frm.isoformat().replace("+00:00","Z"), "to": to_.isoformat().replace("+00:00","Z")}
        )
        cc = api.request(req).get("candles", [])
        cc = [c for c in cc if c.get("complete") is True]
        if not cc:
            rows.append({"custom_id": r.get("custom_id"), "exit_high": np.nan, "exit_low": np.nan})
            continue

        cdf = pd.json_normalize(cc).sort_values("time", ascending=False)
        rows.append({
            "custom_id": r.get("custom_id"),
            "exit_high": float(cdf.iloc[0]["mid.h"]),
            "exit_low": float(cdf.iloc[0]["mid.l"]),
        })

    return entries_df.merge(pd.DataFrame(rows), on="custom_id", how="left")

def get_nearest_pricing_to_take_profit(entries_df, merge_col='custom_id', entries_entry_dt_col='open_time', entries_exit_dt_col='close_time',
    entries_strategy_col='strategy', instrument="EUR_USD", candle_query_granularity='S30', intended_tp_col='planned_tp_price'):

    cc_list = []
    for _, row in entries_df.iterrows():

        # parse proper variables needed
        c_id = row[merge_col]
        en_dt = row[entries_entry_dt_col]
        ex_dt = row[entries_exit_dt_col]
        # force both to tz-aware UTC
        en_dt = pd.to_datetime(en_dt, utc=True) if pd.notna(en_dt) else en_dt
        ex_dt = pd.to_datetime(ex_dt, utc=True) if pd.notna(ex_dt) else ex_dt


        if pd.isna(en_dt): # Avoid trades with missing entry dt
            cc_list.append({merge_col: c_id, "closest_price_to_tp": np.nan, "closest_closed_price_to_tp": np.nan, "cc_skip_reason": "no_entry_dt_given"})
            continue

        if pd.isna(ex_dt): # Avoid any active trades that have no exit dt
            cc_list.append({merge_col: c_id, "closest_price_to_tp": np.nan, "closest_closed_price_to_tp": np.nan, "cc_skip_reason": "open_trade"})
            continue

        # filter for proper trade direction col
        if row[entries_strategy_col] == 'base_line':
            pos_enc = 'base_line_position_encoded'
        elif row[entries_strategy_col] == 'bounce':
            pos_enc = 'bounce_position_encoded'
        elif row[entries_strategy_col] == 'rbu':
            pos_enc = 'return_buildup_position_encoded'
        elif row[entries_strategy_col] == 'skew':
            pos_enc = 'skew_position_encoded'
        else:
            cc_list.append({merge_col: c_id, "closest_price_to_tp": np.nan, "closest_closed_price_to_tp": np.nan, "cc_skip_reason": "unknown_strategy"})
            continue

        # Query for closest candle
        # Set values for proper batching
        chunks = []
        start_from = en_dt
        gran_s = granularity_to_seconds(candle_query_granularity)
        batch_seconds = floor((5000 - 100) * gran_s)

        while ex_dt > start_from:
            to_end = min(start_from + timedelta(seconds=batch_seconds), ex_dt)

            r = instruments.InstrumentsCandles(instrument=instrument,
                                              params={
                                                  "granularity": candle_query_granularity,
                                                  "from": start_from.isoformat().replace("+00:00", "Z"),
                                                  "to": to_end.isoformat().replace("+00:00", "Z")
                                                })
            raw = api.request(r)
            if not raw.get("candles"):
                start_from = to_end  # move forward
                continue

            # Convert data and establish inidcators and analysis
            chunk = convert_candles_to_dataframe(raw)
            chunks.append(chunk)

            start_from = to_end  # move forward

        if not chunks:
            cc_list.append({merge_col: c_id, "closest_price_to_tp": np.nan, "closest_closed_price_to_tp": np.nan, "cc_skip_reason": "no_candles_found"})
            continue

        cc_df = (
            pd.concat(chunks, ignore_index=True)
            .drop_duplicates(subset=["datetime"])
            .sort_values("datetime")
            .reset_index(drop=True)
        )

        if cc_df.empty:# Avoid empty df from candle query
            cc_list.append({merge_col: c_id, "closest_price_to_tp": np.nan, "closest_closed_price_to_tp": np.nan, "cc_skip_reason": "no_completed_candles"})
            continue

        needed = {"mid.c", "mid.h", "mid.l"}
        if not needed.issubset(set(cc_df.columns)):# Avoid df with no candle info fields
            cc_list.append({merge_col: c_id, "closest_price_to_tp": np.nan, "closest_closed_price_to_tp": np.nan, "cc_skip_reason": "missing_mid_cols"})
            continue

        # Compute distance for nearest price
        cc_df[['mid.c','mid.h','mid.l']] = cc_df[['mid.c','mid.h','mid.l']].apply(pd.to_numeric, errors='coerce')
        cc_df['distance_close'] = abs(row[intended_tp_col] - cc_df['mid.c'])
        cc_df['distance_high'] = abs(row[intended_tp_col] - cc_df['mid.h'])
        cc_df['distance_low'] = abs(row[intended_tp_col] - cc_df['mid.l'])

        # sort distance for nearest price
        cc_c = cc_df.sort_values('distance_close', ascending=True).head(1)['mid.c'].iloc[0]
        cc_h = cc_df.sort_values('distance_high', ascending=True).head(1)['mid.h'].iloc[0]
        cc_l = cc_df.sort_values('distance_low', ascending=True).head(1)['mid.l'].iloc[0]

        # Add to list
        if row[pos_enc] == 1:
            cc_info = {merge_col: c_id, "closest_price_to_tp": cc_h, "closest_closed_price_to_tp": cc_c}
            cc_list.append(cc_info)
        elif row[pos_enc] ==  2:
            cc_info = {merge_col: c_id, "closest_price_to_tp": cc_l, "closest_closed_price_to_tp": cc_c}
            cc_list.append(cc_info)
        else:
            cc_list.append({merge_col: c_id, "closest_price_to_tp": np.nan, "closest_closed_price_to_tp": np.nan, "cc_skip_reason": "non_1_or_2_position_encoder"})

    cc_list = pd.DataFrame(cc_list).drop_duplicates(subset=[merge_col], keep="first")
    ee_df = entries_df.merge(cc_list, on=merge_col, how='left')

    return ee_df
