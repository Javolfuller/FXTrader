import os
import uuid
from numba.core.target_extension import current_target
import pytz
import talib
import joblib
import optuna
from time import sleep
from scipy import stats
import numpy as np
import pandas as pd
import configparser
import pymannkendall as mk
from oandapyV20 import API
from datetime import datetime, timezone
from oandapyV20.exceptions import V20Error
import oandapyV20.endpoints.trades as trades
from xgboost import XGBClassifier, XGBRegressor
from dateutil.relativedelta import relativedelta
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, mean_absolute_error
from oandapyV20.endpoints import pricing, instruments, orders


# Load config file
config = configparser.ConfigParser()
config_path = os.path.join(os.path.dirname(__file__), "..", "config.ini")
config.read(os.path.abspath(config_path))

# set up credentials for API
accountID = config["API"]["accountID"]
access_token = config["API"]["access_token"]
api = API(access_token=access_token, environment='practice')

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
        fast = window[1][0]
        slow = window[1][1]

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
        fast = window[1][0]
        slow = window[1][1]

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

def build_previous_extreme_close (df, close, merge_col='custom_id', time_freq='1H'):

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

def build_targeted_close (df, close, merge_col='custom_id', time_freq='1H'):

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

    df['blc_position'] = df.apply(decide, axis=1)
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
        classify_data['blc_position_encoder'] = classify_data['blc_position'].apply(lambda x: position_encoder(x))

        # Base line postition
        df = df.merge(classify_data[[merge_col, 'blc_position', 'blc_position_encoder']], on=merge_col, how='left')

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
        classify_data['log_position_encoder'] = classify_data['log_position'].apply(lambda x: position_encoder(x))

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

        classify_data['log_position_skew'] = (
            classify_data
            .apply(apply_skew_filter, axis=1)
        )

        classify_data['log_position_skew_encoder'] = classify_data['log_position_skew'].apply(lambda x: position_encoder(x))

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

        classify_data['log_position_bounce_encoder'] = classify_data['log_position_bounce'].apply(lambda x: position_encoder(x))

        df = df.merge(classify_data[[merge_col, 'log_position', 'log_position_skew_encoder',
                                    'log_position_bounce', 'log_position_bounce_encoder']],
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
        classify_data['return_buildup_encoder'] = classify_data['return_buildup_position'].apply(lambda x: position_encoder(x))


        df = df.merge(classify_data[[merge_col, 'return_buildup_position', 'return_buildup_encoder']],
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

    instrument = data['instrument']
    data = pd.DataFrame(pd.json_normalize(data['candles']))
    data['str_utc'] = data['time'].apply(lambda x: x[11:-11])
    data['str_date'] = data['time'].apply(lambda x: x[:10])
    data['instrument'] = np.full((data.index.stop,1), instrument)
    data.drop('time', axis = 1, inplace = True)

    # Data type conversions
    data['mid.o'] = pd.to_numeric(data['mid.o'])
    data['mid.h'] = pd.to_numeric(data['mid.h'])
    data['mid.l'] = pd.to_numeric(data['mid.l'])
    data['mid.c'] = pd.to_numeric(data['mid.c'])
    data['utc'] = pd.to_datetime(data['str_utc'],format = '%H:%M:%S' ).dt.time
    data['date'] = pd.to_datetime(data['str_date']).dt.date
    data['datetime'] = pd.to_datetime(data['str_date'] + ' ' + data['str_utc'])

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

    data['custom_id'] = data.apply(lambda x: uuid.uuid4(), axis=1)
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
    data = build_targeted_close(data, 'mid.c')

    # Classifications
    data = create_classifier_position(data, 'mid.c', 'future_max', 'future_min', 1.5, candle_type_in_mins)

    if exclude_targets:
        data = data.drop(['take_profit', 'stop_loss', 'future_max', 'future_min'], axis=1)

    return data

def get_model_training_data (lookback_period_months, candle_type_in_mins):

    data = pd.DataFrame()
    to_dt = datetime.now()

    while to_dt.date() > (datetime.now() - relativedelta(months=lookback_period_months)).date():

        end = to_dt.astimezone(pytz.utc)
        start = end - relativedelta(days=7)
        end_str = end.isoformat().replace("+00:00", "Z")
        start_str = start.isoformat().replace("+00:00", "Z")

        r = instruments.InstrumentsCandles(instrument='EUR_USD',
                                          params={
                                              "granularity": "M" + str(candle_type_in_mins),
                                              "from": start_str,
                                              "to": end_str

                                            })

        # Convert data and establish inidcators and analysis
        df = convert_candles_to_dataframe(api.request(r))
        data = pd.concat([data, df])
        end = start - relativedelta(days=-1)

    data['custom_id'] = data.apply(lambda x: uuid.uuid4(), axis=1)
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
    data = build_targeted_close(data, 'mid.c')

    # Classifications
    data = create_classifier_position(data, 'mid.c', 'future_max', 'future_min', 1.5, candle_type_in_mins)

    return data

def entry_strategy_tuning(df, strategy, target_col, current_best_params, save_date):

    test_data = df.dropna().copy()
    features = feature_selection(test_data)
    X = test_data[features]
    y = test_data[target_col]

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

    sampler = optuna.samplers.TPESampler(seed=42)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    base_line_params = dict(current_best_params)
    base_line_params.update({
        "objective":"multi:softprob",
        "num_class":3,
        "tree_method":"hist",
        "eval_metric":"mlogloss"})
    study.enqueue_trial(base_line_params)
    study.optimize(objective, n_trials=50)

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

    # Save new model
    os.makedirs(f'./models/all_models/{strategy}', exist_ok=True) # <--- Make sure directory exists
    joblib.dump(final_model, f'./models/all_models/{strategy}/{strategy}_classification_{save_date}.pkl')
    os.makedirs(f'./models/production/{strategy}', exist_ok=True)
    joblib.dump(final_model, f'./models/production/{strategy}/{strategy}_classification_{save_date}.pkl')

    return study.best_value, best_params, candidate_f1 > baseline_f1

def exit_strategy_tuning (df, strategy, target_col, position_encoded, current_best_params, save_date):

    pos_data  = df[df[f'{strategy}_position_encoder'] == position_encoded].copy()

    features = feature_selection(pos_data)
    X = pos_data[features]
    y = np.log1p(pos_data[target_col])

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
    sampler = optuna.samplers.TPESampler(seed=42)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    base_line_params = dict(current_best_params)
    base_line_params.update({
        "objective": "reg:pseudohubererror",
        "eval_metric": "mae",
        "tree_method": "hist"})
    study.enqueue_trial(base_line_params)
    study.optimize(objective, n_trials=50)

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

    if 'take' in target_col.lower():
        exit_type = 'TP'
    elif 'stop' in target_col.lower():
        exit_type = 'SL'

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

def generate_forex_order(position, position_size, take_profit, stop_loss, instrument="EUR_USD", entry_price=None):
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
        "stopLossOnFill": {
          "price": stop_loss,
          "timeInForce": "GTC"
            }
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

def convert_position_to_usd(units_eur, price, instrument='eur_usd', lot_size=1000):
    """Convert EUR units to USD notional for EUR/USD."""
    if instrument.lower() == 'eur_usd':
        return (float(units_eur) * float(price))
    else:
        print("Cannot convert instruemnt provided: {}")

def get_entry_exit_times(order_id):
    # 1) Order details
    r = orders.OrderDetails(accountID=accountID, orderID=order_id)
    api.request(r)
    order = r.response["order"]

    entry_time = order.get("filledTime")
    trade_id = order.get("tradeOpenedID")

    # 2) Trade details (exit time lives here)
    if trade_id:
        r2 = trades.TradeDetails(accountID=accountID, tradeID=trade_id)
        api.request(r2)
        trade = r2.response["trade"]
        open_time = trade.get("openTime")
        close_time = trade.get("closeTime")  # only present if closed
    else:
        open_time = close_time = None

    entry_time = pd.to_datetime(entry_time, utc=True).tz_convert(None) if entry_time else None
    open_time = pd.to_datetime(open_time, utc=True).tz_convert(None) if open_time else None
    close_time = pd.to_datetime(close_time, utc=True).tz_convert(None) if close_time else None

    return pd.Series([entry_time, open_time, close_time])
