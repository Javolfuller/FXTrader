import os
import json
import smtplib
import random
import hashlib
import numpy as np
import pandas as pd
import configparser
from datetime import date, datetime
from email.message import EmailMessage
from forexBotUtil.utilities import (get_latest_model_in_log, get_model_training_data, entry_strategy_tuning, exit_strategy_tuning)

# Load config file
config = configparser.ConfigParser()
config_path = os.path.join(os.path.dirname(__file__), "config.ini")
config.read(os.path.abspath(config_path))

EMAIL_ADDRESS = config['EMAIL']['EMAIL_ADDRESS']
EMAIL_PWD = config['EMAIL']['EMAIL_PWD']
RECIPIENTS = config['RECIPIENTS']['EMAIL_ADDRESS']

SEED = 42
LOOKBACK_MONTHS = 24
CANDLE_MINS = 5
N_TRIALS = 50

strategies = ['base_line', 'return_buildup', 'skew', 'bounce']
try:
    # ===== 1. Set tuning variables for consitency =====
    np.random.seed(SEED)
    random.seed(SEED)
    date_str = date.today().strftime('%Y%m%d')
    data = get_model_training_data(LOOKBACK_MONTHS, CANDLE_MINS)

    # Check for proper features and time frame
    feature_cols = [c for c in data.columns if any(p in c.lower() for p in (
        'rsi','market_volatility','macd','adx','adxr','atr','std','willr','cci','mfi',
        'ema','sma','ewm','psar','stoch','bb','pct','prev','complete_encoded'
    ))]
    feature_checksum = hashlib.md5("|".join(sorted(feature_cols)).encode()).hexdigest()
    dataset_start = pd.to_datetime(data["datetime"]).min() if "datetime" in data.columns else pd.NaT
    dataset_end = pd.to_datetime(data["datetime"]).max() if "datetime" in data.columns else pd.NaT

    # ===== 2. Hyper Parameter Fine tuning =====
    all_results = []
    for strat in strategies:

        # Get latest model for current strategy
        entry_model, entry_model_path = get_latest_model_in_log(strat, 'classification', 'classification')
        latest_entry_model_params = entry_model.get_params()

        # filter for proper trade direction col
        if strat == 'base_line':
            pos_enc_col = 'base_line_position_encoded'
        elif strat == 'bounce':
            pos_enc_col = 'bounce_position_encoded'
        elif strat == 'return_buildup':
            pos_enc_col = 'return_buildup_position_encoded'
        elif strat == 'skew':
            pos_enc_col = 'skew_position_encoded'
        else:
            print(f"Given strategy, {strat}, is not known")
            continue


        candidate_best_params, overall_best_params, candidate_is_best = entry_strategy_tuning(data, strat,
                                                                        pos_enc_col, latest_entry_model_params,
                                                                        date_str, seed=SEED, n_trials=N_TRIALS)
        # Store test results
        test_result = {'testStartDate': date_str,
                       'strategy': strat,
                       'position': np.nan,
                       'exitType': np.nan,
                       'parameterSetting': json.dumps(overall_best_params),
                       'outPerformedPrevious': candidate_is_best,
                       'seed': SEED,
                       'lookbackMonths': LOOKBACK_MONTHS,
                       'candleMins': CANDLE_MINS,
                       'datasetStart': dataset_start,
                       'datasetEnd': dataset_end,
                       'featureCount': len(feature_cols),
                       'featureChecksum': feature_checksum}
        all_results.append(test_result)

        for pos_enc in [1, 2]:
            if pos_enc == 1:
                pos = 'buy'
            else:
                pos = 'sell'
            for target, ext_type in [(f"{strat}_tp_dist_pips", "tp"), (f"{strat}_sl_dist_pips", "sl")]:
                if target not in data.columns:
                        print(f"Missing target col: {target}, skipping")
                        continue

                exit_model, exit_model_path = get_latest_model_in_log(strat, pos, ext_type)
                latest_exit_model_params = exit_model.get_params()
                candidate_best_params, overall_best_params, candidate_is_best = exit_strategy_tuning(data, strat, target, pos_enc,
                                                                                latest_exit_model_params, date_str,
                                                                                seed=SEED, n_trials=N_TRIALS)

                # Store test results
                test_result = {'testStartDate': date_str,
                       'strategy': strat,
                       'position': pos,
                       'exitType': ext_type,
                       'parameterSetting': json.dumps(overall_best_params),
                       'outPerformedPrevious': candidate_is_best,
                       'seed': SEED,
                       'lookbackMonths': LOOKBACK_MONTHS,
                       'candleMins': CANDLE_MINS,
                       'datasetStart': dataset_start,
                       'datasetEnd': dataset_end,
                       'featureCount': len(feature_cols),
                       'featureChecksum': feature_checksum}
                all_results.append(test_result)

    # ===== 3. Log Test Results =====
    results_df = pd.DataFrame(all_results)
    if os.path.exists('./models/test_results.csv'):
        running_results = pd.read_csv('./models/test_results.csv')
        running_results = pd.concat([running_results, results_df]).sort_values('testStartDate', ascending=False)
    else:
        running_results = results_df

    # Save log
    running_results.to_csv('./models/test_results.csv', index=False)

except Exception as e:
    # Send alert
    msg = EmailMessage()

    msg['Subject'] = "Automation Failue, Monthly Model Tuning"
    msg['From'] = EMAIL_ADDRESS
    msg['To'] = RECIPIENTS

    msg.set_content(f'''Monthly model tuning has failed as of {datetime.now()}:
                        {e}''')

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
        smtp.login(EMAIL_ADDRESS, EMAIL_PWD)
        smtp.send_message(msg, to_addrs=RECIPIENTS)
