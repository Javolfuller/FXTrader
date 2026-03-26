import os
import joblib
import smtplib
import numpy as np
import configparser
import pandas as pd
from pathlib import Path
from datetime import date, datetime
from email.message import EmailMessage
from xgboost import XGBClassifier, XGBRegressor
from forexBotUtil.utilities import (get_latest_model_in_log, get_model_training_data, feature_selection)

# Load config file
config = configparser.ConfigParser()
config_path = os.path.join(os.path.dirname(__file__), "config.ini")
config.read(os.path.abspath(config_path))

EMAIL_ADDRESS = config['EMAIL']['EMAIL_ADDRESS']
EMAIL_PWD = config['EMAIL']['EMAIL_PWD']
RECIPIENTS = config['RECIPIENTS']['EMAIL_ADDRESS']

strategies = ['base_line', 'return_buildup', 'skew', 'bounce']

pos_col_by_strategy = {
    "base_line": "base_line_position_encoded",
    "bounce": "bounce_position_encoded",
    "return_buildup": "return_buildup_position_encoded",
    "skew": "skew_position_encoded",
}


try:

    data = get_model_training_data(24, 5)
    date_str = date.today().strftime('%Y%m%d')

    for strat in strategies:

        # Get labels and split each group
        features = feature_selection(data)
        x_labels = data[features]
        pos_enc_col = pos_col_by_strategy[strat]
        entry_target = data[pos_enc_col]

        buy_mask = data[pos_enc_col] == 1
        sell_mask = data[pos_enc_col] == 2

        X_buy = x_labels[buy_mask]
        X_sell = x_labels[sell_mask]

        tp_buy_target = data.loc[buy_mask, f'{strat}_tp_dist_pips'].copy()
        sl_buy_target = data.loc[buy_mask, f'{strat}_sl_dist_pips'].copy()
        tp_sell_target = data.loc[sell_mask, f'{strat}_tp_dist_pips'].copy()
        sl_sell_target = data.loc[sell_mask, f'{strat}_sl_dist_pips'].copy()

        # Get latest model per strategy
        entry_model, entry_model_path = get_latest_model_in_log(strat, 'classification', 'classification')
        buy_tp_model, buy_tp_model_path = get_latest_model_in_log(strat, 'buy', 'tp')
        buy_sl_model, buy_sl_model_path = get_latest_model_in_log(strat, 'buy', 'sl')
        sell_tp_model, sell_tp_model_path = get_latest_model_in_log(strat, 'sell', 'tp')
        sell_sl_model, sell_sl_model_path = get_latest_model_in_log(strat, 'sell', 'sl')

        # Set parameters
        new_entry_model = XGBClassifier(**entry_model.get_params())
        new_buy_tp_model = XGBRegressor(**buy_tp_model.get_params())
        new_buy_sl_model = XGBRegressor(**buy_sl_model.get_params())
        new_sell_tp_model = XGBRegressor(**sell_tp_model.get_params())
        new_sell_sl_model = XGBRegressor(**sell_sl_model.get_params())

        # Limit CPUs to use
        new_entry_model.set_params(n_jobs=1)
        new_buy_tp_model.set_params(n_jobs=1)
        new_buy_sl_model.set_params(n_jobs=1)
        new_sell_tp_model.set_params(n_jobs=1)
        new_sell_sl_model.set_params(n_jobs=1)

        # Sanitize targets - replace any inf values with NaNs
        x_labels = x_labels.replace([np.inf, -np.inf], np.nan)
        X_buy = X_buy.replace([np.inf, -np.inf], np.nan)
        X_sell = X_sell.replace([np.inf, -np.inf], np.nan)
        entry_target = pd.to_numeric(entry_target, errors='coerce').replace([np.inf, -np.inf], np.nan)
        tp_buy_target = pd.to_numeric(tp_buy_target, errors='coerce').replace([np.inf, -np.inf], np.nan)
        sl_buy_target = pd.to_numeric(sl_buy_target, errors='coerce').replace([np.inf, -np.inf], np.nan)
        tp_sell_target = pd.to_numeric(tp_sell_target, errors='coerce').replace([np.inf, -np.inf], np.nan)
        sl_sell_target = pd.to_numeric(sl_sell_target, errors='coerce').replace([np.inf, -np.inf], np.nan)

        # Fit new models to update data
        # Align classifier X/y on non-null labels only.
        # NOTE: We intentionally keep NaNs in X features (XGBoost can handle missing features),
        # but y cannot contain NaN, so we mask by y.notna() before fit.
        # entry
        entry_valid = entry_target.notna()
        x_entry = x_labels.loc[entry_valid]
        y_entry = entry_target.loc[entry_valid].astype(int)
        new_entry_model.fit(x_entry, y_entry)

        # buy tp/sl
        tp_buy_valid = tp_buy_target.notna()
        sl_buy_valid = sl_buy_target.notna()
        new_buy_tp_model.fit(X_buy.loc[tp_buy_valid], np.log1p(tp_buy_target.loc[tp_buy_valid]))
        new_buy_sl_model.fit(X_buy.loc[sl_buy_valid], np.log1p(sl_buy_target.loc[sl_buy_valid]))

        # sell tp/sl
        tp_sell_valid = tp_sell_target.notna()
        sl_sell_valid = sl_sell_target.notna()
        new_sell_tp_model.fit(X_sell.loc[tp_sell_valid], np.log1p(tp_sell_target.loc[tp_sell_valid]))
        new_sell_sl_model.fit(X_sell.loc[sl_sell_valid], np.log1p(sl_sell_target.loc[sl_sell_valid]))

        # Save Models
        os.makedirs(f"./models/all_models/{strat}", exist_ok=True)
        joblib.dump(new_entry_model, f"./models/all_models/{strat}/{strat}_classification_{date_str}.pkl")
        joblib.dump(new_buy_tp_model, f"./models/all_models/{strat}/{strat}_regression_buy_TP_{date_str}.pkl")
        joblib.dump(new_buy_sl_model, f"./models/all_models/{strat}/{strat}_regression_buy_SL_{date_str}.pkl")
        joblib.dump(new_sell_tp_model, f"./models/all_models/{strat}/{strat}_regression_sell_TP_{date_str}.pkl")
        joblib.dump(new_sell_sl_model, f"./models/all_models/{strat}/{strat}_regression_sell_SL_{date_str}.pkl")

        os.makedirs(f"./models/production/{strat}", exist_ok=True)
        joblib.dump(new_entry_model, f"./models/production/{strat}/{strat}_classification_{date_str}.pkl")
        joblib.dump(new_buy_tp_model, f"./models/production/{strat}/{strat}_regression_buy_TP_{date_str}.pkl")
        joblib.dump(new_buy_sl_model, f"./models/production/{strat}/{strat}_regression_buy_SL_{date_str}.pkl")
        joblib.dump(new_sell_tp_model, f"./models/production/{strat}/{strat}_regression_sell_TP_{date_str}.pkl")
        joblib.dump(new_sell_sl_model, f"./models/production/{strat}/{strat}_regression_sell_SL_{date_str}.pkl")

        # Delete model instances
        del new_entry_model
        del new_buy_tp_model
        del new_buy_sl_model
        del new_sell_tp_model
        del new_sell_sl_model

    # Move outdatetd models out of production
    # Collect all files in productio per strategy
    all_files_to_remove = []
    for strat in strategies:
        production_path = Path(f"./models/production/{strat}")
        files_to_remove = [str(item) for item in production_path.iterdir() if '.pkl' in str(item)]
        files_to_remove = [str(f) for f in files_to_remove if date_str not in str(f)]
        all_files_to_remove.extend(files_to_remove)

    # Remove models in production path
    for path in all_files_to_remove:
        if path is not None:
            os.remove(path)
    print("Production Paths Cleared")

except Exception as e:
    # Send alert
    msg = EmailMessage()
    msg['Subject'] = "Automation Failue, Weekly Model Retraining"
    msg['From'] = EMAIL_ADDRESS
    msg['To'] = RECIPIENTS

    msg.set_content(f'''Weekly model retraining has failed as of {datetime.now()}:
                    {e}''')

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
        smtp.login(EMAIL_ADDRESS, EMAIL_PWD)
        smtp.send_message(msg, to_addrs=RECIPIENTS)
