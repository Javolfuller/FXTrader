import os
import joblib
import smtplib
import configparser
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
data = get_model_training_data(120, 10)
date_str = date.today().strftime('%Y%m%d')


try:

    # Collect all files in productio per strategy
    all_files_to_remove = []
    for strat in strategies:
        production_path = Path(f"./models/production/{strat}")
        files_to_remove = [str(item) for item in production_path.iterdir() if '.pkl' in str(item)]
        all_files_to_remove.extend(files_to_remove)

    # Remove models in production path
    for path in all_files_to_remove:
        if path is not None:
            os.remove(path)
    print("Production Paths Cleared")

    for strat in strategies:

        # Get labels and split each group
        features = feature_selection(data)
        x_labels = data[features]
        entry_target = data[f"{strat}_position_encoder"]

        buy_mask = data[f"{strat}_position_encoder"] == 1
        sell_mask = data[f"{strat}_position_encoder"] == 2

        X_buy = x_labels[buy_mask]
        X_sell = x_labels[sell_mask]

        tp_buy_target = data.loc[buy_mask, 'take_profit'].copy()
        sl_buy_target = data.loc[buy_mask, 'stop_loss'].copy()
        tp_sell_target = data.loc[sell_mask, 'take_profit'].copy()
        sl_sell_target = data.loc[sell_mask, 'stop_loss'].copy()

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

        # Fit new models to update data
        new_entry_model = new_entry_model.fit(x_labels, entry_target)
        new_buy_tp_model = new_buy_tp_model.fit(X_buy, tp_buy_target)
        new_buy_sl_model = new_buy_sl_model.fit(X_buy, sl_buy_target)
        new_sell_tp_model = new_sell_tp_model.fit(X_sell, tp_sell_target)
        new_sell_sl_model = new_sell_sl_model.fit(X_sell, sl_sell_target)

        # Save Models
        joblib.dump(new_entry_model, f"./models/all_models/{strat}/{strat}_classification_{date_str}.pkl")
        joblib.dump(new_buy_tp_model, f"./models/all_models/{strat}/{strat}_regression_buy_TP_{date_str}.pkl")
        joblib.dump(new_buy_sl_model, f"./models/all_models/{strat}/{strat}_regression_buy_SL_{date_str}.pkl")
        joblib.dump(new_sell_tp_model, f"./models/all_models/{strat}/{strat}_regression_sell_TP_{date_str}.pkl")
        joblib.dump(new_sell_sl_model, f"./models/all_models/{strat}/{strat}_regression_sell_SL_{date_str}.pkl")

        # Delete model instances
        del new_entry_model
        del new_buy_tp_model
        del new_buy_sl_model
        del new_sell_tp_model
        del new_sell_sl_model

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
