import os
import smtplib
import numpy as np
import pandas as pd
import configparser
from pathlib import Path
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


strategies = ['base_line', 'return_buildup', 'skew', 'bounce']
data = get_model_training_data(120, 10)
date_str = date.today().strftime('%Y%m%d')

try:
    # ===== 1. Delete All Models In Production =====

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


    # ===== 2. Hyper Parameter Fine tuning =====
    all_results = []
    paths_in_production = []
    for strat in strategies:

        # Get latest model for current strategy
        entry_model, entry_model_path = get_latest_model_in_log(strat, 'classification', 'classification')
        latest_entry_model_params = entry_model.get_params()


        candidate_best_params, overall_best_params, candidate_is_best = entry_strategy_tuning(data, strat,
                                                                    f"{strat}_position_encoder",
                                                                    latest_entry_model_params, date_str)
        # Store test results
        test_result = {'testStartDate': date_str,
                       'strategy': strat,
                       'position': np.nan,
                       'exitType': np.nan,
                       'parameterSetting': overall_best_params,
                       'outPerformedPrevious': candidate_is_best}
        all_results.append(test_result)

        for pos_enc in [1, 2]:
            if pos_enc == 1:
                pos = 'buy'
            else:
                pos = 'sell'
            for target in ['take_profit', 'stop_loss']:
                if target == 'take_profit':
                    ext_type = 'tp'
                else:
                    ext_type = 'sl'

                exit_model, exit_model_path = get_latest_model_in_log(strat, pos, ext_type)
                latest_exit_model_params = exit_model.get_params()
                candidate_best_params, overall_best_params, candidate_is_best = exit_strategy_tuning(data, strat, target,
                                                                                pos_enc, latest_exit_model_params, date_str)

                # Store test results
                test_result = {'testStartDate': date_str,
                       'strategy': strat,
                       'position': pos,
                       'exitType': ext_type,
                       'parameterSetting': overall_best_params,
                       'outPerformedPrevious': candidate_is_best}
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
