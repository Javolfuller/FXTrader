import os
import gspread
import numpy as np
import configparser
import pandas as pd
from pathlib import Path
from datetime import date
from googleapiclient.discovery import build
from gspread_dataframe import set_with_dataframe
from forexBotUtil.utilities import (enforce_datatype, build_order_lifecycle, add_exit_candle_hl, get_nearest_pricing_to_take_profit,
    write_df_in_chunks, sanitize_for_sheets, get_pip_size, compute_realized_gains, google_api_authentication)

# Load config file
config = configparser.ConfigParser()
config_path = os.path.join(os.path.dirname(__file__), "config.ini")
config.read(os.path.abspath(config_path))

DATE_STR = date.today().strftime('%Y%m%d')
FOREX_ANALYTICS_FOLDER = config['GOOGLE']['FOREXANALYTICSFOLDER']

strategies = ['base_line', 'return_buildup', 'skew', 'bounce']
pos_col_by_strategy = {
    "blc": "base_line_position_encoded",
    "bounce": "bounce_position_encoded",
    "rbu": "return_buildup_position_encoded",
    "skew": "skew_position_encoded",
}

r_paths = Path(f"./results_data/")
results = pd.DataFrame()

for path in sorted(r_paths.iterdir(), reverse=False):
    # Grab file date
    if ('DS' in path.stem) or ('copy' in path.stem):
        continue
    r = pd.read_parquet("./" + str(path), engine='pyarrow')
    results = pd.concat([results, r])

results = enforce_datatype(results)
results = results.copy()
drop_cols = [c for c in results.columns if c.startswith("log_position_")]
results = results.drop(columns=drop_cols, errors="ignore")

results['account_id'] = results['account_id'].astype("string").str.strip()
results['trade_opened_id'] = results['trade_opened_id'].astype("string").str.strip()

results['strategy'] = results['entry_model_used'].apply(lambda x:('base_line' if 'base_line' in x else
                                                                'bounce' if 'bounce' in x else
                                                                'rbu' if 'return' in x else
                                                                'skew' if 'skew' in x else
                                                                np.nan))

ledger_df, life_cycle_df = build_order_lifecycle(results, 'custom_id')
entries_df = results.merge(life_cycle_df[['custom_id', 'open_time',	'close_time', 'trade_duration', 'exit_reason',
                                          'exit_txn_id', 'trade_state_now', 'exit_price', 'latest_sl_type', 'latest_sl_price_set']],
                          on='custom_id')

entries_df = add_exit_candle_hl(entries_df)
entries_df = get_nearest_pricing_to_take_profit(entries_df)
entries_df['nearest_price_to_tp'] = abs(entries_df['exit_price'] - entries_df['closest_price_to_tp'])
entries_df['nearest_price_pip_distance_to_tp'] = abs(entries_df.apply(lambda row:
                                                 (row['exit_price'] - row['closest_price_to_tp'])
                                                 /get_pip_size(row['instrument']), axis=1))
entries_df['realized_gains_usd'] = entries_df.apply(compute_realized_gains, axis=1)

filled_gropby = entries_df[entries_df['entry_exec_state'] == 'filled'].groupby([pd.Grouper(key='date', freq='W'), 'strategy']).agg(
                                    trade_count=("custom_id", "count"),
                                    avg_trade_duration=("trade_duration", "mean"),
                                    realized_gain_sum=("realized_gains_usd", "sum"),
                                    tp_pips_avg=("planned_tp_dist_from_fill_pips", "mean"),
                                    sl_pips_avg=("planned_sl_dist_from_fill_pips", "mean"),
                                    planned_gain_avg=("planned_gain_usd", "mean"),
                                    planned_loss_avg=("planned_loss_usd", "mean"),
                                    nearest_tp_pips_avg=("nearest_price_pip_distance_to_tp", "mean"),
                                    ).reset_index().rename(columns={'date': 'week'})

strategy_exit_reason_groupby = entries_df[entries_df['entry_exec_state'] == 'filled'].groupby([pd.Grouper(key='date', freq='W'),
                                    'strategy', 'exit_reason']).agg(
                                    trade_count=("custom_id", "count"),
                                    avg_trade_duration=("trade_duration", "mean"),
                                    realized_gain_sum=("realized_gains_usd", "sum"),
                                    tp_pips_avg=("planned_tp_dist_from_fill_pips", "mean"),
                                    sl_pips_avg=("planned_sl_dist_from_fill_pips", "mean"),
                                    planned_gain_avg=("planned_gain_usd", "mean"),
                                    planned_loss_avg=("planned_loss_usd", "mean"),
                                    nearest_tp_pips_avg=("nearest_price_pip_distance_to_tp", "mean"),
                                    ).reset_index().rename(columns={'date': 'week'})

#######################################
# Save Summary report to google drive #
#######################################

# Authenicate and create Summary work sheets
gc, creds = google_api_authentication()  # <--- return creds too
sh = gc.create(f"Forex Summary Report (2Y-5M) {DATE_STR}")
ws_filled_groupby = sh.sheet1
ws_filled_groupby.update_title("Strategy Summary")  # Add title to sheet 1
ws_ser_groupby = sh.add_worksheet(title="Exit Reason Summary", rows=1000, cols=20)
ws_filled_groupby.clear()
ws_ser_groupby.clear()

# Authenicate and create running work sheets
ws_running_results = gc.create("FOREX FULL RUNNING RESULTS (2Y-5M)")
ws_running = ws_running_results.sheet1
ws_running.update_title("Results")
ws_running.clear()

results_df = results.merge(
    life_cycle_df[['custom_id', 'open_time', 'close_time', 'trade_duration', 'exit_reason',
                   'exit_txn_id', 'trade_state_now', 'exit_price', 'latest_sl_type', 'latest_sl_price_set']],
    on='custom_id', how='left'
).copy()

# Set to Google Sheets Dataframe
set_with_dataframe(ws_filled_groupby, filled_gropby, include_column_header=True)
set_with_dataframe(ws_ser_groupby, strategy_exit_reason_groupby, include_column_header=True)
results_df = sanitize_for_sheets(results_df)
write_df_in_chunks(ws_running, results_df)

# Drive move (use IDs from created sheets)
drive = build("drive", "v3", credentials=creds)  # open drive

summary_ws_id = sh.id
results_ws_id = ws_running_results.id

# Get folder id
resp = drive.files().list(
    q=f"'{FOREX_ANALYTICS_FOLDER}' in parents and mimeType='application/vnd.google-apps.folder' and trashed=false",
    fields="files(id, name)"
).execute()
folders = resp.get("files", [])

for folder in folders:
    if folder['name'] == "Result Summaries Reports":
        folder_id = folder['id']
        drive.files().update(
            fileId=summary_ws_id,
            addParents=folder_id,
            removeParents="root",
            fields="id, parents",
        ).execute()
    elif folder['name'] == 'Running Results':
        folder_id = folder['id']
        drive.files().update(
            fileId=results_ws_id,
            addParents=folder_id,
            removeParents="root",
            fields="id, parents",
        ).execute()
