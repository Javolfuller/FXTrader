import gc
import os
import time
import warnings
warnings.filterwarnings("ignore")
# Cap computation to on thread
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd
import configparser
from decimal import Decimal
from datetime import date, datetime
from oandapyV20.endpoints import orders
import oandapyV20.endpoints.accounts as accounts
from forexBotUtil.utilities import (get_candles, get_active_exit_model_for_production, get_active_entry_model_for_production,
                                    margin_cap_position_size_units, feature_selection, position_size_units, generate_forex_order,
                                    get_fill_price, get_pip_size, enforce_datatype, api)

# Load config file
config = configparser.ConfigParser()
config.read(os.path.abspath('./config.ini'))

# set up credentials for API
accountID = config["API"]["RBUAccountID"]
access_token = config["API"]["access_token"]

# Set Market Stratgies
strategy = 'return_buildup'

########################################################################
################### Step 1. Data Collection and Prep ###################
########################################################################

data = get_candles(data_lookback_in_hours=18, candle_type_in_mins=5)
file_path = f"results_data/FOREX_MARKET_DATA_{strategy.upper()}_{date.today()}.parquet"
features = feature_selection(data)

###############################################################
################### Step 2. Market Analysis ###################
###############################################################

while True:
    try:
        current_candle = data[-1:].copy()

        # Get active models for production
        entry_model, entry_model_path = get_active_entry_model_for_production(strategy)
        entry_model.set_params(n_jobs=1)
        position = int(entry_model.predict(current_candle[features])[0]) # Get Classification Prediction

        # output
        current_candle['entry_model_used'] = entry_model_path
        current_candle[f'{strategy}_position_encoded'] = position
        current_candle[f'{strategy}_position'] = (current_candle[f'{strategy}_position_encoded']
                                                .map({0: "hold",
                                                        1: "buy",
                                                        2: "sell"}))

        if position == 1:

            # Get Exit model for buy position
            take_profit_model, tp_model_path = get_active_exit_model_for_production(strategy, 'buy', 'tp')
            stop_loss_model, sl_model_path = get_active_exit_model_for_production(strategy, 'buy', 'sl')
            take_profit_model.set_params(n_jobs=1)
            stop_loss_model.set_params(n_jobs=1)
            pos = 'buy'

        elif position == 2:

            # Get Exit model for sell position
            take_profit_model, tp_model_path = get_active_exit_model_for_production(strategy, 'sell', 'tp')
            stop_loss_model, sl_model_path = get_active_exit_model_for_production(strategy, 'sell', 'sl')
            take_profit_model.set_params(n_jobs=1)
            stop_loss_model.set_params(n_jobs=1)
            pos = 'sell'


        if position in (1, 2) :

            # Predictions
            # Predictions are in log(pips) -> convert to pips
            tp_pred_log = float(take_profit_model.predict(current_candle[features])[0])
            sl_pred_log = float(stop_loss_model.predict(current_candle[features])[0])

            # Numeric safety (log space)
            tp_pred_log = np.clip(tp_pred_log, 0.0, np.log1p(300.0))
            sl_pred_log = np.clip(sl_pred_log, 0.0, np.log1p(300.0))

            tp_pred_pips_raw = float(np.expm1(tp_pred_log))
            sl_pred_pips_raw = float(np.expm1(sl_pred_log))

            # Business caps
            tp_pred_pips = float(np.clip(tp_pred_pips_raw, 0.5, 30.0))
            sl_pred_pips = float(np.clip(sl_pred_pips_raw, 0.5, 4.75))

            cc_close = float(current_candle['mid.c'].iloc[0])
            pip_size = get_pip_size(current_candle["instrument"].iloc[0])

            # Delete for cpu
            del take_profit_model
            del stop_loss_model
            gc.collect()

            # Convert pips -> prices
            if pos == "buy":
                tk_pred = cc_close + (tp_pred_pips * pip_size)
                sl_pred = cc_close - (sl_pred_pips * pip_size)
            else:  # sell
                tk_pred = cc_close - (tp_pred_pips * pip_size)
                sl_pred = cc_close + (sl_pred_pips * pip_size)

            # Grab account balance
            r = accounts.AccountDetails(accountID=accountID)
            acc_bal = float(api.request(r)['account']['balance'])

            # Generate Position Size
            pos_size, lot_size, risk_usd, pip_value_per_unit_usd, risk_pct = margin_cap_position_size_units(cc_close, float(sl_pred), account_id=accountID)

            # convert to native types + round
            tk_pred = Decimal(str(tk_pred)).quantize(Decimal("0.00001"))
            sl_pred = Decimal(str(sl_pred)).quantize(Decimal("0.00001"))

            if pos_size == 0:
                pos = 'skip'
                entry_exec_state = "skip"
                entry_price = np.nan
                units = pos_size
                submit_txn_id = pd.NA
                submit_txn_type = pd.NA
                fill_txn_id = pd.NA
                fill_txn_type = pd.NA
                fill_order_id = pd.NA
                trade_opened_id = pd.NA
                cancel_txn_id = pd.NA
                cancel_txn_type = pd.NA
                last_txn_id = pd.NA
                pip_value_usd = pip_value_per_unit_usd * abs(units)
                tp_distance = abs(entry_price - float(tk_pred)) / pip_size if pd.notna(entry_price) else np.nan # <-- Just incase market isnt filled
                sl_distance = abs(entry_price - float(sl_pred)) / pip_size if pd.notna(entry_price) else np.nan # <-- Just incase market isnt filled
            else:
                # Make market order
                order = generate_forex_order(position=pos, position_size=pos_size,
                                            take_profit=tk_pred, stop_loss=sl_pred,
                                            accountID=accountID, is_trailing=True)

                # Get order & market order information was filled on
                create_txn = order.get("orderCreateTransaction", {}) or {}
                fill_txn = order.get("orderFillTransaction", {}) or {}
                cancel_txn = order.get("orderCancelTransaction", {}) or {}

                submit_txn_id = create_txn.get("id", pd.NA)
                submit_txn_type = str(create_txn.get("type") or "")        # MARKET_ORDER

                fill_txn_id = fill_txn.get("id", pd.NA)
                fill_txn_type = str(fill_txn.get("type") or "")          # ORDER_FILL
                fill_order_id = fill_txn.get("orderID", pd.NA)
                trade_opened_id = (fill_txn.get("tradeOpened") or {}).get("tradeID", pd.NA)

                cancel_txn_id   = cancel_txn.get("id", pd.NA)
                cancel_txn_type = str(cancel_txn.get("type") or "")        # ORDER_CANCEL
                last_txn_id = order.get("lastTransactionID", pd.NA)

                is_true_fill = (
                    fill_txn_type == "ORDER_FILL"
                    and pd.notna(fill_txn_id)
                    and pd.notna(trade_opened_id)
                    and pd.notna(fill_order_id)
                    and pd.notna(submit_txn_id)
                    and str(fill_order_id) == str(submit_txn_id)
                )

                if is_true_fill:
                    entry_exec_state = "filled"
                elif cancel_txn_type == "ORDER_CANCEL":
                    entry_exec_state = "cancelled"
                elif submit_txn_type == "MARKET_ORDER":
                    entry_exec_state = "submitted"
                else:
                    entry_exec_state = "submit_failed"

                entry_price = get_fill_price(order)
                units = float(order["orderCreateTransaction"]["units"]) if "orderCreateTransaction" in order else np.nan # <-- Just incase market isnt filled
                pip_value_usd = pip_value_per_unit_usd * abs(units)
                tp_distance = abs(entry_price - float(tk_pred)) / pip_size if pd.notna(entry_price) else np.nan # <-- Just incase market isnt filled
                sl_distance = abs(entry_price - float(sl_pred)) / pip_size if pd.notna(entry_price) else np.nan # <-- Just incase market isnt filled

                print(f"Trade entered for trade: {strategy} at {datetime.now()} - Positioin: {pos} - Candle trigger: {current_candle['mid.c'].iloc[0]} - Take Profit: {tk_pred} - Stop Loss: {sl_pred} - Position Size: {pos_size} ")
                print("")

        else:
            # Hold, no predictions
            cc_close = np.nan
            tp_model_path = np.nan
            sl_model_path = np.nan
            tk_pred = np.nan
            sl_pred = np.nan
            tp_pred_pips_raw = np.nan
            sl_pred_pips_raw = np.nan
            tp_pred_pips = np.nan
            sl_pred_pips = np.nan
            pos = 'hold'
            entry_exec_state = 'hold'
            pos_size = np.nan
            r = accounts.AccountDetails(accountID=accountID)
            acc_bal = float(api.request(r)['account']['balance'])
            risk_pct = np.nan
            risk_usd = np.nan
            lot_size = np.nan
            units = np.nan
            entry_price = np.nan
            tp_distance = np.nan
            sl_distance = np.nan
            pip_value_usd = np.nan
            submit_txn_id = pd.NA
            submit_txn_type = pd.NA
            fill_txn_id = pd.NA
            fill_txn_type = pd.NA
            fill_order_id = pd.NA
            trade_opened_id = pd.NA
            cancel_txn_id = pd.NA
            cancel_txn_type = pd.NA
            last_txn_id = pd.NA

        # Output Columns
        current_candle['submit_txn_id'] = submit_txn_id
        current_candle['submit_txn_type'] = submit_txn_type
        current_candle['fill_txn_id'] = fill_txn_id
        current_candle['fill_txn_type'] = fill_txn_type
        current_candle['fill_order_id'] = fill_order_id
        current_candle["trade_opened_id"] = trade_opened_id
        current_candle['cancel_txn_id'] = cancel_txn_id
        current_candle['cancel_txn_type'] = cancel_txn_type
        current_candle['last_txn_id'] = last_txn_id
        current_candle['entry_exec_state'] = entry_exec_state
        current_candle['skip_reason'] = 'margin_cap' if pos == 'skip' else np.nan
        current_candle['account_id'] = accountID
        current_candle['candle_trigger'] = cc_close
        current_candle['tp_model_used'] = tp_model_path
        current_candle['sl_model_used'] = sl_model_path
        current_candle['predicted_tp_dist_pips_raw'] = tp_pred_pips_raw
        current_candle['predicted_sl_dist_pips_raw'] = sl_pred_pips_raw
        current_candle['predicted_tp_dist_pips'] = tp_pred_pips
        current_candle['predicted_sl_dist_pips'] = sl_pred_pips
        current_candle['planned_tp_price'] = float(tk_pred)
        current_candle['planned_sl_price'] = float(sl_pred)
        current_candle['requested_units'] = pos_size # <-- calculated in function
        current_candle['acc_balance_bf_entry'] = acc_bal
        current_candle['risk_pct'] = risk_pct
        current_candle['risk_usd'] = risk_usd
        current_candle['lot_size'] = lot_size
        current_candle['submitted_units'] = units # <-- actual position size from order
        current_candle['entry_price'] = entry_price
        current_candle['planned_tp_dist_from_fill_pips'] = tp_distance
        current_candle['planned_sl_dist_from_fill_pips'] = sl_distance
        current_candle['pip_value_usd'] = pip_value_usd
        current_candle['planned_gain_usd'] = tp_distance * pip_value_usd if pd.notna(entry_price) else np.nan # <-- Just incase market isnt filled
        current_candle['planned_loss_usd'] = sl_distance * pip_value_usd if pd.notna(entry_price) else np.nan # <-- Just incase market isnt filled
        current_candle['slippage'] = abs(entry_price - cc_close) if pd.notna(entry_price) else np.nan

        ###############################################################
        ################### Step 3. Output Results ####################
        ###############################################################

        # save to todays' start data file
        if os.path.exists(file_path):
            existing = pd.read_parquet(file_path, engine='pyarrow')
            out = pd.concat([existing, current_candle], ignore_index=True)
        else:
            out = current_candle.copy()
        # Safety dedupe
        out["datetime"] = pd.to_datetime(out["datetime"], utc=True, errors="coerce")
        out = out.sort_values("datetime").drop_duplicates(
            subset=["datetime", "account_id", "entry_model_used"], keep="last"
        )
        # Enforce proper datatypes
        enforce_datatype(out).to_parquet(file_path, index=False, engine='pyarrow')

        time.sleep(300) # 10 min time out

        data = get_candles(data_lookback_in_hours=18, candle_type_in_mins=5)
    except Exception as e:
        print(f"Loop failed {strategy}")
        continue
