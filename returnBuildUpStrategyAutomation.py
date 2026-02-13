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
                                    feature_selection, position_size_units, generate_forex_order, get_fill_price,api, accountID)

# Load config file
config = configparser.ConfigParser()
config.read(os.path.abspath('./config.ini'))

# set up credentials for API
accountID = config["API"]["accountID"]
access_token = config["API"]["access_token"]

# Set Market Stratgies
strategy = 'return_buildup'

########################################################################
################### Step 1. Data Collection and Prep ###################
########################################################################

data = get_candles(data_lookback_in_hours=18, candle_type_in_mins=10)
file_path = f"results_data/FOREX_MARKET_DATA_{strategy.upper()}_{date.today()}.xlsx"
features = feature_selection(data)

# save to todays' start data file
with pd.ExcelWriter(file_path) as writer:
    data.to_excel(writer, sheet_name='collectedCandles', index=False)
    pd.DataFrame().to_excel(writer, sheet_name='predictions', index=False)

###############################################################
################### Step 2. Market Analysis ###################
###############################################################

while True:

    current_candle = data[-1:].copy()

    # Get active models for production
    entry_model, entry_model_path = get_active_entry_model_for_production(strategy)
    entry_model.set_params(n_jobs=1)
    position = int(entry_model.predict(current_candle[features])[0]) # Get Classification Prediction
    # order_list = api.request(orders.OrderList(accountID)) # Check account for active trades # <--------- ADD back to logic after testing

    # output
    current_candle['entry_model_used'] = entry_model_path
    current_candle[f'{strategy}_position_encoder'] = position
    current_candle[f'{strategy}_position'] = (current_candle[f'{strategy}_position_encoder']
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


    if position in (1, 2) : #or len(order_list['orders']) < 1:

        # Predictions
        tk_pred = float(np.expm1(take_profit_model.predict(current_candle[features]))[0])
        sl_pred = float(np.expm1(stop_loss_model.predict(current_candle[features]))[0])
        cc_close = float(current_candle['mid.c'].iloc[0])

        # Delete for cpu
        del take_profit_model
        del stop_loss_model
        gc.collect()

        # Calibrate predictions
        if pos == "buy":
            tk_pred = max(tk_pred, cc_close + 0.00035)
            sl_pred = min(sl_pred, cc_close - 0.0002)

        elif pos == "sell":
            tk_pred = min(tk_pred, cc_close - 0.00035)
            sl_pred = max(sl_pred, cc_close + 0.0002)

        # Grab account balance
        r = accounts.AccountDetails(accountID)
        acc_bal = float(api.request(r)['account']['balance'])

        # Generate Position Size
        pos_size, lot_size, risk_usd, pip_value_per_unit_usd, risk_pct = position_size_units(cc_close, float(sl_pred), account_balance=acc_bal)

        # convert to native types + round
        tk_pred = Decimal(str(tk_pred)).quantize(Decimal("0.00001"))
        sl_pred = Decimal(str(sl_pred)).quantize(Decimal("0.00001"))

        # Make market order
        order = generate_forex_order(position=pos, position_size=pos_size,
                                    take_profit=tk_pred, stop_loss=sl_pred)

        # Get order & market order information was filled on
        entry_price = get_fill_price(order)
        units = float(order["orderCreateTransaction"]["units"]) if "orderCreateTransaction" in order else np.nan # <-- Just incase market isnt filled
        order_id = order["orderCreateTransaction"]["id"] if "orderCreateTransaction" in order else np.nan # <-- Just incase market isnt filled
        pip_value_usd = pip_value_per_unit_usd * abs(units)
        tp_distance = abs(entry_price - float(tk_pred)) / 0.0001 if entry_price else np.nan # <-- Just incase market isnt filled
        sl_distance = abs(entry_price - float(sl_pred)) / 0.0001 if entry_price else np.nan

        print(f"Trade entered for trade: {strategy} at {datetime.now()} - Positioin: {pos} - Candle trigger: {current_candle['mid.c'].iloc[0]} - Take Profit: {tk_pred} - Stop Loss: {sl_pred} - Position Size: {pos_size} ")
        print("")

    else:
        # Hold, no predictions
        r = accounts.AccountDetails(accountID)

        cc_close = np.nan
        tp_model_path = np.nan
        sl_model_path = np.nan
        tk_pred = np.nan
        sl_pred = np.nan
        pos = 'hold'
        pos_size = np.nan
        acc_bal = float(api.request(r)['account']['balance'])
        order_id = np.nan
        risk_pct = np.nan
        risk_usd = np.nan
        lot_size = np.nan
        units = np.nan
        entry_price = np.nan
        tp_distance = np.nan
        sl_distance = np.nan
        pip_value_usd = np.nan

    # Output Columns
    current_candle['candle_trigger'] = cc_close
    current_candle['tp_model_used'] = tp_model_path
    current_candle['sl_model_used'] = sl_model_path
    current_candle['intended_take_profit'] = tk_pred
    current_candle['intended_stop_loss'] = sl_pred
    current_candle['intended_position_size'] = pos_size # <-- calculated in function
    current_candle['acc_balance_bf_entry'] = acc_bal
    current_candle['order_id'] = order_id
    current_candle['risk_pct'] = risk_pct
    current_candle['risk_usd'] = risk_usd
    current_candle['lot_size'] = lot_size
    current_candle['position_size'] = units # <-- actual position size from order
    current_candle['entry_price'] = entry_price
    current_candle['expected_tp_distance'] = tp_distance if entry_price else np.nan # <-- Just incase market isnt filled
    current_candle['expected_sl_distance'] = sl_distance if entry_price else np.nan # <-- Just incase market isnt filled
    current_candle['pip_value_usd'] = pip_value_usd
    current_candle['expected_gain'] = tp_distance * pip_value_usd if entry_price else np.nan # <-- Just incase market isnt filled
    current_candle['expected_loss'] = sl_distance * pip_value_usd if entry_price else np.nan # <-- Just incase market isnt filled
    current_candle['slippage'] = abs(entry_price - cc_close) if entry_price else np.nan


    ###############################################################
    ################### Step 3. Output Results ####################
    ###############################################################

    # save to todays' start data file
    with pd.ExcelWriter(file_path, mode="a", if_sheet_exists="overlay") as writer:
        sheet = writer.sheets.get("predictions")
        if sheet is None:
            startrow = 0
            header = True
        else:
            # find last row with any value
            last_row = 0
            for row in range(sheet.max_row, 0, -1):
                if any(sheet.cell(row=row, column=col).value is not None for col in range(1, sheet.max_column + 1)):
                    last_row = row
                    break
            startrow = last_row
            header = (startrow == 0)

        current_candle.to_excel(
            writer,
            sheet_name="predictions",
            index=False,
            startrow=startrow,
            header=header
        )

    time.sleep(600) # 10 min time out

    last_candle = current_candle['datetime'].iloc[0]
    try:
        data = get_candles(data_lookback_in_hours=18, candle_type_in_mins=10)
    except Exception as e:
        print(f"get_canldes failed {strategy}")
        raise
