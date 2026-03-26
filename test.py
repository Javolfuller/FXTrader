import os
import joblib
import smtplib
import time
import numpy as np
import configparser
import pandas as pd
from pathlib import Path
from datetime import date, datetime
from email.message import EmailMessage
from xgboost import XGBClassifier, XGBRegressor
from forexBotUtil.utilities import get_model_training_data

t0 = time.time()
data = get_model_training_data(24, 5)
t_end = time.time()

print('time elapsed: ', t_end-t0)
