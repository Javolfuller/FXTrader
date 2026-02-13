import os
from shutil import move
from pathlib import Path
from datetime import date
from dateutil.relativedelta import relativedelta



strategies = ['base_line', 'return_buildup', 'skew', 'bounce']
cutoff = int((date.today() - relativedelta(months=1)).strftime('%Y%m%d'))

##################### Step 1 - Collect all files in production per strategy #####################
all_files = []
for strat in strategies:
    production_path = Path(f"./models/all_models/{strat}")
    files_to_move = [str(item) for item in production_path.iterdir() if '.pkl' in str(item)]
    all_files.extend(files_to_move)

##################### Step 2 - filter for models to archive #####################
archive_models = []
for file in all_files:
    file_dt_int = int(file[-12:-4])
    if file_dt_int <= cutoff:
        archive_models.extend([file])

##################### Step 3 - move to archive folder #####################
for arch_file in archive_models:

    os.makedirs("./models/archive", exist_ok=True)
    strip_path = '/'.join(arch_file.split('/')[2:])
    move(f"./models/{strip_path}",
                f"./models/archive/{strip_path}")
