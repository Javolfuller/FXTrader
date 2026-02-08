Got it—GitHub shows it scrambled when the Markdown isn’t formatted cleanly. Here’s a **clean, GitHub‑friendly README** with a proper tree block so it renders correctly:

```markdown
# Forex Algo Trader

Python-based intraday FX trading system using ML for entries and TP/SL prediction.

---

## Project Structure

```
forexAlgoTrader/
├─ forexBotUtil/
│  └─ utilities.py
├─ models/
│  ├─ all_models/
│  ├─ production/
│  └─ base_models/
├─ results_data/
├─ baseLineStrategyAutomation.py
├─ skewStrategyAutomation.py
├─ returnBuildUpStrategyAutomation.py
├─ bounceStrategyAutomation.py
├─ config.ini
└─ README.md
```

---

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Create `config.ini`:
```
[API]
accountID=YOUR_ACCOUNT_ID
access_token=YOUR_ACCESS_TOKEN
```

---

## Run Strategies

```bash
python baseLineStrategyAutomation.py
python skewStrategyAutomation.py
python returnBuildUpStrategyAutomation.py
python bounceStrategyAutomation.py
```

---

## Notes
- Use practice accounts first.
- Logging outputs go to `results_data/`.
- Models saved in `models/all_models/` and mirrored in `models/production/`.
```

If you want me to update your local `README.md` directly, tell me and I’ll patch it.
