# Machine Condition Monitoring

Predicts whether a machine is **Normal** or **Faulty** from temperature, vibration, speed and current, and shows alerts on a web dashboard.

> This project uses randomly generated sample data with rule-based fault labels, not real machine readings.

## Tech stack
- Frontend: HTML, CSS, JavaScript
- Backend: Python, Flask
- ML: Pandas, NumPy, Scikit-learn (Random Forest)

## Files
| File | Purpose |
|---|---|
| `train.py` | Creates data, trains and evaluates the model |
| `app.py` | Flask server and `/predict` API |
| `index.html` | Dashboard |
| `requirements.txt` | Python libraries |

## Run
```
pip install -r requirements.txt
python train.py
python app.py
```
Open http://localhost:5000
