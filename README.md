# Same Photo, Different Language: VLM pomegranate disease pilot

Pilot study testing whether vision-language models diagnose pomegranate fruit diseases equally well when the same question is asked in English, Hindi and Marathi.

- Data: Pomegranate Fruit Diseases Dataset (Pakruddin & Hemavathy, Data in Brief, 2024), DOI 10.17632/b6s2rkpmvh.1. Images are not included in this repo.
- Models: Gemini 3.5 Flash-Lite (main), Gemma 4 31B (spot check)
- `run_pilot.py` sends each image with the same multiple-choice question in three languages and saves the answers.
- `analyze.py` computes accuracy, macro F1, McNemar tests and charts.
- `results/` holds the pilot outputs (December 2026).

## Run
pip install -r requirements.txt
export GEMINI_API_KEY="your-key"
python run_pilot.py --data DATA --per-class 30 --model gemini-3.5-flash-lite --out results/lite.csv
python analyze.py
