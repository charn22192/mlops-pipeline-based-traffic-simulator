# RL Traffic Signal Control

## Project Structure
- sim/ : Environment
- agents/ : Q-learning
- configs/ : Experiment configs
- experiments/ : Logs
- models/ : Saved policies
- app/ : Deployment UI

## Run Instructions

### Train
python train.py --config configs/qlearning_v1.yaml

### Evaluate
python evaluate.py

### Run App
streamlit run app/app.py

## Experiments
- exp-qlearning-1 → epsilon = 0.3
- exp-qlearning-2 → epsilon = 0.05