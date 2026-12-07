# Experiments

Code for the paper in `finalpaper/paper` (three levels up). It needs Python 3.12 and the packages in `requirements.txt`. Everything runs on a CPU. The data come from `data/flights.csv` in the repository root, which is stored with Git LFS. Run the scripts from inside this folder.

| File | Purpose |
|---|---|
| `data.py` | Loads route R1 flights, rotates velocity into the world frame, resamples to 10 Hz, labels regimes, cuts windows, defines the flight-level splits |
| `models.py` | Logistic regression, random forest and RBF-kernel SVM on window statistics |
| `run.py` | Hyperparameter search, main comparison, ablations |
| `transfer.py` | Train on R1, test on unseen routes R2 to R7 |
| `figures_data.py`, `report.py` | Dataset figures; result tables and figures for the paper |

Run them in this order. Each run is appended to `results/*.jsonl`, so an interrupted stage resumes where it stopped.

```bash
python run.py tune main
python run.py ablate --models RF SVM
python transfer.py
python figures_data.py
python report.py
```

If several stages run at once, set `OMP_NUM_THREADS` for each process (for example 2). Otherwise the CPU libraries oversubscribe the cores and slow everything down.
