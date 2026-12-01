# GenAI-MLflow

## Setup

Run these commands in PowerShell from the project folder:

```powershell
cd D:\RUPP\Y3S1\PP\Demo\GenAI-MLflow
```

Create and activate a virtual environment, then install the dependencies:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell blocks environment activation, run `.\venv\Scripts\python.exe` in place of `python` in the commands below.

Copy `_.env.example` to `.env` if `.env` does not already exist. Add the API key for the provider(s) you want to use to `.env`. Keep `.env` private and do not commit it.

## Run

Start the MLflow tracking server in one PowerShell terminal:

```powershell
.\venv\Scripts\Activate.ps1
mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

In a second terminal, from the project folder, run the smoke test:

```powershell
.\venv\Scripts\Activate.ps1
python quick_test.py
```

The test calls each model configured in `config.py`. When it completes, open [http://localhost:5000](http://localhost:5000) and select the experiment's **Traces** tab.

To evaluate and compare the configured models, run this from the second terminal:

```powershell
python run_comparison.py
```

`app.py` provides the model-calling functions used by these scripts; it is not a standalone UI.