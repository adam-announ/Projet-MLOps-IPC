import subprocess
import sys
import pandas as pd

from prefect import flow, task


def run_command(command):

    result = subprocess.run(
        command,
        capture_output=True,
        text=True
    )

    print(result.stdout)
    print(result.stderr)

    result.check_returncode()


@task(name="Preparation des donnees", retries=2)
def prepare_data():

    run_command(["dvc", "repro", "features"])


@task(name="Entrainement et comparaison")
def train_models():

    run_command(["dvc", "repro", "advanced"])


@task(name="Verification du meilleur modele")
def check_winner():

    df = pd.read_csv("reports/validation_all.csv")
    winner = df.sort_values("mae").iloc[0]["model"]

    print("Meilleur modèle :", winner)

    if winner != "ARIMA":
        raise ValueError(
            "Le meilleur modèle a changé : validation manuelle nécessaire."
        )


@task(name="Enregistrement du candidat")
def register_model():

    run_command([sys.executable, "src/register_model.py"])


@task(name="Controle qualite et promotion")
def promote_model():

    run_command([sys.executable, "src/promote.py"])


@task(name="Explicabilite SHAP")
def explain_model():

    run_command([sys.executable, "src/explain.py"])


@flow(name="Pipeline-MLOps-IPC", log_prints=True)
def pipeline():

    prepare_data()
    train_models()
    check_winner()
    register_model()
    promote_model()
    explain_model()

    print("Pipeline MLOps terminé avec succès")


if __name__ == "__main__":
    pipeline()