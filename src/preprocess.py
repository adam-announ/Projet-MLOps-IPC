import pandas as pd
from pathlib import Path

INPUT = Path("data/raw/i_i4166_data.xlsx")
OUTPUT = Path("data/processed/ipc_clean.csv")

MOIS = {
    "Janv": "01",
    "Févr": "02",
    "Mars": "03",
    "Avr": "04",
    "Mai": "05",
    "Juin": "06",
    "Juill": "07",
    "Août": "08",
    "Sept": "09",
    "Oct": "10",
    "Nov": "11",
    "Déc": "12"
}


def convertir_date(date):
    mois, annee = str(date).strip().split("-")
    return f"{annee}-{MOIS[mois.strip().rstrip('.')]}-01"


def preprocess():
    df = pd.read_excel(INPUT, header=None)

    print("Catégorie sélectionnée :", df.iloc[2, :2].tolist())

    ipc = pd.DataFrame({
        "date": df.iloc[1, 2:].values,
        "ipc": df.iloc[2, 2:].values
    })

    ipc["date"] = pd.to_datetime(
        ipc["date"].apply(convertir_date)
    )

    ipc["ipc"] = pd.to_numeric(
        ipc["ipc"], errors="coerce"
    )

    ipc = ipc.sort_values("date").reset_index(drop=True)

    assert ipc["ipc"].notna().all()
    assert ipc["date"].is_unique

    dates = pd.date_range(
        ipc["date"].min(),
        ipc["date"].max(),
        freq="MS"
    )

    assert ipc["date"].tolist() == dates.tolist()

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    ipc.to_csv(OUTPUT, index=False)

    print("Prétraitement terminé :", ipc.shape)


if __name__ == "__main__":
    preprocess()