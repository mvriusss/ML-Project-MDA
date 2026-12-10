import argparse
from pathlib import Path

import pandas as pd

from recomandari import PRAG_RATING, RecomandariFilme


PROIECT = Path(__file__).resolve().parent


def incarca_date(director):
    filme = pd.read_csv(director / "movies.csv").set_index("movieId")
    ratings = pd.read_csv(director / "ratings.csv")
    return filme, ratings


def imparte_cronologic(ratings):
    ratings = ratings.sort_values("timestamp", kind="stable")
    prag = ratings.iloc[int(0.8 * len(ratings))]["timestamp"]
    # Toate evaluările cu același timestamp rămân de aceeași parte a pragului.
    return ratings[ratings["timestamp"] < prag], ratings[ratings["timestamp"] >= prag]


def afiseaza_recomandari(filme, model, user_id, top):
    print(f"\nUtilizator MovieLens {user_id}")
    preferate = model.preferate.get(user_id, [])
    if preferate:
        titluri = [filme.at[film, "title"] for film in preferate[:5]]
        print("Exemple de filme apreciate: " + ", ".join(titluri))
    else:
        print("Profil fără ratinguri de cel puțin 4 stele. Se folosesc filmele populare.")

    print("\nMetoda popularității")
    for pozitie, film in enumerate(model.recomanda_populare(user_id, top), 1):
        print(f"{pozitie:2}. {filme.at[film, 'title']}")

    print("\nMetoda KNN")
    for pozitie, (film, scor) in enumerate(model.recomanda_knn(user_id, top), 1):
        motiv = f"scor {scor:.3f}" if scor is not None else "completare după popularitate"
        genuri = filme.at[film, "genres"].replace("|", ", ")
        print(f"{pozitie:2}. {filme.at[film, 'title']} — {genuri} ({motiv})")


def evalueaza(model, test, top):
    rezultate = []
    tinte_recunoscute = 0
    tinte_in_afara_catalogului = 0
    test_pozitiv = test[test["rating"] >= PRAG_RATING]
    for user_id, grup in test_pozitiv.groupby("userId"):
        if user_id not in model.istoric:
            continue
        tinte = set(grup["movieId"]) - model.istoric[user_id]
        relevante = tinte & model.catalog
        tinte_recunoscute += len(relevante)
        tinte_in_afara_catalogului += len(tinte - relevante)
        if not relevante:
            continue

        populare = set(model.recomanda_populare(user_id, top))
        knn = {film for film, _ in model.recomanda_knn(user_id, top)}
        rezultate.append({
            "userId": user_id,
            "filme_relevante": len(relevante),
            "recall_popularitate": len(populare & relevante) / len(relevante),
            "recall_knn": len(knn & relevante) / len(relevante),
        })
    return pd.DataFrame(rezultate), tinte_recunoscute, tinte_in_afara_catalogului


def salveaza_evaluare(rezultate, top, director):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    director.mkdir(parents=True, exist_ok=True)
    rezultate.to_csv(director / "recall_utilizatori.csv", index=False)
    medii = [
        rezultate["recall_popularitate"].mean(),
        rezultate["recall_knn"].mean(),
    ]
    for metoda, valoare in zip(["Popularitate", "KNN"], medii):
        print(f"Recall@{top} mediu — {metoda}: {valoare:.2%}")

    fig, ax = plt.subplots(figsize=(7, 4))
    bare = ax.bar(["Popularitate", "KNN"], [medie * 100 for medie in medii],
                  color=["#64748b", "#2563eb"], width=0.55)
    ax.bar_label(bare, labels=[f"{medie:.2%}" for medie in medii], padding=4)
    ax.set_ylim(0, max(1, max(medii) * 125))
    ax.set_ylabel("Recall mediu (%)")
    ax.set_title(f"Recomandări de filme | Recall@{top} pe MovieLens")
    ax.grid(axis="y", alpha=0.22)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(director / "comparatie_recall.png", dpi=180)
    plt.close(fig)
    print(f"Rezultate salvate în {director}")


def int_pozitiv(text):
    valoare = int(text)
    if valoare < 1:
        raise argparse.ArgumentTypeError("valoarea trebuie să fie cel puțin 1")
    return valoare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mod", nargs="?", choices=["demo", "evaluare"], default="demo")
    parser.add_argument("--user", type=int_pozitiv, help="ID de utilizator pentru demo")
    parser.add_argument("--top", type=int_pozitiv, default=10)
    parser.add_argument("--vecini", type=int_pozitiv, default=15)
    parser.add_argument("--date", type=Path, default=PROIECT / "data")
    parser.add_argument("--rezultate", type=Path, default=PROIECT / "rezultate")
    args = parser.parse_args()
    if args.mod == "evaluare" and args.user is not None:
        parser.error("--user se folosește în modul demo.")

    try:
        filme, ratings = incarca_date(args.date)
    except FileNotFoundError as eroare:
        parser.exit(1, f"Lipsește fișierul {eroare.filename}. Vezi README.md.\n")
    if ratings.empty:
        parser.exit(1, "Fișierul de ratinguri este gol.\n")

    if args.mod == "demo":
        model = RecomandariFilme(ratings, args.vecini)
        user_id = args.user
        if user_id is not None:
            afiseaza_recomandari(filme, model, user_id, args.top)
        else:
            for user_id in sorted(model.preferate)[:2]:
                afiseaza_recomandari(filme, model, user_id, args.top)
        return

    train, test = imparte_cronologic(ratings)
    model = RecomandariFilme(train, args.vecini)
    rezultate, in_catalog, in_afara = evalueaza(model, test, args.top)
    if rezultate.empty:
        parser.exit(1, "Nu există utilizatori eligibili pentru evaluare.\n")

    print(f"Evaluări de antrenare: {len(train):,}")
    print(f"Evaluări de test: {len(test):,}")
    print(f"Utilizatori evaluați: {len(rezultate)}")
    print(f"Filme relevante în catalog / în afara catalogului: {in_catalog} / {in_afara}")
    salveaza_evaluare(rezultate, args.top, args.rezultate)


if __name__ == "__main__":
    main()
