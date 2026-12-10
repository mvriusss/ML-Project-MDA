"""Sistem de recomandare de filme pe MovieLens: popularitate, KNN, genuri, hibrid și factori latenți (ALS)."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from recomandari import ALPHA_IMPLICIT, METODE, PRAG_RATING, RecomandariFilme


PROIECT = Path(__file__).resolve().parent
VALORI_ALPHA = [round(alpha, 1) for alpha in np.linspace(0, 1, 11)]
GRILA_FACTORI = {"numar_factori": [32, 64, 128], "regularizare": [25.0, 50.0, 100.0]}
ITERATII_MAXIME = 12
FACTORI_FIXI = {"incredere": 10.0, "pondere_genuri": 1.0, "seed": 0}
FACTORI_IMPLICITI = {"numar_factori": 64, "regularizare": 50.0, "iteratii": 10, **FACTORI_FIXI}
FISIER_MODEL = PROIECT / "model" / "model_factori.npz"
FISIER_HIPERPARAMETRI = PROIECT / "rezultate" / "hiperparametri.json"


def incarca_date(director):
    filme = pd.read_csv(director / "movies.csv").set_index("movieId")
    ratings = pd.read_csv(director / "ratings.csv")
    return filme, ratings


def imparte_per_utilizator(ratings, proportie_test=0.2):
    ratings = ratings.sort_values(["userId", "timestamp", "movieId"], kind="stable")
    pozitie = ratings.groupby("userId").cumcount()
    total = ratings.groupby("userId")["movieId"].transform("size")
    in_test = pozitie >= (1 - proportie_test) * total
    return ratings[~in_test], ratings[in_test]


def tinte_relevante(model, test):
    tinte = {}
    in_afara_catalogului = 0
    pozitive = test[test["rating"] >= PRAG_RATING]
    for user_id, grup in pozitive.groupby("userId"):
        if user_id not in model.istoric:
            continue
        noi = set(grup["movieId"]) - model.istoric[user_id]
        relevante = noi & model.catalog
        in_afara_catalogului += len(noi - relevante)
        if relevante:
            tinte[user_id] = relevante
    return tinte, in_afara_catalogului


def evalueaza(model, tinte, top, metoda, alpha=None):
    randuri = []
    recomandate = set()
    for user_id, relevante in tinte.items():
        filme = {film for film, _ in model.recomanda(user_id, top, metoda, alpha)}
        recomandate |= filme
        nimerite = len(filme & relevante)
        randuri.append({
            "userId": user_id,
            "metoda": metoda,
            "recall": nimerite / len(relevante),
            "precizie": nimerite / top,
        })
    return pd.DataFrame(randuri), len(recomandate) / len(model.catalog)


def alege_alpha(train, filme, top, vecini):
    train_redus, validare = imparte_per_utilizator(train)
    model = RecomandariFilme(train_redus, filme, vecini)
    tinte, _ = tinte_relevante(model, validare)
    curba = {
        alpha: evalueaza(model, tinte, top, "hibrid", alpha)[0]["recall"].mean()
        for alpha in VALORI_ALPHA
    }
    return max(curba, key=curba.get), curba


def alege_factori(train, filme, top, vecini):
    """Caută numărul de factori, regularizarea și numărul de iterații după Recall pe validare."""
    train_redus, validare = imparte_per_utilizator(train)
    model = RecomandariFilme(train_redus, filme, vecini)
    tinte, _ = tinte_relevante(model, validare)
    randuri = []
    for numar_factori in GRILA_FACTORI["numar_factori"]:
        for regularizare in GRILA_FACTORI["regularizare"]:
            def masoara(iteratie, factori):
                recall = evalueaza(model, tinte, top, "factori")[0]["recall"].mean()
                randuri.append({
                    "numar_factori": numar_factori, "regularizare": regularizare,
                    "iteratie": iteratie, "recall": recall, "cost": factori.istoric_cost[-1],
                })
            model.antreneaza_factori(
                masoara, numar_factori=numar_factori, regularizare=regularizare,
                iteratii=ITERATII_MAXIME, **FACTORI_FIXI,
            )
    curba = pd.DataFrame(randuri)
    cel_mai_bun = curba.loc[curba["recall"].idxmax()]
    alese = {
        "numar_factori": int(cel_mai_bun["numar_factori"]),
        "regularizare": float(cel_mai_bun["regularizare"]),
        "iteratii": int(cel_mai_bun["iteratie"]),
        **FACTORI_FIXI,
    }
    return alese, curba


def citeste_hiperparametri(director=None):
    cale = FISIER_HIPERPARAMETRI if director is None else director / "hiperparametri.json"
    if cale.exists():
        return json.loads(cale.read_text(encoding="utf-8"))
    return {"alpha": ALPHA_IMPLICIT, "factori": FACTORI_IMPLICITI}


def pregateste_factori(model, cale=FISIER_MODEL):
    """Încarcă modelul învățat de pe disc; dacă lipsește sau e pentru alte date, îl antrenează."""
    try:
        model.incarca_factori(cale)
        return False
    except (FileNotFoundError, ValueError):
        model.antreneaza_factori(**citeste_hiperparametri()["factori"])
        model.salveaza_factori(cale)
        return True


def afiseaza_recomandari(filme, model, user_id, top, metoda):
    print(f"\nUtilizator MovieLens {user_id}")
    preferate = model.preferate.get(user_id, [])
    if preferate:
        titluri = [filme.at[film, "title"] for film in preferate[:5]]
        print("Exemple de filme apreciate: " + ", ".join(titluri))
        print("Genuri preferate: " + ", ".join(model.genuri_preferate(user_id)))
    elif user_id not in model.istoric:
        print("Utilizatorul nu există în date. Se recomandă filmele populare.")
    else:
        print("Nu are ratinguri de cel puțin 4 stele. Se recomandă filmele populare.")

    index = model.index_user.get(user_id)
    if metoda == "factori" and index is not None:
        afinitate = model.factori.afinitate_genuri(model.factori.utilizatori[index])
        ordine = np.argsort(-afinitate)[:3]
        print("Genuri învățate de model: " + ", ".join(
            f"{model.nume_genuri[i]} ({afinitate[i]:.2f})" for i in ordine))

    detaliu = f" (alpha = {model.alpha})" if metoda == "hibrid" else ""
    print(f"\nMetoda: {metoda}{detaliu}")
    for pozitie, (film, scor) in enumerate(model.recomanda(user_id, top, metoda), 1):
        genuri = filme.at[film, "genres"].replace("|", ", ")
        if scor == 0:
            motiv = "după popularitate"
        elif metoda == "factori":
            motiv = f"preferință prezisă {scor:.3f}"
        else:
            motiv = f"scor {scor:.3f}"
        print(f"{pozitie:2}. {filme.at[film, 'title']} — {genuri} ({motiv})")


def salveaza_rezultate(sumar, detalii, curba, alpha, top, director,
                       curba_factori, hiperparametri, cost_antrenare):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    director.mkdir(parents=True, exist_ok=True)
    sumar.to_csv(director / "sumar_metode.csv", index=False)
    detalii.to_csv(director / "rezultate_utilizatori.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4))
    culori = ["#94a3b8", "#64748b", "#60a5fa", "#2563eb", "#7c3aed"]
    bare = ax.bar(sumar["metoda"], sumar["recall"] * 100, color=culori[:len(sumar)], width=0.6)
    ax.bar_label(bare, labels=[f"{valoare:.2%}" for valoare in sumar["recall"]], padding=4)
    ax.set_ylim(0, sumar["recall"].max() * 125)
    ax.set_ylabel("Recall mediu (%)")
    ax.set_title(f"Recall@{top} pe setul de test MovieLens")
    ax.grid(axis="y", alpha=0.22)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(director / "comparatie_metode.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(list(curba), [valoare * 100 for valoare in curba.values()],
            marker="o", color="#2563eb")
    ax.axvline(alpha, color="#64748b", linestyle="--", label=f"alpha ales = {alpha}")
    ax.set_xlabel("alpha (0 = doar genuri, 1 = doar KNN)")
    ax.set_ylabel("Recall mediu (%)")
    ax.set_title(f"Alegerea lui alpha pe setul de validare | Recall@{top}")
    ax.grid(alpha=0.22)
    ax.legend()
    fig.tight_layout()
    fig.savefig(director / "alegere_alpha.png", dpi=180)
    plt.close(fig)

    curba_factori.to_csv(director / "alegere_factori.csv", index=False)
    (director / "hiperparametri.json").write_text(
        json.dumps(hiperparametri, indent=2, ensure_ascii=False), encoding="utf-8")

    alese = hiperparametri["factori"]
    tabel = curba_factori.groupby(["numar_factori", "regularizare"])["recall"].max().unstack()
    fig, ax = plt.subplots(figsize=(6, 4))
    imagine = ax.imshow(tabel.to_numpy() * 100, cmap="Purples")
    for (i, j), valoare in np.ndenumerate(tabel.to_numpy()):
        ax.text(j, i, f"{valoare:.2%}", ha="center", va="center",
                color="white" if valoare >= tabel.to_numpy().mean() else "black")
    ax.set_xticks(range(len(tabel.columns)), [f"{v:g}" for v in tabel.columns])
    ax.set_yticks(range(len(tabel.index)), tabel.index)
    ax.set_xlabel("regularizare λ")
    ax.set_ylabel("număr de factori k")
    ax.set_title(f"Alegerea factorilor pe validare | Recall@{top}")
    fig.colorbar(imagine, ax=ax, label="Recall (%)")
    fig.tight_layout()
    fig.savefig(director / "alegere_factori.png", dpi=180)
    plt.close(fig)

    aleasa = curba_factori[
        (curba_factori["numar_factori"] == alese["numar_factori"])
        & (curba_factori["regularizare"] == alese["regularizare"])
    ]
    fig, (stanga, dreapta) = plt.subplots(1, 2, figsize=(10, 3.8))
    stanga.plot(range(1, len(cost_antrenare) + 1), cost_antrenare, marker="o", color="#7c3aed")
    stanga.set_xlabel("iterația ALS")
    stanga.set_ylabel("cost (eroare ponderată + regularizare)")
    stanga.set_title("Costul scade la fiecare iterație")
    dreapta.plot(aleasa["iteratie"], aleasa["recall"] * 100, marker="o", color="#2563eb")
    dreapta.axvline(alese["iteratii"], color="#64748b", linestyle="--",
                    label=f"iterații alese = {alese['iteratii']}")
    dreapta.set_xlabel("iterația ALS")
    dreapta.set_ylabel(f"Recall@{top} pe validare (%)")
    dreapta.set_title("Cât de bine generalizează")
    dreapta.legend()
    for ax in (stanga, dreapta):
        ax.grid(alpha=0.22)
    fig.tight_layout()
    fig.savefig(director / "antrenare_factori.png", dpi=180)
    plt.close(fig)
    print(f"\nRezultate salvate în {director}")


def ruleaza_evaluare(filme, ratings, top, vecini, director):
    train, test = imparte_per_utilizator(ratings)
    alpha, curba = alege_alpha(train, filme, top, vecini)
    print("Caut hiperparametrii modelului de factori pe validare...")
    factori, curba_factori = alege_factori(train, filme, top, vecini)
    model = RecomandariFilme(train, filme, vecini, alpha)
    model.antreneaza_factori(**factori)
    tinte, in_afara = tinte_relevante(model, test)
    if not tinte:
        raise SystemExit("Nu există utilizatori eligibili pentru evaluare.")

    print(f"Evaluări de antrenare: {len(train):,}")
    print(f"Evaluări de test: {len(test):,}")
    print(f"Utilizatori evaluați: {len(tinte)}")
    print(f"Filme relevante în catalog / în afara catalogului: "
          f"{sum(map(len, tinte.values()))} / {in_afara}")
    print("\nValidare (Recall@{} pentru fiecare alpha):".format(top))
    for valoare, recall in curba.items():
        print(f"  alpha = {valoare:.1f}: {recall:.2%}")
    print(f"Alpha ales: {alpha}")
    print("Factori latenți aleși pe validare: "
          f"k = {factori['numar_factori']}, λ = {factori['regularizare']:g}, "
          f"iterații = {factori['iteratii']} "
          f"(Recall validare {curba_factori['recall'].max():.2%})")

    rezumate = []
    detalii = []
    for metoda in METODE:
        rezultate, acoperire = evalueaza(model, tinte, top, metoda)
        detalii.append(rezultate)
        rezumate.append({
            "metoda": metoda,
            "recall": rezultate["recall"].mean(),
            "precizie": rezultate["precizie"].mean(),
            "acoperire": acoperire,
        })
    sumar = pd.DataFrame(rezumate)

    print(f"\n{'Metoda':<14}{'Recall@' + str(top):>12}{'Precizie@' + str(top):>14}{'Acoperire':>12}")
    for rand in sumar.itertuples():
        print(f"{rand.metoda:<14}{rand.recall:>12.2%}{rand.precizie:>14.2%}{rand.acoperire:>12.2%}")

    salveaza_rezultate(sumar, pd.concat(detalii), curba, alpha, top, director, curba_factori,
                       {"alpha": alpha, "factori": factori}, model.factori.istoric_cost)


def ruleaza_antrenare(filme, ratings, vecini, cale=FISIER_MODEL):
    """Antrenează modelul final pe toate datele și îl salvează: „memoria” sistemului."""
    hiperparametri = citeste_hiperparametri()["factori"]
    model = RecomandariFilme(ratings, filme, vecini)
    print(f"Antrenez factorii latenți pe {len(ratings):,} ratinguri cu {hiperparametri}")
    model.antreneaza_factori(
        lambda iteratie, factori: print(
            f"  iterația {iteratie:2}: cost {factori.istoric_cost[-1]:.5f}"),
        **hiperparametri,
    )
    model.salveaza_factori(cale)
    print(f"Model salvat în {cale}")


def int_pozitiv(text):
    valoare = int(text)
    if valoare < 1:
        raise argparse.ArgumentTypeError("valoarea trebuie să fie cel puțin 1")
    return valoare


def alpha_valid(text):
    valoare = float(text)
    if not 0 <= valoare <= 1:
        raise argparse.ArgumentTypeError("alpha trebuie să fie între 0 și 1")
    return valoare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mod", nargs="?", choices=["demo", "evaluare", "antrenare"],
                        default="demo")
    parser.add_argument("--user", type=int_pozitiv, help="ID de utilizator pentru demo")
    parser.add_argument("--metoda", choices=METODE, default="factori")
    parser.add_argument("--alpha", type=alpha_valid, default=ALPHA_IMPLICIT)
    parser.add_argument("--top", type=int_pozitiv, default=10)
    parser.add_argument("--vecini", type=int_pozitiv, default=15)
    parser.add_argument("--date", type=Path, default=PROIECT / "data")
    parser.add_argument("--rezultate", type=Path, default=PROIECT / "rezultate")
    args = parser.parse_args()
    if args.mod != "demo" and args.user is not None:
        parser.error("--user se folosește doar în modul demo.")

    try:
        filme, ratings = incarca_date(args.date)
    except FileNotFoundError as eroare:
        parser.exit(1, f"Lipsește fișierul {eroare.filename}. Vezi README.md.\n")
    if ratings.empty:
        parser.exit(1, "Fișierul de ratinguri este gol.\n")

    if args.mod == "evaluare":
        ruleaza_evaluare(filme, ratings, args.top, args.vecini, args.rezultate)
        return
    if args.mod == "antrenare":
        ruleaza_antrenare(filme, ratings, args.vecini)
        return

    model = RecomandariFilme(ratings, filme, args.vecini, args.alpha)
    if args.metoda == "factori" and pregateste_factori(model):
        print(f"Modelul nu era antrenat: l-am antrenat și salvat în {FISIER_MODEL}.")
    utilizatori = [args.user] if args.user is not None else sorted(model.preferate)[:2]
    for user_id in utilizatori:
        afiseaza_recomandari(filme, model, user_id, args.top, args.metoda)


if __name__ == "__main__":
    main()
