"""Exportă datele pentru dashboard-ul web (dashboard/public/data/).

Toată logica vine din recomandari.py și main.py; aici doar se rulează modelul și se scriu
rezultatele în JSON-uri mici. Rulare: python export_dashboard.py
"""

import base64
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from main import (
    PROIECT,
    alege_alpha,
    citeste_hiperparametri,
    evalueaza,
    imparte_per_utilizator,
    incarca_date,
    pregateste_factori,
    tinte_relevante,
)
from recomandari import METODE, PRAG_RATING, RecomandariFilme

DESTINATIE = PROIECT / "dashboard" / "public" / "data"
TOP = 10
CANDIDATI_PE_METODA = 60
PAS_ALPHA = 0.05


def scrie(cale, obiect):
    cale.parent.mkdir(parents=True, exist_ok=True)
    cale.write_text(json.dumps(obiect, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def rotunjit(valori, zecimale=4):
    return [round(float(v), zecimale) for v in valori]


def titlu_si_an(titlu):
    potrivire = re.match(r"^(.*?)\s*\((\d{4})\)\s*$", titlu.strip())
    if potrivire:
        return potrivire.group(1), int(potrivire.group(2))
    return titlu.strip(), None


def exporta_catalog(model, filme):
    genuri_film = (model.genuri.toarray() > 0)
    randuri = []
    for i, film in enumerate(model.filme):
        titlu, an = titlu_si_an(filme.at[film, "title"])
        masca = int(sum(1 << g for g in np.flatnonzero(genuri_film[i])))
        randuri.append([int(film), titlu, an, masca, int(model.voturi[i])])
    return {"genuri": model.nume_genuri.tolist(), "filme": randuri}


def exporta_vecini(model):
    """Top 15 vecini KNN pentru fiecare film (index în catalog + similaritate × 1000)."""
    S = model.similaritati.tocsr()
    vecini, similaritati = [], []
    for i in range(S.shape[0]):
        rand = S.getrow(i)
        ordine = np.argsort(-rand.data)
        vecini.append(rand.indices[ordine].tolist())
        similaritati.append(np.round(rand.data[ordine] * 1000).astype(int).tolist())
    return {"vecini": vecini, "sim": similaritati}


def exporta_factori(model):
    """Vectorii învățați ai filmelor, cuantizați pe 8 biți per coloană (pentru utilizatorul nou)."""
    F = model.factori
    scala = np.abs(F.filme).max(axis=0) / 127
    scala[scala == 0] = 1
    cuantizat = np.clip(np.round(F.filme / scala), -127, 127).astype(np.int8)
    return {
        "k": F.numar_factori,
        "regularizare": F.regularizare,
        "incredere": F.incredere,
        "scala": [float(f"{s:.6g}") for s in scala],
        "vectori": base64.b64encode(cuantizat.tobytes()).decode("ascii"),
        "genuri": rotunjit((F.vectori_genuri / np.linalg.norm(
            F.vectori_genuri, axis=1, keepdims=True)).ravel(), 4),
    }


def candidati(model, user_id, alpha_implicit):
    """Filmele care pot ajunge în top 10 pentru orice metodă și orice alpha (pas 0.05)."""
    knn, genuri = model.componente(user_id)
    factori = model.scoruri(user_id, "factori")
    vazute = {model.index_film[f] for f in model.istoric.get(user_id, set()) if f in model.index_film}
    multime = set()
    for metoda in METODE:
        multime |= {model.index_film[f] for f, _ in model.recomanda(user_id, TOP, metoda)}
    for alpha in np.arange(0, 1 + 1e-9, PAS_ALPHA):
        multime |= {model.index_film[f] for f, _ in model.recomanda(user_id, TOP, "hibrid", alpha)}
    for scor in (knn, genuri, factori):
        ordine = [int(i) for i in np.lexsort((model.filme, -model.voturi, -scor)) if i not in vazute]
        multime |= set(ordine[:CANDIDATI_PE_METODA])
    return sorted(multime), knn, genuri, factori


def exporta_utilizator(model, filme, user_id, alpha_implicit):
    index = model.index_user.get(user_id)
    lista, knn, genuri, factori = candidati(model, user_id, alpha_implicit)
    apreciate = [model.index_film[f] for f in model.preferate.get(user_id, [])]

    motiv = [-1] * len(lista)
    if apreciate:
        contributii = model.similaritati[apreciate][:, lista].toarray()
        for j in range(len(lista)):
            if contributii[:, j].max() > 0:
                motiv[j] = apreciate[int(contributii[:, j].argmax())]

    afinitate = []
    if index is not None:
        valori = model.factori.afinitate_genuri(model.factori.utilizatori[index])
        afinitate = [[model.nume_genuri[g], round(float(valori[g]), 3)]
                     for g in np.argsort(-valori)[:5]]

    return {
        "id": int(user_id),
        "ratinguri": len(model.istoric.get(user_id, ())),
        "apreciate": apreciate,
        "genuriPreferate": model.genuri_preferate(user_id),
        "afinitateInvatata": afinitate,
        "candidati": lista,
        "knn": rotunjit(knn[lista]),
        "genuri": rotunjit(genuri[lista]),
        "factori": rotunjit(factori[lista]),
        "motiv": motiv,
    }


def exporta_evaluare(filme, ratings, hp):
    train, test = imparte_per_utilizator(ratings)
    print("  curba lui alpha pe validare...")
    alpha, curba_alpha = alege_alpha(train, filme, TOP, 15)
    model = RecomandariFilme(train, filme, alpha=alpha)
    print("  antrenez factorii pe train...")
    model.antreneaza_factori(**hp["factori"])
    tinte, in_afara = tinte_relevante(model, test)

    popularitate_rang = np.empty(len(model.filme), dtype=int)
    popularitate_rang[np.lexsort((model.filme, -model.voturi))] = np.arange(len(model.filme))
    prag_top = max(1, int(round(0.01 * len(model.filme))))  # top 1% filme populare

    utilizatori = sorted(tinte)
    tinte = {u: tinte[u] for u in utilizatori}
    metode, recall_per_user = [], {}
    for metoda in METODE:
        rezultate, acoperire = evalueaza(model, tinte, TOP, metoda)
        indecsi = [model.index_film[f] for u in utilizatori for f, _ in model.recomanda(u, TOP, metoda)]
        recall_per_user[metoda] = rotunjit(rezultate["recall"], 4)
        metode.append({
            "metoda": metoda,
            "recall": round(float(rezultate["recall"].mean()), 5),
            "precizie": round(float(rezultate["precizie"].mean()), 5),
            "acoperire": round(acoperire, 5),
            "aprecieriMedii": round(float(model.voturi[indecsi].mean()), 1),
            "procentTop1": round(float((popularitate_rang[indecsi] < prag_top).mean()), 4),
        })

    curba_factori = pd.read_csv(PROIECT / "rezultate" / "alegere_factori.csv")
    return {
        "top": TOP,
        "utilizatoriEvaluati": len(utilizatori),
        "ratinguriTrain": len(train),
        "ratinguriTest": len(test),
        "relevanteInAfara": in_afara,
        "filmeTop1": prag_top,
        "catalogTrain": len(model.catalog),
        "metode": metode,
        "alpha": alpha,
        "curbaAlpha": [[round(a, 2), round(float(r), 5)] for a, r in curba_alpha.items()],
        "factori": hp["factori"],
        "grilaFactori": [[int(r.numar_factori), float(r.regularizare), int(r.iteratie),
                          round(float(r.recall), 5)] for r in curba_factori.itertuples()],
        "costAntrenare": rotunjit(model.factori.istoric_cost, 5),
        "perUtilizator": {
            "userId": [int(u) for u in utilizatori],
            "ratinguriTrain": [len(model.istoric[u]) for u in utilizatori],
            "recall": recall_per_user,
        },
    }


def exporta_statistici(model, filme, ratings):
    pe_user = ratings.groupby("userId").size()
    margini = [20, 30, 50, 75, 100, 150, 250, 500, 1000, 3000]
    histograma = np.histogram(pe_user, bins=margini)[0]
    genuri = filme["genres"].str.get_dummies(sep="|").drop(columns=["(no genres listed)"], errors="ignore")
    notate = ratings.join(genuri, on="movieId")
    apreciate = notate[notate["rating"] >= PRAG_RATING]
    return {
        "ratinguri": len(ratings),
        "utilizatori": int(ratings["userId"].nunique()),
        "filme": len(filme),
        "filmeNotate": int(ratings["movieId"].nunique()),
        "aprecieri": int((ratings["rating"] >= PRAG_RATING).sum()),
        "catalog": len(model.catalog),
        "densitate": round(len(ratings) / (ratings["userId"].nunique() * ratings["movieId"].nunique()), 5),
        "medianaPeUtilizator": float(pe_user.median()),
        "distributieRatinguri": [[float(r), int(n)] for r, n in ratings["rating"].value_counts().sort_index().items()],
        "ratinguriPeUtilizator": [[f"{margini[i]}–{margini[i + 1] - 1}", int(n)] for i, n in enumerate(histograma)],
        "genuri": sorted(([g, int(genuri[g].sum()), int(notate[g].sum()), int(apreciate[g].sum())]
                          for g in genuri.columns), key=lambda r: -r[2]),
    }


def main():
    filme, ratings = incarca_date(PROIECT / "data")
    hp = citeste_hiperparametri()
    if DESTINATIE.exists():
        shutil.rmtree(DESTINATIE)

    print("Model pe toate datele (ca în `python main.py`)...")
    model = RecomandariFilme(ratings, filme, alpha=hp["alpha"])
    pregateste_factori(model)

    scrie(DESTINATIE / "catalog.json", exporta_catalog(model, filme))
    scrie(DESTINATIE / "vecini.json", exporta_vecini(model))
    scrie(DESTINATIE / "factori.json", exporta_factori(model))

    print("Utilizatori...")
    index = []
    for user_id in sorted(model.istoric):
        date = exporta_utilizator(model, filme, user_id, hp["alpha"])
        scrie(DESTINATIE / "utilizatori" / f"{user_id}.json", date)
        index.append([int(user_id), date["ratinguri"], len(date["apreciate"])])
    scrie(DESTINATIE / "utilizatori.json", {"alpha": hp["alpha"], "utilizatori": index})

    print("Statistici...")
    scrie(DESTINATIE / "statistici.json", exporta_statistici(model, filme, ratings))
    print("Evaluare (split, validare, test)...")
    scrie(DESTINATIE / "evaluare.json", exporta_evaluare(filme, ratings, hp))

    print("\nFișiere exportate:")
    total = 0
    for cale in sorted(DESTINATIE.glob("*.json")):
        total += cale.stat().st_size
        print(f"  {cale.name:<20} {cale.stat().st_size / 1024:8.1f} KB")
    per_user = [c.stat().st_size for c in (DESTINATIE / "utilizatori").glob("*.json")]
    total += sum(per_user)
    print(f"  utilizatori/*.json   {len(per_user)} fișiere, în medie {np.mean(per_user) / 1024:.1f} KB "
          f"(max {max(per_user) / 1024:.1f} KB)")
    print(f"  total                {total / 1024 / 1024:8.2f} MB")


if __name__ == "__main__":
    main()
