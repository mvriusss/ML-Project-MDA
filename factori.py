"""Modelul care învață: factorizare de matrice pentru feedback implicit, antrenată cu ALS.

Fiecare utilizator u și fiecare film f primesc câte un vector de k numere („factori latenți”,
adică stiluri descoperite automat din date). Preferința prezisă este produsul lor scalar:

    p̂(u, f) = x_u · y_f

Parametrii se învață minimizând eroarea ponderată pe TOATĂ matricea utilizator × film:

    Σ c(u, f) · (p(u, f) − x_u · y_f)²  +  λ · (Σ |x_u|² + Σ |y_f|²)

- p(u, f) = 1 dacă utilizatorul a apreciat filmul (rating ≥ 4), altfel 0;
- c(u, f) = încrederea: 1 pentru filmele nenotate, 1 + incredere · (rating − 3) pentru aprecieri
  (un 5★ cântărește mai mult decât un 4★);
- genurile intră ca „pseudo-utilizatori”: fiecare gen „apreciază” toate filmele lui, deci filmele
  din același gen sunt trase spre vectori apropiați, iar fiecare gen primește și el un vector.

Optimizarea este ALS (Alternating Least Squares): cu filmele fixate, vectorul fiecărui
utilizator are soluție exactă (o regresie ridge); apoi invers. Fiecare iterație scade costul.
Referință: Hu, Koren, Volinsky, „Collaborative Filtering for Implicit Feedback Datasets”, 2008.
"""

import json

import numpy as np


PRAG_RATING = 4.0  # rating de la care un film este considerat „apreciat”


def _rezolva(fixati, tinte, incredere, regularizare):
    """Pentru fiecare rând r: min Σ_j c[r,j]·(p[r,j] − x·F_j)² + λ·|x|². Celulele cu c = 1 sunt
    tratate în bloc prin FᵀF, ca să nu parcurgem toată matricea pentru fiecare rând."""
    k = fixati.shape[1]
    baza = fixati.T @ fixati + regularizare * np.eye(k)
    rezultat = np.empty((tinte.shape[0], k))
    for r in range(tinte.shape[0]):
        coloane = np.flatnonzero(incredere[r] != 1)
        F = fixati[coloane]
        c = incredere[r, coloane]
        A = baza + (F.T * (c - 1)) @ F
        b = F.T @ (c * tinte[r, coloane])
        rezultat[r] = np.linalg.solve(A, b)
    return rezultat


class ModelFactori:
    def __init__(self, numar_factori=64, regularizare=50.0, incredere=10.0,
                 pondere_genuri=1.0, iteratii=10, seed=0, foloseste_stele=True):
        self.numar_factori = int(numar_factori)
        self.regularizare = float(regularizare)
        self.incredere = float(incredere)
        self.pondere_genuri = float(pondere_genuri)
        self.iteratii = int(iteratii)
        self.seed = int(seed)
        self.foloseste_stele = bool(foloseste_stele)
        self.istoric_cost = []

    @property
    def hiperparametri(self):
        return {
            "numar_factori": self.numar_factori,
            "regularizare": self.regularizare,
            "incredere": self.incredere,
            "pondere_genuri": self.pondere_genuri,
            "iteratii": self.iteratii,
            "seed": self.seed,
            "foloseste_stele": self.foloseste_stele,
        }

    def tinte_si_incredere(self, ratinguri):
        """ratinguri: matrice (rânduri × filme), 0 = nenotat. Întoarce p și c."""
        apreciat = ratinguri >= PRAG_RATING
        tinte = apreciat.astype(float)
        incredere = np.ones_like(ratinguri, dtype=float)
        if self.foloseste_stele:
            incredere[apreciat] = 1 + self.incredere * (ratinguri[apreciat] - 3.0)
        else:  # varianta de comparație: toate aprecierile cântăresc la fel (media 4★ / 5★)
            incredere[apreciat] = 1 + 1.5 * self.incredere
        return tinte, incredere

    def antreneaza(self, ratinguri, genuri, la_fiecare_iteratie=None):
        """ratinguri: utilizatori × filme (0 = nenotat); genuri: filme × genuri (0/1)."""
        tinte, incredere = self.tinte_si_incredere(ratinguri)
        n_utilizatori = ratinguri.shape[0]
        if self.pondere_genuri > 0:
            genuri = (np.asarray(genuri) > 0).astype(float).T
            tinte = np.vstack([tinte, genuri])
            incredere = np.vstack([incredere, 1 + self.pondere_genuri * genuri])

        rng = np.random.default_rng(self.seed)
        randuri = rng.normal(0, 0.01, (tinte.shape[0], self.numar_factori))
        filme = rng.normal(0, 0.01, (tinte.shape[1], self.numar_factori))
        self.istoric_cost = []
        for iteratie in range(1, self.iteratii + 1):
            randuri = _rezolva(filme, tinte, incredere, self.regularizare)
            filme = _rezolva(randuri, tinte.T, incredere.T, self.regularizare)
            self.utilizatori = randuri[:n_utilizatori]
            self.vectori_genuri = randuri[n_utilizatori:]
            self.filme = filme
            self.istoric_cost.append(self._cost(tinte, incredere, randuri, filme))
            if la_fiecare_iteratie is not None:
                la_fiecare_iteratie(iteratie, self)
        return self

    def _cost(self, tinte, incredere, randuri, filme):
        eroare = (incredere * (tinte - randuri @ filme.T) ** 2).sum()
        penalizare = self.regularizare * ((randuri ** 2).sum() + (filme ** 2).sum())
        return float((eroare + penalizare) / tinte.size)

    def prezice(self, index_utilizator):
        """Preferința prezisă pentru toate filmele din catalog."""
        return self.filme @ self.utilizatori[index_utilizator]

    def vector_utilizator_nou(self, ratinguri):
        """Învață vectorul unui utilizator care nu a fost la antrenare, din ratingurile lui
        (vector pe filme, 0 = nenotat), cu vectorii filmelor ținuți fixi: un singur pas ALS."""
        tinte, incredere = self.tinte_si_incredere(np.asarray(ratinguri, dtype=float)[None, :])
        return _rezolva(self.filme, tinte, incredere, self.regularizare)[0]

    def afinitate_genuri(self, vector):
        """Similaritatea cosinus dintre gustul utilizatorului și vectorul învățat al fiecărui gen."""
        norme = np.linalg.norm(self.vectori_genuri, axis=1) * np.linalg.norm(vector)
        return self.vectori_genuri @ vector / np.where(norme > 0, norme, 1)

    def salveaza(self, cale, id_utilizatori, id_filme, nume_genuri):
        cale.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cale,
            utilizatori=self.utilizatori.astype(np.float32),
            filme=self.filme.astype(np.float32),
            vectori_genuri=self.vectori_genuri.astype(np.float32),
            id_utilizatori=np.asarray(id_utilizatori, dtype=np.int64),
            id_filme=np.asarray(id_filme, dtype=np.int64),
            nume_genuri=np.asarray(nume_genuri, dtype=str),
            istoric_cost=np.asarray(self.istoric_cost),
            hiperparametri=json.dumps(self.hiperparametri),
        )

    @classmethod
    def incarca(cls, cale):
        with np.load(cale, allow_pickle=False) as fisier:
            model = cls(**json.loads(str(fisier["hiperparametri"])))
            model.utilizatori = fisier["utilizatori"].astype(float)
            model.filme = fisier["filme"].astype(float)
            model.vectori_genuri = fisier["vectori_genuri"].astype(float)
            model.istoric_cost = fisier["istoric_cost"].tolist()
            identitate = (fisier["id_utilizatori"], fisier["id_filme"], fisier["nume_genuri"])
        return model, identitate
