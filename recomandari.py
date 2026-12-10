import numpy as np
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize

from factori import PRAG_RATING, ModelFactori


ALPHA_IMPLICIT = 0.8
METODE = ("popularitate", "knn", "genuri", "hibrid", "factori")


def _la_unu(scoruri):
    maxim = scoruri.max()
    return scoruri / maxim if maxim > 0 else scoruri


class RecomandariFilme:
    def __init__(self, ratings, filme, numar_vecini=15, alpha=ALPHA_IMPLICIT):
        self.alpha = alpha
        self.istoric = ratings.groupby("userId")["movieId"].agg(set).to_dict()

        aprecieri = ratings.loc[
            ratings["rating"] >= PRAG_RATING, ["userId", "movieId"]
        ].drop_duplicates()
        self.preferate = aprecieri.groupby("userId")["movieId"].agg(list).to_dict()

        voturi = aprecieri.groupby("movieId").size()
        self.filme = voturi.index.to_numpy()
        self.voturi = voturi.to_numpy()
        self.catalog = set(self.filme.tolist())
        self.index_film = {film: i for i, film in enumerate(self.filme)}
        self.populare = self.filme[np.lexsort((self.filme, -self.voturi))].tolist()

        utilizatori = np.sort(aprecieri["userId"].unique())
        self.index_user = {user: i for i, user in enumerate(utilizatori)}
        self.matrice = csr_matrix(
            (
                np.ones(len(aprecieri)),
                (
                    aprecieri["userId"].map(self.index_user).to_numpy(),
                    aprecieri["movieId"].map(self.index_film).to_numpy(),
                ),
            ),
            shape=(len(utilizatori), len(self.filme)),
        )

        notate = ratings[
            ratings["userId"].isin(self.index_user) & ratings["movieId"].isin(self.index_film)
        ]
        self.ratinguri = csr_matrix(
            (
                notate["rating"].to_numpy(dtype=float),
                (
                    notate["userId"].map(self.index_user).to_numpy(),
                    notate["movieId"].map(self.index_film).to_numpy(),
                ),
            ),
            shape=self.matrice.shape,
        )

        self.similaritati = self._similaritati_knn(numar_vecini)
        self.genuri = self._matrice_genuri(filme)
        self.factori = None

    def _similaritati_knn(self, numar_vecini):
        n = len(self.filme)
        if n < 2:
            return csr_matrix((n, n))

        k = min(numar_vecini, n - 1)
        model = NearestNeighbors(n_neighbors=k, metric="cosine", algorithm="brute")
        model.fit(self.matrice.T.tocsr())
        distante, vecini = model.kneighbors()

        similaritati = np.clip(1 - distante, 0, None)
        randuri = np.repeat(np.arange(n), k)
        matrice = csr_matrix(
            (similaritati.ravel(), (randuri, vecini.ravel())), shape=(n, n)
        )
        matrice.eliminate_zeros()
        return matrice

    def _matrice_genuri(self, filme):
        genuri = (
            filme["genres"].reindex(self.filme).fillna("").str.get_dummies(sep="|")
        )
        genuri = genuri.drop(columns=["(no genres listed)", ""], errors="ignore")
        self.nume_genuri = genuri.columns.to_numpy()
        return normalize(csr_matrix(genuri.to_numpy(dtype=float)))

    def antreneaza_factori(self, la_fiecare_iteratie=None, **hiperparametri):
        """Antrenează modelul de factori latenți pe ratingurile din catalog."""
        self.factori = ModelFactori(**hiperparametri)
        self.factori.antreneaza(
            self.ratinguri.toarray(), self.genuri.toarray() > 0, la_fiecare_iteratie)
        return self.factori

    def salveaza_factori(self, cale):
        utilizatori = sorted(self.index_user, key=self.index_user.get)
        self.factori.salveaza(cale, utilizatori, self.filme, self.nume_genuri)

    def incarca_factori(self, cale):
        """Încarcă parametrii învățați. Refuză un model antrenat pe alte date."""
        model, (utilizatori, filme, genuri) = ModelFactori.incarca(cale)
        asteptat = sorted(self.index_user, key=self.index_user.get)
        if (not np.array_equal(utilizatori, asteptat) or not np.array_equal(filme, self.filme)
                or not np.array_equal(genuri, self.nume_genuri)):
            raise ValueError("Modelul salvat a fost antrenat pe alte date.")
        self.factori = model
        return model

    def componente(self, user_id):
        n = len(self.filme)
        index = self.index_user.get(user_id)
        if index is None:
            return np.zeros(n), np.zeros(n)

        aprecieri = self.matrice[index]
        knn = (aprecieri @ self.similaritati).toarray().ravel()
        profil = normalize(aprecieri @ self.genuri)
        genuri = (self.genuri @ profil.T).toarray().ravel()
        return _la_unu(knn), _la_unu(genuri)

    def genuri_preferate(self, user_id, numar=3):
        index = self.index_user.get(user_id)
        if index is None:
            return []
        frecvente = (self.matrice[index] @ self.genuri).toarray().ravel()
        ordine = np.argsort(-frecvente)[:numar]
        return [self.nume_genuri[i] for i in ordine if frecvente[i] > 0]

    def scoruri(self, user_id, metoda, alpha=None):
        if metoda not in METODE:
            raise ValueError(f"Metodă necunoscută: {metoda}")
        if metoda == "popularitate":
            return np.zeros(len(self.filme))
        if metoda == "factori":
            if self.factori is None:
                raise RuntimeError("Modelul de factori nu este antrenat (antreneaza_factori).")
            index = self.index_user.get(user_id)
            if index is None:
                return np.zeros(len(self.filme))
            return self.factori.prezice(index)

        knn, genuri = self.componente(user_id)
        if metoda == "knn":
            return knn
        if metoda == "genuri":
            return genuri
        alpha = self.alpha if alpha is None else alpha
        return alpha * knn + (1 - alpha) * genuri

    def recomanda(self, user_id, top, metoda="hibrid", alpha=None):
        scor = self.scoruri(user_id, metoda, alpha)
        ordine = np.lexsort((self.filme, -self.voturi, -scor))
        evaluate = self.istoric.get(user_id, set())

        recomandari = []
        for index in ordine:
            film = int(self.filme[index])
            if film in evaluate:
                continue
            recomandari.append((film, float(scor[index])))
            if len(recomandari) == top:
                break
        return recomandari
