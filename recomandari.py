from collections import defaultdict

from scipy.sparse import csr_matrix
from sklearn import config_context
from sklearn.neighbors import NearestNeighbors


PRAG_RATING = 4.0


class RecomandariFilme:
    def __init__(self, ratings, numar_vecini=15):
        self.istoric = ratings.groupby("userId")["movieId"].agg(set).to_dict()
        aprecieri = ratings.loc[
            ratings["rating"] >= PRAG_RATING, ["userId", "movieId"]
        ].drop_duplicates()
        self.preferate = (
            aprecieri.groupby("userId")["movieId"].agg(list).to_dict()
        )

        popularitate = (
            aprecieri.groupby("movieId")
            .size()
            .rename("voturi")
            .reset_index()
            .sort_values(["voturi", "movieId"], ascending=[False, True])
        )
        self.populare = popularitate["movieId"].tolist()
        self.catalog = set(self.populare)
        self.vecini = self._construieste_vecini(aprecieri, numar_vecini)

    def _construieste_vecini(self, aprecieri, numar_vecini):
        filme = sorted(self.catalog)
        if len(filme) < 2:
            return {}

        index_film = {film: index for index, film in enumerate(filme)}
        utilizatori = sorted(self.istoric)
        index_user = {user: index for index, user in enumerate(utilizatori)}
        randuri = aprecieri["movieId"].map(index_film).to_numpy()
        coloane = aprecieri["userId"].map(index_user).to_numpy()
        matrice = csr_matrix(
            ([1.0] * len(randuri), (randuri, coloane)),
            shape=(len(filme), len(utilizatori)),
        )

        model = NearestNeighbors(
            n_neighbors=min(numar_vecini, len(filme) - 1),
            metric="cosine",
            algorithm="brute",
        )
        model.fit(matrice)
        # Interogarea fără X exclude chiar filmul pentru care se caută vecini.
        with config_context(working_memory=32):
            distante, pozitii = model.kneighbors()

        return {
            film: [
                (filme[pozitie], 1 - distanta)
                for pozitie, distanta in zip(pozitii[index], distante[index])
                if distanta < 1
            ]
            for index, film in enumerate(filme)
        }

    def recomanda_populare(self, user_id, top):
        evaluate = self.istoric.get(user_id, set())
        return [film for film in self.populare if film not in evaluate][:top]

    def recomanda_knn(self, user_id, top):
        evaluate = self.istoric.get(user_id, set())
        scoruri = defaultdict(float)
        for preferat in self.preferate.get(user_id, []):
            for film, similaritate in self.vecini.get(preferat, []):
                if film not in evaluate:
                    scoruri[film] += similaritate

        ordonate = sorted(scoruri, key=lambda film: (-scoruri[film], film))
        recomandari = [(film, scoruri[film]) for film in ordonate[:top]]
        if len(recomandari) < top:
            completare = [
                (film, None)
                for film in self.recomanda_populare(user_id, top)
                if film not in scoruri
            ]
            recomandari.extend(completare[: top - len(recomandari)])
        return recomandari
