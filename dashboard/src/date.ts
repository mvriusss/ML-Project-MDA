// Încărcarea datelor exportate de export_dashboard.py (dashboard/public/data/).

export type Metoda = "popularitate" | "knn" | "genuri" | "hibrid" | "factori";

export const METODE: Metoda[] = ["popularitate", "knn", "genuri", "hibrid", "factori"];
export const METODA_PRINCIPALA: Metoda = "factori";

export const NUME_METODA: Record<Metoda, string> = {
  popularitate: "Popularitate",
  knn: "KNN",
  genuri: "Genuri",
  hibrid: "Hibrid",
  factori: "Factori latenți",
};

export const DESCRIERE_METODA: Record<Metoda, string> = {
  popularitate: "Filmele cu cele mai multe aprecieri (referință).",
  knn: "Filme apreciate de aceiași oameni ca filmele tale (collaborative filtering).",
  genuri: "Filme cu genuri asemănătoare celor pe care le apreciezi (content-based).",
  hibrid: "α · KNN + (1 − α) · genuri.",
  factori: "Model care învață stiluri latente din aprecieri, note și genuri (ALS).",
};

// Paleta categorială validată, în ordine fixă; culoarea urmează metoda, nu rangul.
export const CULOARE_METODA: Record<Metoda, string> = {
  factori: "#257de0",
  knn: "#f47230",
  hibrid: "#00b894",
  popularitate: "#f2a600",
  genuri: "#ee7fac",
};

export interface Film {
  index: number;
  id: number;
  titlu: string;
  an: number | null;
  genuri: string[];
  masca: number;
  aprecieri: number;
}

export interface Catalog {
  genuri: string[];
  filme: Film[];
}

export interface Utilizator {
  id: number;
  ratinguri: number;
  apreciate: number[];
  genuriPreferate: string[];
  afinitateInvatata: [string, number][];
  candidati: number[];
  knn: number[];
  genuri: number[];
  factori: number[];
  motiv: number[];
}

export interface IndexUtilizatori {
  alpha: number;
  utilizatori: [number, number, number][]; // id, ratinguri, aprecieri
}

export interface Vecini {
  vecini: number[][];
  sim: number[][]; // × 1000
}

export interface FactoriBrut {
  k: number;
  regularizare: number;
  incredere: number;
  scala: number[];
  vectori: string; // int8, base64, filme × k
  genuri: number[]; // vectorii genurilor, normalizați, genuri × k
}

export interface RezultatMetoda {
  metoda: Metoda;
  recall: number;
  precizie: number;
  acoperire: number;
  aprecieriMedii: number;
  procentTop1: number;
}

export interface Evaluare {
  top: number;
  utilizatoriEvaluati: number;
  ratinguriTrain: number;
  ratinguriTest: number;
  relevanteInAfara: number;
  filmeTop1: number;
  catalogTrain: number;
  metode: RezultatMetoda[];
  alpha: number;
  curbaAlpha: [number, number][];
  factori: { numar_factori: number; regularizare: number; iteratii: number; incredere: number; pondere_genuri: number };
  grilaFactori: [number, number, number, number][]; // k, λ, iterație, recall
  costAntrenare: number[];
  perUtilizator: { userId: number[]; ratinguriTrain: number[]; recall: Record<Metoda, number[]> };
}

export interface Statistici {
  ratinguri: number;
  utilizatori: number;
  filme: number;
  filmeNotate: number;
  aprecieri: number;
  catalog: number;
  densitate: number;
  medianaPeUtilizator: number;
  distributieRatinguri: [number, number][];
  ratinguriPeUtilizator: [string, number][];
  genuri: [string, number, number, number][]; // gen, filme, ratinguri, aprecieri
}

const cache = new Map<string, Promise<unknown>>();

export function incarca<T>(cale: string): Promise<T> {
  if (!cache.has(cale)) {
    cache.set(
      cale,
      fetch(`${import.meta.env.BASE_URL}data/${cale}`).then((r) => {
        if (!r.ok) throw new Error(`Nu am putut încărca ${cale} (${r.status})`);
        return r.json();
      }),
    );
  }
  return cache.get(cale) as Promise<T>;
}

let catalogPromis: Promise<Catalog> | null = null;

export function incarcaCatalog(): Promise<Catalog> {
  catalogPromis ??= incarca<{ genuri: string[]; filme: [number, string, number | null, number, number][] }>(
    "catalog.json",
  ).then(({ genuri, filme }) => ({
    genuri,
    filme: filme.map(([id, titlu, an, masca, aprecieri], index) => ({
      index,
      id,
      titlu,
      an,
      masca,
      aprecieri,
      genuri: genuri.filter((_, g) => masca & (1 << g)),
    })),
  }));
  return catalogPromis;
}
