// Calculele din browser. Reproduc exact regulile din recomandari.py:
// scor descrescător, apoi popularitate descrescătoare, apoi movieId crescător.

import type { Catalog, FactoriBrut, Metoda, Utilizator, Vecini } from "./date";

export interface Recomandare {
  film: number; // index în catalog
  scor: number;
  knn: number;
  genuri: number;
  factori: number;
  motiv: number; // index al filmului apreciat care a contribuit cel mai mult la scorul KNN, -1 dacă nu există
}

function compara(catalog: Catalog) {
  return (a: { film: number; scor: number }, b: { film: number; scor: number }) => {
    if (b.scor !== a.scor) return b.scor - a.scor;
    const fa = catalog.filme[a.film];
    const fb = catalog.filme[b.film];
    if (fb.aprecieri !== fa.aprecieri) return fb.aprecieri - fa.aprecieri;
    return fa.id - fb.id;
  };
}

function scorMetoda(metoda: Metoda, knn: number, genuri: number, factori: number, alpha: number) {
  switch (metoda) {
    case "popularitate":
      return 0;
    case "knn":
      return knn;
    case "genuri":
      return genuri;
    case "hibrid":
      return alpha * knn + (1 - alpha) * genuri;
    case "factori":
      return factori;
  }
}

export function recomandaUtilizator(
  catalog: Catalog,
  u: Utilizator,
  metoda: Metoda,
  alpha: number,
  top = 10,
): Recomandare[] {
  const lista = u.candidati.map((film, j) => ({
    film,
    knn: u.knn[j],
    genuri: u.genuri[j],
    factori: u.factori[j],
    motiv: u.motiv[j],
    scor: scorMetoda(metoda, u.knn[j], u.genuri[j], u.factori[j], alpha),
  }));
  return lista.sort(compara(catalog)).slice(0, top);
}

// ---------- utilizator nou: KNN + genuri ----------

function laUnu(valori: Float64Array) {
  let maxim = 0;
  for (const v of valori) if (v > maxim) maxim = v;
  if (maxim > 0) for (let i = 0; i < valori.length; i++) valori[i] /= maxim;
  return valori;
}

function vectorGen(masca: number, nGenuri: number) {
  const v = new Float64Array(nGenuri);
  let numar = 0;
  for (let g = 0; g < nGenuri; g++) if (masca & (1 << g)) numar++;
  if (numar) for (let g = 0; g < nGenuri; g++) if (masca & (1 << g)) v[g] = 1 / Math.sqrt(numar);
  return v;
}

export function profilGenuri(catalog: Catalog, alese: number[]) {
  const n = catalog.genuri.length;
  const profil = new Float64Array(n);
  for (const i of alese) {
    const v = vectorGen(catalog.filme[i].masca, n);
    for (let g = 0; g < n; g++) profil[g] += v[g];
  }
  return profil;
}

export function genuriPreferate(catalog: Catalog, alese: number[], numar = 3) {
  const profil = profilGenuri(catalog, alese);
  return [...profil.keys()]
    .sort((a, b) => profil[b] - profil[a])
    .filter((g) => profil[g] > 0)
    .slice(0, numar)
    .map((g) => catalog.genuri[g]);
}

export function componenteNou(catalog: Catalog, vecini: Vecini, alese: number[]) {
  const n = catalog.filme.length;
  const nGenuri = catalog.genuri.length;
  const knn = new Float64Array(n);
  const motiv = new Int32Array(n).fill(-1);
  const contributieMaxima = new Float64Array(n);
  for (const i of alese) {
    vecini.vecini[i].forEach((j, p) => {
      const s = vecini.sim[i][p] / 1000;
      knn[j] += s;
      if (s > contributieMaxima[j]) {
        contributieMaxima[j] = s;
        motiv[j] = i;
      }
    });
  }
  const profil = profilGenuri(catalog, alese);
  const norma = Math.hypot(...profil);
  const genuri = new Float64Array(n);
  if (norma > 0) {
    for (let j = 0; j < n; j++) {
      const v = vectorGen(catalog.filme[j].masca, nGenuri);
      let s = 0;
      for (let g = 0; g < nGenuri; g++) s += (v[g] * profil[g]) / norma;
      genuri[j] = s;
    }
  }
  return { knn: laUnu(knn), genuri: laUnu(genuri), motiv };
}

export function clasamentComplet(
  catalog: Catalog,
  scor: ArrayLike<number>,
  exclus: Set<number>,
  top = 10,
) {
  const lista: { film: number; scor: number }[] = [];
  for (let i = 0; i < catalog.filme.length; i++) if (!exclus.has(i)) lista.push({ film: i, scor: scor[i] });
  return lista.sort(compara(catalog)).slice(0, top);
}

// ---------- utilizator nou: modelul care învață (un pas ALS) ----------

export interface Factori {
  k: number;
  n: number;
  regularizare: number;
  incredere: number;
  Y: Float64Array; // filme × k
  YtY: Float64Array; // k × k
  genuri: Float64Array; // genuri × k, normalizați
}

export function pregatesteFactori(brut: FactoriBrut, nFilme: number): Factori {
  const { k } = brut;
  const octeti = Uint8Array.from(atob(brut.vectori), (c) => c.charCodeAt(0));
  const valori = new Int8Array(octeti.buffer);
  const Y = new Float64Array(nFilme * k);
  for (let i = 0; i < nFilme; i++)
    for (let d = 0; d < k; d++) Y[i * k + d] = valori[i * k + d] * brut.scala[d];
  const YtY = new Float64Array(k * k);
  for (let i = 0; i < nFilme; i++) {
    const baza = i * k;
    for (let a = 0; a < k; a++) {
      const ya = Y[baza + a];
      if (ya === 0) continue;
      for (let b = a; b < k; b++) YtY[a * k + b] += ya * Y[baza + b];
    }
  }
  for (let a = 0; a < k; a++) for (let b = 0; b < a; b++) YtY[a * k + b] = YtY[b * k + a];
  return {
    k,
    n: nFilme,
    regularizare: brut.regularizare,
    incredere: brut.incredere,
    Y,
    YtY,
    genuri: Float64Array.from(brut.genuri),
  };
}

function rezolva(A: Float64Array, b: Float64Array, n: number) {
  // eliminare Gauss cu pivotare parțială (A este simetrică și pozitiv definită)
  const M = Float64Array.from(A);
  const x = Float64Array.from(b);
  for (let c = 0; c < n; c++) {
    let pivot = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r * n + c]) > Math.abs(M[pivot * n + c])) pivot = r;
    if (pivot !== c) {
      for (let j = 0; j < n; j++) [M[c * n + j], M[pivot * n + j]] = [M[pivot * n + j], M[c * n + j]];
      [x[c], x[pivot]] = [x[pivot], x[c]];
    }
    for (let r = c + 1; r < n; r++) {
      const f = M[r * n + c] / M[c * n + c];
      if (f === 0) continue;
      for (let j = c; j < n; j++) M[r * n + j] -= f * M[c * n + j];
      x[r] -= f * x[c];
    }
  }
  for (let r = n - 1; r >= 0; r--) {
    let s = x[r];
    for (let j = r + 1; j < n; j++) s -= M[r * n + j] * x[j];
    x[r] = s / M[r * n + r];
  }
  return x;
}

/** Vectorul utilizatorului nou, cu vectorii filmelor ținuți fixi (factori.py: vector_utilizator_nou).
 *  Filmele alese sunt tratate ca note de 5★: încredere c = 1 + incredere · (5 − 3). */
export function vectorUtilizatorNou(f: Factori, alese: number[]) {
  const { k } = f;
  const c = 1 + f.incredere * 2;
  const A = Float64Array.from(f.YtY);
  for (let d = 0; d < k; d++) A[d * k + d] += f.regularizare;
  const b = new Float64Array(k);
  for (const i of alese) {
    const y = f.Y.subarray(i * k, (i + 1) * k);
    for (let a = 0; a < k; a++) {
      b[a] += c * y[a];
      for (let d = 0; d < k; d++) A[a * k + d] += (c - 1) * y[a] * y[d];
    }
  }
  return rezolva(A, b, k);
}

export function scoruriFactori(f: Factori, x: Float64Array) {
  const scor = new Float64Array(f.n);
  for (let i = 0; i < f.n; i++) {
    let s = 0;
    for (let d = 0; d < f.k; d++) s += f.Y[i * f.k + d] * x[d];
    scor[i] = s;
  }
  return scor;
}

export function afinitateGenuri(f: Factori, x: Float64Array, numeGenuri: string[], numar = 3) {
  const norma = Math.hypot(...x);
  const valori = numeGenuri.map((nume, g) => {
    let s = 0;
    for (let d = 0; d < f.k; d++) s += f.genuri[g * f.k + d] * x[d];
    return [nume, norma > 0 ? s / norma : 0] as [string, number];
  });
  return valori.sort((a, b) => b[1] - a[1]).slice(0, numar);
}
