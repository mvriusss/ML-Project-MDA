# ML-Project-MDA: sistem de recomandare de filme care învață gusturile utilizatorilor

Proiect pentru cursul de Machine Learning (tema 4: recomandări de filme).
Pentru un utilizator, sistemul recomandă 10 filme pe care nu le-a văzut. Proiectul compară cinci metode, de la o referință simplă la un model care **învață** din date:

| | Metodă | Ce folosește | Învață parametri? |
|---|---|---|---|
| 1 | Popularitate | numărul de aprecieri al fiecărui film | nu (referință) |
| 2 | Genuri (content-based) | genurile filmelor apreciate | nu |
| 3 | KNN item-based (collaborative filtering) | „cine a apreciat X a apreciat și Y” | nu, memorează vecinii |
| 4 | Hibrid KNN + genuri | combinația celor două, cu ponderea α | doar α |
| 5 | **Factori latenți (ALS)** | aprecieri + intensitatea ratingului + genuri | **da, ~890.000 de parametri** |

Datele provin din [MovieLens Latest Small](https://grouplens.org/datasets/movielens/): 100.836 de ratinguri, 610 utilizatori și 9.742 de filme.

**Prezentarea** (fără cod, cu grafice și exemple): [`prezentare.html`](prezentare.html), generată din [`prezentare.ipynb`](prezentare.ipynb).

**Dashboard live:** https://ml-project-mda-dashboard.vercel.app (vezi secțiunea [Dashboard](#dashboard)).

## Structura

```
ML-Project-MDA/
├── data/
│   ├── movies.csv              # movieId, title, genres
│   └── ratings.csv             # userId, movieId, rating, timestamp
├── factori.py                  # modelul care învață (factorizare de matrice, ALS)
├── recomandari.py              # clasa RecomandariFilme: cele 5 metode + ranking
├── main.py                     # demo, antrenare, evaluare
├── model/model_factori.npz     # parametrii învățați (generat de `python main.py antrenare`)
├── rezultate/                  # tabele, grafice și hiperparametri (generate de `python main.py evaluare`)
├── export_dashboard.py         # exportă datele pentru dashboard în dashboard/public/data/
├── dashboard/                  # dashboard web (Vite + React + TypeScript + Recharts)
├── prezentare.ipynb            # notebook-ul de prezentare
├── prezentare.html             # aceeași prezentare, fără cod
├── requirements.txt
└── README.md
```

## Instalare și rulare

```bash
pip install -r requirements.txt

python main.py evaluare                 # alege hiperparametrii pe validare, evaluează pe test, salvează rezultate/
python main.py antrenare                # antrenează modelul final pe toate datele și îl salvează în model/
python main.py --user 1                 # recomandări pentru utilizatorul 1 (modelul care învață)
python main.py --user 1 --metoda knn    # metode: popularitate, knn, genuri, hibrid, factori
```

Alte opțiuni: `--top` (câte filme, implicit 10), `--vecini` (k pentru KNN, implicit 15) și `--alpha` (ponderea KNN în hibrid, implicit 0.8).

Prezentarea se regenerează cu:

```bash
jupyter nbconvert --to notebook --execute --inplace prezentare.ipynb
jupyter nbconvert --to html --no-input prezentare.ipynb
```

## Cum funcționează

**Aprecieri.** Un rating de cel puțin 4 stele este considerat „apreciere”.

**1. Popularitate (baseline).** Recomandă filmele cu cele mai multe aprecieri, pe care utilizatorul nu le-a văzut.

**2. Genuri (content-based).** Fiecare film este un vector one-hot de genuri. Profilul utilizatorului este suma vectorilor filmelor apreciate. Scorul unui film este similaritatea cosinus dintre film și profil.

**3. KNN item-based.** Fiecare film este reprezentat prin vectorul utilizatorilor care l-au apreciat. Pentru fiecare film se rețin cei mai apropiați 15 vecini (similaritate cosinus). Scorul unui candidat este suma similarităților lui cu filmele apreciate de utilizator.

**4. Hibrid.** `scor = α · scor_KNN + (1 − α) · scor_genuri`, cu ambele scoruri aduse pe [0, 1].

**5. Factori latenți: modelul care învață** ([`factori.py`](factori.py)). Fiecare utilizator *u* și fiecare film *f* primesc câte un vector de *k* numere: „stilurile” descoperite automat din date. Preferința prezisă este produsul lor scalar, `p̂(u, f) = x_u · y_f`. Vectorii se învață minimizând eroarea ponderată pe **toată** matricea utilizator × film:

```
Σ c(u,f) · (p(u,f) − x_u · y_f)²  +  λ · (Σ|x_u|² + Σ|y_f|²)
```

- `p(u,f) = 1` dacă utilizatorul a apreciat filmul, altfel 0;
- `c(u,f)` este încrederea: 1 pentru filmele nenotate și `1 + 10 · (rating − 3)` pentru aprecieri, deci un 5★ cântărește dublu față de un 4★;
- **genurile** intră ca „pseudo-utilizatori” care apreciază toate filmele genului; astfel modelul învață și un vector pentru fiecare gen, din care se explică ce stiluri îi plac fiecărui om;
- optimizarea este **ALS** (Alternating Least Squares): cu filmele fixate, vectorul fiecărui utilizator are soluție exactă (regresie ridge); apoi invers. Costul scade la fiecare iterație (Hu, Koren și Volinsky, 2008);
- parametrii învățați se salvează în `model/model_factori.npz` (3.2 MB). Demo-ul îl încarcă și nu reantrenează nimic;
- un **utilizator nou** primește vectorul lui dintr-un singur pas ALS, pe baza celor câteva ratinguri date, în câteva milisecunde (vezi secțiunea 9 din prezentare).

La toate metodele, filmele deja notate se exclud. La egalitate de scor (inclusiv pentru utilizatorii fără aprecieri) decide popularitatea.

## Evaluare

- **Împărțire per utilizator, cronologic:** pentru fiecare utilizator, primele 80% din ratinguri intră în antrenare și ultimele 20% în test. Modelul trebuie să prezică ce va aprecia utilizatorul în viitor.
- **Hiperparametrii se aleg pe validare:** antrenarea se împarte din nou 80/20. Pe validare se aleg α pentru hibrid (0.0–1.0) și, pentru factori, numărul de stiluri *k* ∈ {32, 64, 128}, regularizarea λ ∈ {25, 50, 100} și numărul de iterații (1–12). Setul de test se folosește o singură dată.
- **Metrici:** Recall@10 (ce proporție din filmele apreciate în test apar în top 10), Precizie@10 (câte din cele 10 recomandări sunt nimerite) și Acoperire (ce proporție din catalog ajunge recomandată cuiva).

### Rezultate (588 de utilizatori evaluați)

| Metoda | Recall@10 | Precizie@10 | Acoperire |
|---|---|---|---|
| Popularitate | 5.37% | 6.00% | 1.71% |
| Genuri | 1.17% | 1.17% | 15.80% |
| KNN | 7.97% | 7.52% | 14.41% |
| Hibrid (α = 0.8) | 7.95% | 7.60% | 17.13% |
| **Factori latenți (k = 128, λ = 50, 6 iterații)** | **10.02%** | **9.30%** | 11.04% |

![Comparația metodelor](rezultate/comparatie_metode.png)
![Antrenarea modelului de factori](rezultate/antrenare_factori.png)
![Alegerea hiperparametrilor](rezultate/alegere_factori.png)

**Interpretare**
- Modelul care învață este cu **26% mai bun decât KNN** și de **1.9 ori mai bun decât popularitatea** la Recall@10.
- Compromisul: acoperă mai puțin din catalog (11% față de 14% la KNN), pentru că filmele cu foarte puține aprecieri urcă rar în top.
- Ablație (pe validare, 3 seed-uri): câștigul vine din învățarea factorilor. Varianta fără genuri și cea fără intensitatea ratingului au aceeași acuratețe, în limita zgomotului. Genurile rămân în model pentru explicabilitate: din vectorii de gen se vede ce stiluri îi plac fiecărui utilizator.
- Genurile singure sunt slabe: un gen ca „Drama” cuprinde mii de filme, deci nu poate deosebi filmele între ele.
- Exemplu, utilizatorul 1: KNN îi recomandă *Peter Pan*, deși preferă comedie și acțiune. Modelul de factori îi recomandă *Terminator 2*, *Aliens* și *Glory*.

## Dashboard

Link live: **https://ml-project-mda-dashboard.vercel.app**

Este un site static: Python nu rulează pe server. `export_dashboard.py` rulează modelul local, cu funcțiile din `recomandari.py` și `main.py`, și scrie JSON-uri în `dashboard/public/data/`. Toate cifrele din dashboard vin din acest export.

- **Utilizator:** alegi un utilizator MovieLens și vezi ce i-a plăcut, stilul învățat de model și top 10 pentru fiecare metodă, cu explicații („Pentru că ți-a plăcut X”). Slider-ul pentru α recalculează hibridul instant. Mai poți compara KNN cu altă metodă și poți crea un **utilizator nou**: alegi 3–10 filme, iar recomandările se calculează în browser, din vecinii KNN și genuri sau printr-un pas ALS cu vectorii învățați de model.
- **Companie:** KPI-uri, comparația metodelor, curba lui α, antrenarea modelului de factori, diversitatea catalogului și popularity bias, recall pe tipuri de utilizatori, explorarea datelor și metodologia.

Regenerare date și rulare locală:

```bash
python main.py evaluare          # dacă s-au schimbat modelul sau datele
python main.py antrenare
python export_dashboard.py       # scrie dashboard/public/data/ (~5 MB, încărcat la cerere)

cd dashboard
npm install
npm run dev                      # http://localhost:5173
npm run build                    # build de producție în dashboard/dist/
vercel --prod                    # deploy (din folderul dashboard/)
```

## Contribuții

<!-- Completați cine ce a făcut. -->
- **Marius Gugoasa (mvriusss)**:
- **Darius Galben (DariusGalben)**:
- **Alexandru Cujba**:
