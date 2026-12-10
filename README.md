# Sistem de recomandare de filme

**Proiect Machine Learning · MovieLens · Filtrare colaborativă · KNN**

Un sistem care recomandă filme pornind de la evaluările utilizatorilor și compară două abordări: un clasament bazat pe **popularitate** și recomandări personalizate prin **KNN între filme**.

> **Întrebarea proiectului:** poate o metodă bazată pe asemănarea dintre preferințele utilizatorilor să recomande mai bine decât un clasament de filme populare?

## Rezultatul experimentului

![Comparație între popularitate și KNN: Recall@10 mediu pe MovieLens](rezultate/comparatie_recall.png)

| Metodă | Recall@10 mediu |
|---|---:|
| Popularitate | **4,72%** |
| KNN cu completare după popularitate | **4,43%** |

În această împărțire cronologică, popularitatea obține un rezultat mai bun cu aproximativ **0,29 puncte procentuale**. KNN personalizează recomandările, dar personalizarea nu garantează un recall mai mare. Rezultatul se referă la cei **27 de utilizatori eligibili** și la filmele din catalogul de antrenare.

## Obiectiv și funcționalități

Proiectul urmărește recomandarea unor filme încă neevaluate de un utilizator, folosind istoricul său și tiparele de apreciere din comunitate.

- Construiește un clasament de popularitate ca metodă de referință (*baseline*).
- Identifică filme similare prin aprecierile utilizatorilor.
- Generează liste personalizate și exclude filmele deja evaluate.
- Compară metodele pe evaluări ulterioare, folosind Recall@10.
- Exportă rezultatele individuale în CSV și comparația mediilor într-un grafic.

Sistemul produce un **clasament de recomandări**, nu o predicție a notei pe care utilizatorul o va acorda.

## Setul de date

Este folosit **MovieLens Latest Small**, în versiunea inclusă în proiect.

| Caracteristică | Valoare |
|---|---:|
| Filme în `movies.csv` | 9.742 |
| Utilizatori | 610 |
| Evaluări | 100.836 |
| Scala notelor | 0,5–5 stele |
| Prag pentru o apreciere pozitivă | Minimum 4 stele |

| Fișier | Coloane | Utilizare |
|---|---|---|
| `movies.csv` | `movieId`, `title`, `genres` | Identificarea și afișarea filmelor |
| `ratings.csv` | `userId`, `movieId`, `rating`, `timestamp` | Construirea modelului și evaluarea cronologică |

Cele două tabele sunt legate prin `movieId`. Titlurile și genurile sunt folosite la afișare; **similaritatea se calculează din aprecieri, nu din genurile filmelor**.

## Metode de recomandare

### 1. Popularitate

Pentru fiecare film se numără evaluările de minimum 4 stele. Filmele sunt ordonate descrescător după acest număr, apoi sunt eliminate cele deja evaluate de utilizator. Se returnează primele 10 filme rămase, în configurația implicită.

Metoda folosește un clasament comun tuturor utilizatorilor. Listele pot diferi prin eliminarea filmelor din istoricul fiecăruia. Popularitatea este măsurată prin **numărul aprecierilor pozitive**, nu prin media notelor.

### 2. KNN între filme

Este o metodă de **filtrare colaborativă de tip item-based**: două filme sunt considerate apropiate dacă au fost apreciate de utilizatori comuni.

**Reprezentarea datelor.** Fiecare film devine un vector binar, cu o poziție pentru fiecare utilizator:

- `1`: utilizatorul a acordat filmului minimum 4 stele;
- `0`: nu există o apreciere pozitivă în datele folosite.

Exemplu ilustrativ:

| Film / Utilizator | U1 | U2 | U3 |
|---|---:|---:|---:|
| A | 1 | 1 | 0 |
| B | 1 | 0 | 0 |
| C | 0 | 0 | 1 |

A și B au o apreciere comună, din partea lui U1. C nu are utilizatori care să-l fi apreciat împreună cu A sau B în acest exemplu. Matricea film–utilizator este stocată în format rar **CSR**, potrivit pentru date cu multe valori zero.

**Similaritatea cosinus.** Apropierea dintre două filme se calculează astfel:

$$
\operatorname{sim}(A,B)=\frac{A\cdot B}{\|A\|\,\|B\|}
$$

Pentru vectorii din exemplu, similaritatea dintre A și B este:

$$
\operatorname{sim}(A,B)=\frac{1}{\sqrt{2}\cdot 1}\approx 0{,}707
$$

`NearestNeighbors` identifică până la **15 vecini pentru fiecare film**, folosind distanța cosinus. Filmul însuși este exclus, iar vecinii cu similaritate zero sunt eliminați.

**Construirea listei personalizate:**

1. Se identifică filmele apreciate de utilizator.
2. Se colectează vecinii acestor filme.
3. Pentru fiecare candidat se adună similaritățile din listele de vecini în care apare.
4. Se elimină filmele deja evaluate și se ordonează candidații după scor.
5. Se păstrează primele 10 rezultate; dacă sunt insuficiente, lista se completează după popularitate.

De exemplu, un candidat cu similarități de `0,8` și `0,6` față de două filme apreciate primește scorul `1,4`. **Scorul este o sumă de similarități, nu o probabilitate sau o notă.**

## Evaluare

### Separarea antrenare–test

Evaluările sunt ordonate după `timestamp`. Aproximativ **80% dintre cele mai vechi evaluări** formează setul de antrenare, iar restul de **20%** formează setul de test. Evaluările cu același timestamp rămân de aceeași parte a pragului.

Împărțirea este globală, nu separată pentru fiecare utilizator. Modelul și clasamentul de popularitate sunt construite exclusiv din antrenare, pentru a evalua recomandările folosind informații care erau disponibile înaintea perioadei de test.

### Filme relevante și utilizatori eligibili

Catalogul comun include filmele cu cel puțin o apreciere pozitivă în antrenare. Pentru un utilizator, un film este relevant dacă:

- primește minimum 4 stele în test;
- nu a fost deja evaluat de acel utilizator în antrenare;
- face parte din catalogul comun.

Sunt evaluați numai utilizatorii prezenți în antrenare care au cel puțin un film relevant. Ambele metode sunt comparate pe aceiași utilizatori.

### Metrica Recall@10

Recall@10 măsoară proporția filmelor relevante recuperate în primele 10 recomandări:

$$
\operatorname{Recall@10}(u)=\frac{|\operatorname{Top10}(u)\cap R_u|}{|R_u|}
$$

unde $R_u$ este mulțimea filmelor relevante pentru utilizatorul $u$.

**Exemplu:** dacă un utilizator are 5 filme relevante, iar lista recomandată conține 2 dintre ele, Recall@10 este `2 / 5 = 40%`. Numitorul este numărul filmelor relevante, nu lungimea listei recomandate.

Rezultatul final este **media recall-urilor individuale**: fiecare utilizator are aceeași pondere.

### Configurație și rezultate detaliate

| Parametru | Valoare |
|---|---:|
| Prag de apreciere pozitivă | 4 stele |
| Vecini per film | 15 |
| Recomandări per utilizator | 10 |
| Evaluări de antrenare | 80.668 |
| Evaluări de test | 20.168 |
| Utilizatori eligibili | 27 |
| Perechi utilizator–film relevante în catalog | 649 |
| Perechi pozitive din afara catalogului, pentru utilizatorii cunoscuți | 317 |

Cele 317 de perechi din afara catalogului sunt raportate separat și nu intră în numitorul recall-ului. Numărul de perechi utilizator–film nu reprezintă numărul de filme distincte.

Rezultatele individuale sunt disponibile în [recall_utilizatori.csv](rezultate/recall_utilizatori.csv).

## Interpretare și limite

Popularitatea rămâne o referință competitivă în acest experiment. KNN poate valorifica preferințele individuale, dar datele rare și informația limitată pentru unele filme pot afecta calitatea vecinilor. Acestea sunt explicații posibile, nu cauze demonstrate separat de experiment.

- **Eșantion de evaluare restrâns:** condițiile de eligibilitate lasă 27 de utilizatori din cei 610.
- **Catalog limitat:** filmele fără aprecieri pozitive în antrenare nu pot fi recomandate și sunt excluse din țintele evaluate.
- **Simplificarea notelor:** 4, 4,5 și 5 devin aceeași valoare; o notă sub 4 și o evaluare absentă sunt reprezentate prin zero în matrice.
- **O singură configurație:** rezultatele provin dintr-un singur prag cronologic și un singur număr de vecini, fără un test al semnificației statistice a diferenței.

Extensii posibile: compararea mai multor valori pentru numărul de vecini, repetarea evaluării la mai multe praguri temporale și adăugarea metricilor Precision@10 și NDCG@10. Aceste extensii nu fac parte din implementarea curentă.

## Organizarea proiectului

| Fișier | Responsabilitate |
|---|---|
| `main.py` | Încărcare date, demonstrație, evaluare și generare grafic |
| `recomandari.py` | Clasament de popularitate, vecini și recomandări personalizate |
| `requirements.txt` | Biblioteci și intervale de versiuni |
| `data/movies.csv` | Identificatori, titluri și genuri |
| `data/ratings.csv` | Evaluările utilizatorilor |
| `data/README.txt` | Documentația și licența originală MovieLens |
| `rezultate/recall_utilizatori.csv` | Recall individual pentru ambele metode |
| `rezultate/comparatie_recall.png` | Comparația vizuală a mediilor |

**Tehnologii:** Python 3.10+, pandas, SciPy, scikit-learn și Matplotlib.

## Rulare și demonstrație

Din rădăcina repository-ului, într-un mediu Python cu dependențele instalate:

```bash
python -m pip install -r requirements.txt
python main.py demo --user 1
python main.py demo --user 2
python main.py evaluare
```

Pe sistemele unde interpretul este disponibil ca `python3`, se folosește `python3` în loc de `python`.

| Opțiune | Rol | Valoare implicită |
|---|---|---|
| `demo` | Afișează recomandări | Modul implicit |
| `evaluare` | Calculează metricile și salvează rezultatele | — |
| `--user` | Selectează utilizatorul în modul demo | Doi utilizatori dacă opțiunea lipsește |
| `--top` | Numărul de recomandări | `10` |
| `--vecini` | Numărul vecinilor per film | `15` |
| `--date` | Directorul setului de date | `data` |
| `--rezultate` | Directorul fișierelor generate | `rezultate` |

**Demo** construiește modelul din toate evaluările disponibile pentru a ilustra recomandările. **Evaluare** reconstruiește modelul numai din antrenare și măsoară performanța pe test. Listele din demo nu sunt folosite pentru calcularea rezultatelor din grafic.

## Concluzie

Proiectul implementează un flux complet de recomandare: prelucrarea evaluărilor, construirea unei metode de referință, personalizarea prin KNN și evaluarea cronologică. În configurația testată, popularitatea depășește ușor KNN. Comparația arată de ce utilitatea unei metode mai complexe trebuie verificată experimental.

## Sursa datelor

[MovieLens Latest Small — GroupLens Research](https://grouplens.org/datasets/movielens/latest/).

F. Maxwell Harper și Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context*. ACM Transactions on Interactive Intelligent Systems, 5(4), 19:1–19:19. [DOI: 10.1145/2827872](https://doi.org/10.1145/2827872).

Condițiile originale de utilizare și redistribuire a datelor sunt incluse în [data/README.txt](data/README.txt).

