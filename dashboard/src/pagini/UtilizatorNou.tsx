import { useEffect, useMemo, useState } from "react";
import { incarca, type Catalog, type FactoriBrut, type Metoda, type Vecini } from "../date";
import {
  afinitateGenuri, clasamentComplet, componenteNou, genuriPreferate, pregatesteFactori,
  scoruriFactori, vectorUtilizatorNou, type Factori, type Recomandare,
} from "../model";
import { Card, ListaRecomandari, SelectorMetoda, SliderAlpha, useIncarcare, zecimal } from "../componente/comune";

const MINIM = 3;
const MAXIM = 10;

const normalizeaza = (s: string) => s.normalize("NFD").replace(/[̀-ͯ]/g, "").toLowerCase();

let factoriPromis: Promise<Factori> | null = null;
function incarcaFactori(nFilme: number) {
  factoriPromis ??= incarca<FactoriBrut>("factori.json").then((b) => pregatesteFactori(b, nFilme));
  return factoriPromis;
}

export default function UtilizatorNou({ catalog, alphaImplicit }: { catalog: Catalog; alphaImplicit: number }) {
  const vecini = useIncarcare(() => incarca<Vecini>("vecini.json"), []);
  const [alese, setAlese] = useState<number[]>([]);
  const [text, setText] = useState("");
  const [metoda, setMetoda] = useState<Metoda>("hibrid");
  const [alpha, setAlpha] = useState(alphaImplicit);
  const [factori, setFactori] = useState<Factori | null>(null);

  useEffect(() => {
    if (metoda === "factori" && !factori) incarcaFactori(catalog.filme.length).then(setFactori);
  }, [metoda, factori, catalog]);

  const rezultateCautare = useMemo(() => {
    const q = normalizeaza(text.trim());
    if (q.length < 2) return [];
    return catalog.filme
      .filter((f) => !alese.includes(f.index) && normalizeaza(f.titlu).includes(q))
      .sort((a, b) => b.aprecieri - a.aprecieri)
      .slice(0, 8);
  }, [text, catalog, alese]);

  const rezultat = useMemo(() => {
    if (!vecini.date) return null;
    const exclus = new Set(alese);
    const { knn, genuri, motiv } = componenteNou(catalog, vecini.date, alese);
    let fac: Float64Array = new Float64Array(catalog.filme.length);
    let stil: [string, number][] = [];
    let ms = 0;
    if (metoda === "factori") {
      if (!factori) return null;
      const t0 = performance.now();
      const x = vectorUtilizatorNou(factori, alese);
      fac = scoruriFactori(factori, x);
      ms = performance.now() - t0;
      stil = alese.length ? afinitateGenuri(factori, x, catalog.genuri) : [];
    }
    const scor = metoda === "factori" ? fac
      : metoda === "knn" ? knn
      : metoda === "genuri" ? genuri
      : metoda === "hibrid" ? knn.map((v, i) => alpha * v + (1 - alpha) * genuri[i])
      : new Float64Array(catalog.filme.length);
    const lista: Recomandare[] = clasamentComplet(catalog, scor, exclus).map(({ film, scor }) => ({
      film, scor, knn: knn[film], genuri: genuri[film], factori: fac[film], motiv: motiv[film],
    }));
    return { lista, stil, ms };
  }, [vecini.date, catalog, alese, metoda, alpha, factori]);

  const adauga = (i: number) => {
    if (alese.length < MAXIM) setAlese([...alese, i]);
    setText("");
  };

  const genuriUtilizator = genuriPreferate(catalog, alese);

  return (
    <div className="grila grila-2">
      <Card titlu="Ce filme îți plac?"
        subtitlu={`Caută și alege între ${MINIM} și ${MAXIM} filme. Recomandările se calculează în browser, din vecinii KNN, din genuri și din vectorii învățați de model.`}>
        <div className="cautare">
          <input type="search" placeholder="Caută un titlu, de ex. Matrix, Toy Story, Amelie…" value={text}
            onChange={(e) => setText(e.target.value)} disabled={alese.length >= MAXIM}
            onKeyDown={(e) => { if (e.key === "Enter" && rezultateCautare[0]) adauga(rezultateCautare[0].index); }}
            aria-label="Caută filme" />
          {rezultateCautare.length > 0 && (
            <ul className="rezultate-cautare">
              {rezultateCautare.map((f) => (
                <li key={f.index}>
                  <button onClick={() => adauga(f.index)}>
                    <b>{f.titlu}</b> {f.an && <span className="mic">({f.an})</span>}
                    <span className="mic"> · {f.genuri.join(", ")} · {f.aprecieri} aprecieri</span>
                  </button>
                </li>
              ))}
            </ul>
          )}
        </div>
        <div className="alese">
          {alese.map((i) => (
            <button key={i} onClick={() => setAlese(alese.filter((x) => x !== i))} aria-label={`Elimină ${catalog.filme[i].titlu}`}>
              {catalog.filme[i].titlu} <span aria-hidden>×</span>
            </button>
          ))}
        </div>
        <div style={{ display: "grid", gap: 10, marginTop: 16 }}>
          {alese.length === 0 && <div className="aviz">Niciun film ales: fără informații despre tine, sistemul recomandă filmele populare (cold start).</div>}
          {alese.length > 0 && alese.length < MINIM && <div className="aviz">Mai alege cel puțin {MINIM - alese.length} {MINIM - alese.length === 1 ? "film" : "filme"} pentru recomandări personalizate de încredere.</div>}
          {alese.length >= MAXIM && <div className="aviz">Ai ales numărul maxim de {MAXIM} filme.</div>}
          {genuriUtilizator.length > 0 && <div className="mic">Genurile tale (din filmele alese): <b>{genuriUtilizator.join(", ")}</b></div>}
          {metoda === "factori" && <AfisareStil stil={rezultat?.stil} />}
          {metoda === "factori" && factori && rezultat && alese.length > 0 && (
            <div className="mic">
              Modelul ți-a învățat vectorul de {factori.k} numere printr-un pas ALS (regresie ridge cu vectorii filmelor ținuți fixi), în {Math.max(1, Math.round(rezultat.ms))} ms.
              Filmele alese sunt tratate ca note de 5★.
            </div>
          )}
          {alese.length > 0 && <button className="buton" style={{ justifySelf: "start" }} onClick={() => setAlese([])}>Golește lista</button>}
        </div>
      </Card>

      <Card titlu="Recomandările tale">
        <div className="bara-control" style={{ marginBottom: 10 }}>
          <SelectorMetoda valoare={metoda} onChange={setMetoda} />
          <SliderAlpha valoare={alpha} onChange={setAlpha} dezactivat={metoda !== "hibrid"} />
        </div>
        {!rezultat ? (
          <p className="incarcare">{metoda === "factori" ? "Se încarcă vectorii modelului…" : "Se încarcă vecinii KNN…"}</p>
        ) : (
          <ListaRecomandari catalog={catalog} lista={rezultat.lista} metoda={metoda}
            ctx={{ genuriUtilizator, stilInvatat: rezultat.stil.map(([g]) => g), alpha }} />
        )}
      </Card>
    </div>
  );
}

function AfisareStil({ stil }: { stil?: [string, number][] }) {
  if (!stil?.length) return null;
  return (
    <div className="mic">
      Stilul învățat de model: <b>{stil.map(([g, v]) => `${g} (${zecimal(v, 2)})`).join(", ")}</b>
    </div>
  );
}
