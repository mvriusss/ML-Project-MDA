import { useMemo, useState } from "react";
import {
  DESCRIERE_METODA, incarca, incarcaCatalog, NUME_METODA,
  type Catalog, type IndexUtilizatori, type Metoda, type Utilizator as DateUtilizator,
} from "../date";
import { recomandaUtilizator } from "../model";
import {
  Card, Etichete, ListaRecomandari, numar, SelectorMetoda, SliderAlpha, useIncarcare, zecimal,
  type ContextExplicatie,
} from "../componente/comune";
import UtilizatorNou from "./UtilizatorNou";

export default function PaginaUtilizator() {
  const catalog = useIncarcare(incarcaCatalog, []);
  const index = useIncarcare(() => incarca<IndexUtilizatori>("utilizatori.json"), []);
  const [userId, setUserId] = useState(1);
  const [metoda, setMetoda] = useState<Metoda>("factori");
  const [alpha, setAlpha] = useState<number | null>(null);
  const [comparatie, setComparatie] = useState<Metoda>("hibrid");
  const utilizator = useIncarcare(() => incarca<DateUtilizator>(`utilizatori/${userId}.json`), [userId]);

  if (catalog.eroare || index.eroare) return <p className="eroare">{catalog.eroare ?? index.eroare}</p>;
  if (!catalog.date || !index.date) return <p className="incarcare">Se încarcă datele…</p>;
  const alphaCurent = alpha ?? index.date.alpha;
  const ids = index.date.utilizatori.map((u) => u[0]);

  return (
    <>
      <div className="titlu-pagina">
        <h1>Cum vede produsul un utilizator</h1>
        <p>
          Alege un utilizator real din MovieLens și vezi ce i-a plăcut și ce i-ar recomanda fiecare metodă, cu explicații.
          Mai jos poți crea un utilizator nou, alegând filmele care îți plac.
        </p>
      </div>

      <Card>
        <div className="bara-control">
          <div className="camp">
            <label htmlFor="user">Utilizator MovieLens</label>
            <select id="user" value={userId} onChange={(e) => setUserId(Number(e.target.value))}>
              {index.date.utilizatori.map(([id, r, a]) => (
                <option key={id} value={id}>#{id} · {r} ratinguri, {a} aprecieri</option>
              ))}
            </select>
            <button className="buton" aria-label="Utilizatorul anterior" disabled={ids.indexOf(userId) <= 0}
              onClick={() => setUserId(ids[ids.indexOf(userId) - 1])}>←</button>
            <button className="buton" aria-label="Utilizatorul următor" disabled={ids.indexOf(userId) >= ids.length - 1}
              onClick={() => setUserId(ids[ids.indexOf(userId) + 1])}>→</button>
          </div>
        </div>
      </Card>

      {utilizator.eroare && <p className="eroare">{utilizator.eroare}</p>}
      {utilizator.date && (
        <ProfilSiRecomandari
          catalog={catalog.date} u={utilizator.date} metoda={metoda} setMetoda={setMetoda}
          alpha={alphaCurent} setAlpha={setAlpha} alphaAles={index.date.alpha}
          comparatie={comparatie} setComparatie={setComparatie}
        />
      )}

      <h2 className="sectiune-titlu">Utilizator nou</h2>
      <UtilizatorNou catalog={catalog.date} alphaImplicit={index.date.alpha} />
    </>
  );
}

function ProfilSiRecomandari({ catalog, u, metoda, setMetoda, alpha, setAlpha, alphaAles, comparatie, setComparatie }: {
  catalog: Catalog; u: DateUtilizator; metoda: Metoda; setMetoda: (m: Metoda) => void;
  alpha: number; setAlpha: (a: number) => void; alphaAles: number;
  comparatie: Metoda; setComparatie: (m: Metoda) => void;
}) {
  const ctx: ContextExplicatie = {
    genuriUtilizator: u.genuriPreferate,
    stilInvatat: u.afinitateInvatata.slice(0, 3).map(([g]) => g),
    alpha,
  };
  const lista = useMemo(() => recomandaUtilizator(catalog, u, metoda, alpha), [catalog, u, metoda, alpha]);
  const listaKnn = useMemo(() => recomandaUtilizator(catalog, u, "knn", alpha), [catalog, u, alpha]);
  const listaComp = useMemo(() => recomandaUtilizator(catalog, u, comparatie, alpha), [catalog, u, comparatie, alpha]);
  const idKnn = new Set(listaKnn.map((r) => r.film));
  const idComp = new Set(listaComp.map((r) => r.film));
  const doarKnn = new Set([...idKnn].filter((f) => !idComp.has(f)));
  const doarComp = new Set([...idComp].filter((f) => !idKnn.has(f)));
  const [toate, setToate] = useState(false);
  const apreciate = toate ? u.apreciate : u.apreciate.slice(0, 14);

  return (
    <>
      <div className="grila grila-2">
        <Card titlu={`Profilul utilizatorului #${u.id}`}
          subtitlu={`${numar(u.ratinguri)} ratinguri, dintre care ${numar(u.apreciate.length)} aprecieri (≥ 4★)`}>
          <div style={{ display: "grid", gap: 14 }}>
            <div>
              <div className="mic" style={{ marginBottom: 6 }}>Genuri preferate (cele mai frecvente în aprecieri)</div>
              {u.genuriPreferate.length ? <Etichete genuri={u.genuriPreferate} evidentiate={u.genuriPreferate} />
                : <span className="mic">Nicio apreciere: primește filmele populare (cold start).</span>}
            </div>
            {u.afinitateInvatata.length > 0 && (
              <div>
                <div className="mic" style={{ marginBottom: 6 }}>Stilul învățat de model (afinitatea cu vectorul fiecărui gen)</div>
                <div className="etichete">
                  {u.afinitateInvatata.map(([g, v]) => (
                    <span key={g} className="eticheta-gen potrivit">{g} {zecimal(v, 2)}</span>
                  ))}
                </div>
              </div>
            )}
            <div>
              <div className="mic" style={{ marginBottom: 6 }}>Filme apreciate</div>
              <div className="apreciate">
                {apreciate.map((i) => <span key={i}>{catalog.filme[i].titlu}</span>)}
                {u.apreciate.length > 14 && (
                  <button className="buton" onClick={() => setToate(!toate)}>
                    {toate ? "Mai puține" : `+ încă ${u.apreciate.length - 14}`}
                  </button>
                )}
              </div>
            </div>
          </div>
        </Card>

        <Card titlu="Top 10 recomandări" subtitlu={DESCRIERE_METODA[metoda]}>
          <div className="bara-control" style={{ marginBottom: 10 }}>
            <SelectorMetoda valoare={metoda} onChange={setMetoda} />
            <SliderAlpha valoare={alpha} onChange={setAlpha} dezactivat={metoda !== "hibrid"} />
          </div>
          <ListaRecomandari catalog={catalog} lista={lista} metoda={metoda} ctx={ctx} />
        </Card>
      </div>

      <Card titlu="Comparație: KNN față de altă metodă, pentru același utilizator"
        subtitlu={<>Filmele marcate <span className="insigna" style={{ marginLeft: 0 }}>doar aici</span> apar într-o singură listă.
          Exemplu: la utilizatorul 1, KNN recomandă <i>Peter Pan</i>, deși acesta preferă comedie și acțiune; hibridul îl înlocuiește.
          α actual: {alpha.toFixed(2)} (ales pe validare: {alphaAles}).</>}>
        <div className="bara-control" style={{ marginBottom: 12 }}>
          <span className="mic">Compar KNN cu:</span>
          <SelectorMetoda valoare={comparatie} onChange={setComparatie} metode={["hibrid", "factori", "genuri", "popularitate"]} />
        </div>
        <div className="grila grila-2">
          <div>
            <h3 style={{ fontSize: "1rem", marginBottom: 6 }}>{NUME_METODA.knn}</h3>
            <ListaRecomandari catalog={catalog} lista={listaKnn} metoda="knn" ctx={ctx} diferite={doarKnn} />
          </div>
          <div>
            <h3 style={{ fontSize: "1rem", marginBottom: 6 }}>{NUME_METODA[comparatie]}</h3>
            <ListaRecomandari catalog={catalog} lista={listaComp} metoda={comparatie} ctx={ctx} diferite={doarComp} />
          </div>
        </div>
      </Card>
    </>
  );
}
