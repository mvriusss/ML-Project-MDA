import { useEffect, useState, type ReactNode } from "react";
import { CULOARE_METODA, METODE, NUME_METODA, type Catalog, type Metoda } from "../date";
import type { Recomandare } from "../model";

export const procent = (x: number, zecimale = 2) => `${(x * 100).toFixed(zecimale).replace(".", ",")}%`;
export const numar = (x: number) => x.toLocaleString("ro-RO");
export const zecimal = (x: number, z = 3) => x.toFixed(z).replace(".", ",");

export function useIncarcare<T>(fn: () => Promise<T>, dependente: unknown[]) {
  const [stare, setStare] = useState<{ date?: T; eroare?: string }>({});
  useEffect(() => {
    let activ = true;
    setStare((s) => ({ date: s.date }));
    fn().then(
      (date) => activ && setStare({ date }),
      (e: Error) => activ && setStare({ eroare: e.message }),
    );
    return () => {
      activ = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, dependente);
  return stare;
}

export function Card({ titlu, subtitlu, children, className }: { titlu?: ReactNode; subtitlu?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <section className={`card ${className ?? ""}`}>
      {titlu && <h2>{titlu}</h2>}
      {subtitlu ? <p className="subtitlu">{subtitlu}</p> : titlu ? <div style={{ height: 12 }} /> : null}
      {children}
    </section>
  );
}

export function SelectorMetoda({ valoare, onChange, metode = METODE }: { valoare: Metoda; onChange: (m: Metoda) => void; metode?: Metoda[] }) {
  return (
    <div className="segmente" role="group" aria-label="Metoda de recomandare">
      {metode.map((m) => (
        <button key={m} aria-pressed={valoare === m} onClick={() => onChange(m)}>
          <span className="punct" style={{ background: CULOARE_METODA[m] }} />
          {NUME_METODA[m]}
        </button>
      ))}
    </div>
  );
}

export function SliderAlpha({ valoare, onChange, dezactivat }: { valoare: number; onChange: (a: number) => void; dezactivat?: boolean }) {
  return (
    <div className="camp" style={{ opacity: dezactivat ? 0.45 : 1 }}>
      <label htmlFor="alpha">α (pondere KNN în hibrid)</label>
      <input id="alpha" type="range" min={0} max={1} step={0.05} value={valoare} disabled={dezactivat}
        onChange={(e) => onChange(Number(e.target.value))} />
      <b style={{ fontVariantNumeric: "tabular-nums", minWidth: 36 }}>{valoare.toFixed(2)}</b>
    </div>
  );
}

export function Etichete({ genuri, evidentiate = [] }: { genuri: string[]; evidentiate?: string[] }) {
  return (
    <span className="etichete">
      {genuri.map((g) => (
        <span key={g} className={`eticheta-gen ${evidentiate.includes(g) ? "potrivit" : ""}`}>{g}</span>
      ))}
    </span>
  );
}

export interface ContextExplicatie {
  genuriUtilizator: string[]; // genurile preferate (după aprecieri)
  stilInvatat: string[]; // genurile învățate de modelul de factori
  alpha: number;
}

function explicatie(catalog: Catalog, r: Recomandare, metoda: Metoda, ctx: ContextExplicatie): ReactNode {
  const film = catalog.filme[r.film];
  const motivKnn = r.motiv >= 0 && r.knn > 0 ? catalog.filme[r.motiv].titlu : null;
  const genuriComune = film.genuri.filter((g) => ctx.genuriUtilizator.includes(g));
  const stilComun = film.genuri.filter((g) => ctx.stilInvatat.includes(g));
  const popular = <>Film popular: <b>{numar(film.aprecieri)}</b> aprecieri</>;
  const deGen = genuriComune.length ? <>Se potrivește cu genurile tale: <b>{genuriComune.join(", ")}</b></> : null;
  const deKnn = motivKnn ? <>Pentru că ți-a plăcut <b>{motivKnn}</b></> : null;

  if (r.scor === 0) return popular;
  switch (metoda) {
    case "popularitate":
      return popular;
    case "knn":
      return deKnn ?? popular;
    case "genuri":
      return deGen ?? popular;
    case "hibrid": {
      const dinKnn = ctx.alpha * r.knn >= (1 - ctx.alpha) * r.genuri;
      const primul = dinKnn ? deKnn ?? deGen : deGen ?? deKnn;
      const alDoilea = dinKnn ? deGen : deKnn;
      return <>{primul}{alDoilea && primul !== alDoilea ? <><br />{alDoilea}</> : null}</>;
    }
    case "factori": {
      const stil = stilComun.length ? <>Se potrivește cu stilul tău învățat: <b>{stilComun.join(", ")}</b></> : null;
      const similar = motivKnn ? <>Seamănă cu <b>{motivKnn}</b>, pe care l-ai apreciat</> : null;
      if (!stil && !similar) return <>Apreciat de utilizatori cu un stil asemănător cu al tău</>;
      return <>{stil}{stil && similar ? <br /> : null}{similar}</>;
    }
  }
}

export function ListaRecomandari({ catalog, lista, metoda, ctx, diferite }: {
  catalog: Catalog; lista: Recomandare[]; metoda: Metoda; ctx: ContextExplicatie; diferite?: Set<number>;
}) {
  const maxim = Math.max(...lista.map((r) => r.scor), 1e-9);
  const evidentiate = metoda === "factori" ? ctx.stilInvatat : ctx.genuriUtilizator;
  return (
    <ol className="lista-rec">
      {lista.map((r, i) => {
        const film = catalog.filme[r.film];
        return (
          <li key={r.film} className={diferite?.has(r.film) ? "diferit" : ""}>
            <span className="loc">{i + 1}</span>
            <div>
              <div className="titlu">
                {film.titlu} {film.an && <span className="an">({film.an})</span>}
                {diferite?.has(r.film) && <span className="insigna">doar aici</span>}
              </div>
              <div style={{ marginTop: 4 }}><Etichete genuri={film.genuri} evidentiate={evidentiate} /></div>
              <div className="motiv">{explicatie(catalog, r, metoda, ctx)}</div>
            </div>
            <div className="scor">
              {r.scor === 0 ? "—" : zecimal(r.scor)}
              <div className="bara-scor"><span style={{ width: `${Math.max(0, (r.scor / maxim) * 100)}%`, background: CULOARE_METODA[metoda] }} /></div>
            </div>
          </li>
        );
      })}
    </ol>
  );
}

export function TooltipSimplu({ active, payload, label, format = (v: number) => String(v), titlu }: {
  active?: boolean; payload?: { name?: string; value?: number; color?: string; payload?: Record<string, unknown> }[];
  label?: string | number; format?: (v: number) => string; titlu?: (label: string | number | undefined) => string;
}) {
  if (!active || !payload?.length) return null;
  return (
    <div className="tooltip">
      <div className="t-titlu">{titlu ? titlu(label) : label}</div>
      {payload.map((p) => (
        <div className="t-rand" key={p.name}>
          <span className="punct" style={{ background: p.color }} />
          {p.name}: <b>{format(Number(p.value))}</b>
        </div>
      ))}
    </div>
  );
}

export function Legenda({ elemente }: { elemente: { nume: string; culoare: string; linie?: boolean }[] }) {
  return (
    <div className="legenda">
      {elemente.map((e) => (
        <span key={e.nume}>
          <span className="punct" style={{ background: e.culoare, borderRadius: e.linie ? 2 : "50%", height: e.linie ? 3 : 10, width: e.linie ? 16 : 10 }} />
          {e.nume}
        </span>
      ))}
    </div>
  );
}
