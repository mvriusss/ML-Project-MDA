import { useMemo, useState } from "react";
import {
  Bar, BarChart, CartesianGrid, Cell, LabelList, Line, LineChart, ReferenceLine,
  ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import {
  CULOARE_METODA, incarca, METODA_PRINCIPALA, METODE, NUME_METODA,
  type Evaluare, type Metoda, type Statistici,
} from "../date";
import { Card, Legenda, numar, procent, TooltipSimplu, useIncarcare } from "../componente/comune";

const GRILA = "#e7e7e7";
const AXA = "#c2c2c2";
const NEUTRU = "#8a8f98";
const axa = { stroke: AXA, tickLine: false } as const;
const procentAxa = (v: number) => `${Math.round(v * 100)}%`;

type Metrica = "recall" | "precizie" | "acoperire";
const NUME_METRICA: Record<Metrica, string> = { recall: "Recall@10", precizie: "Precizie@10", acoperire: "Acoperire catalog" };

export default function PaginaCompanie() {
  const ev = useIncarcare(() => incarca<Evaluare>("evaluare.json"), []);
  const st = useIncarcare(() => incarca<Statistici>("statistici.json"), []);
  if (ev.eroare || st.eroare) return <p className="eroare">{ev.eroare ?? st.eroare}</p>;
  if (!ev.date || !st.date) return <p className="incarcare">Se încarcă rezultatele evaluării…</p>;
  return <Continut ev={ev.date} st={st.date} />;
}

function Continut({ ev, st }: { ev: Evaluare; st: Statistici }) {
  const [metrica, setMetrica] = useState<Metrica>("recall");
  const dupa = Object.fromEntries(ev.metode.map((m) => [m.metoda, m])) as Record<Metoda, Evaluare["metode"][number]>;
  const principal = dupa[METODA_PRINCIPALA];
  const knn = dupa.knn;
  const baza = dupa.popularitate;
  const dateMetode = METODE.map((m) => ({ ...dupa[m], nume: NUME_METODA[m] }));

  return (
    <>
      <div className="titlu-pagina">
        <h1>Cum vede produsul firma care îl operează</h1>
        <p>
          Rezultatele evaluării reale pe MovieLens: {ev.utilizatoriEvaluati} utilizatori de test, fiecare cu ultimele 20% din ratinguri ascunse.
          Metoda principală este <b>{NUME_METODA[METODA_PRINCIPALA]}</b> (ALS), modelul care învață.
        </p>
      </div>

      <div className="kpi-uri">
        <Kpi eticheta="Utilizatori" valoare={numar(st.utilizatori)} nota={`${ev.utilizatoriEvaluati} evaluați pe test`} />
        <Kpi eticheta="Filme" valoare={numar(st.filme)} nota={`${numar(st.catalog)} recomandabile (≥ 1 apreciere)`} />
        <Kpi eticheta="Ratinguri" valoare={numar(st.ratinguri)} nota={`matrice completată ${procent(st.densitate)}`} />
        <Kpi principal eticheta={`Recall@10 · ${NUME_METODA[METODA_PRINCIPALA]}`} valoare={procent(principal.recall)}
          nota={`+${Math.round((principal.recall / knn.recall - 1) * 100)}% față de KNN`} bun />
        <Kpi principal eticheta={`Precizie@10 · ${NUME_METODA[METODA_PRINCIPALA]}`} valoare={procent(principal.precizie)}
          nota={`${(principal.precizie * 10).toFixed(2).replace(".", ",")} din 10 recomandări nimerite`} />
        <Kpi principal eticheta={`Acoperire · ${NUME_METODA[METODA_PRINCIPALA]}`} valoare={procent(principal.acoperire, 1)}
          nota={`KNN: ${procent(knn.acoperire, 1)} · hibrid: ${procent(dupa.hibrid.acoperire, 1)}`} />
      </div>

      <div className="grila grila-2">
        <Card titlu="Comparația metodelor pe setul de test"
          subtitlu={`${NUME_METODA[METODA_PRINCIPALA]} are Recall@10 de ${(principal.recall / baza.recall).toFixed(1).replace(".", ",")} ori mai mare decât popularitatea.`}>
          <div className="segmente" role="group" aria-label="Metrica" style={{ marginBottom: 10 }}>
            {(Object.keys(NUME_METRICA) as Metrica[]).map((m) => (
              <button key={m} aria-pressed={metrica === m} onClick={() => setMetrica(m)}>{NUME_METRICA[m]}</button>
            ))}
          </div>
          <div className="grafic">
            <ResponsiveContainer>
              <BarChart data={dateMetode} margin={{ top: 24, right: 8, left: 0, bottom: 0 }}>
                <CartesianGrid vertical={false} stroke={GRILA} />
                <XAxis dataKey="nume" {...axa} interval={0} tick={{ fontSize: 13 }} />
                <YAxis {...axa} tickFormatter={procentAxa} width={44} />
                <Tooltip cursor={{ fill: "rgba(0,0,0,0.04)" }} content={<TooltipSimplu format={(v) => procent(v)} />} />
                <Bar dataKey={metrica} name={NUME_METRICA[metrica]} radius={[4, 4, 0, 0]} maxBarSize={64}>
                  {dateMetode.map((d) => <Cell key={d.metoda} fill={CULOARE_METODA[d.metoda]} />)}
                  <LabelList dataKey={metrica} position="top" formatter={(v: unknown) => procent(Number(v), 1)} style={{ fill: "#191919", fontSize: 13, fontWeight: 600 }} />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
          <TabelMetode ev={ev} />
        </Card>

        <Card titlu="Alegerea lui α pe validare (hibrid)"
          subtitlu={`α = ponderea KNN în hibrid (0 = doar genuri, 1 = doar KNN). Ales pe setul de validare, nu pe test: α = ${ev.alpha}.`}>
          <div className="grafic">
            <ResponsiveContainer>
              <LineChart data={ev.curbaAlpha.map(([a, r]) => ({ alpha: a, recall: r }))} margin={{ top: 16, right: 16, left: 0, bottom: 8 }}>
                <CartesianGrid stroke={GRILA} />
                <XAxis dataKey="alpha" type="number" domain={[0, 1]} ticks={[0, 0.2, 0.4, 0.6, 0.8, 1]} {...axa} />
                <YAxis {...axa} tickFormatter={procentAxa} width={44} />
                <Tooltip content={<TooltipSimplu format={(v) => procent(v)} titlu={(l) => `α = ${l}`} />} />
                <ReferenceLine x={ev.alpha} stroke={NEUTRU} strokeDasharray="5 4"
                  label={{ value: `α ales = ${ev.alpha}`, position: "insideTopLeft", fill: "#5c5c5c", fontSize: 13 }} />
                <Line dataKey="recall" name="Recall@10 validare" stroke={CULOARE_METODA.hibrid} strokeWidth={2} dot={{ r: 4 }} activeDot={{ r: 6 }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
          <p className="mic">Genurile singure sunt slabe, dar o pondere mică de genuri peste KNN crește acuratețea pe validare.</p>
        </Card>
      </div>

      <Invatare ev={ev} />
      <Diversitate ev={ev} />
      <PeUtilizatori ev={ev} />
      <ExplorareDate st={st} />
      <CumFunctioneaza ev={ev} st={st} />
    </>
  );
}

function Kpi({ eticheta, valoare, nota, principal, bun }: { eticheta: string; valoare: string; nota?: string; principal?: boolean; bun?: boolean }) {
  return (
    <div className={`kpi ${principal ? "principal" : ""}`}>
      <div className="eticheta">{eticheta}</div>
      <div className="valoare">{valoare}</div>
      {nota && <div className={`nota ${bun ? "bun" : ""}`}>{nota}</div>}
    </div>
  );
}

function TabelMetode({ ev }: { ev: Evaluare }) {
  return (
    <div className="tabel-container" style={{ marginTop: 12 }}>
      <table className="tabel">
        <thead><tr><th>Metodă</th><th>Recall@10</th><th>Precizie@10</th><th>Acoperire</th></tr></thead>
        <tbody>
          {ev.metode.map((m) => (
            <tr key={m.metoda} className={m.metoda === METODA_PRINCIPALA ? "evidentiat" : ""}>
              <td><span className="punct" style={{ background: CULOARE_METODA[m.metoda], marginRight: 8 }} />{NUME_METODA[m.metoda]}</td>
              <td>{procent(m.recall)}</td><td>{procent(m.precizie)}</td><td>{procent(m.acoperire)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Invatare({ ev }: { ev: Evaluare }) {
  const { numar_factori: k, regularizare: lambda, iteratii } = ev.factori;
  const curba = ev.grilaFactori.filter(([kk, l]) => kk === k && l === lambda).map(([, , it, r]) => ({ iteratie: it, recall: r }));
  const cost = ev.costAntrenare.map((c, i) => ({ iteratie: i + 1, cost: c }));
  const valoriK = [...new Set(ev.grilaFactori.map((r) => r[0]))];
  const valoriL = [...new Set(ev.grilaFactori.map((r) => r[1]))];
  const celMaiBun = (kk: number, l: number) => Math.max(...ev.grilaFactori.filter((r) => r[0] === kk && r[1] === l).map((r) => r[3]));

  return (
    <>
      <h2 className="sectiune-titlu">Cum învață modelul principal</h2>
      <div className="grila grila-3">
        <Card titlu="Costul scade la fiecare iterație ALS" subtitlu="Eroarea ponderată + regularizarea, pe datele de antrenare.">
          <div className="grafic">
            <ResponsiveContainer>
              <LineChart data={cost} margin={{ top: 16, right: 16, left: 0, bottom: 8 }}>
                <CartesianGrid stroke={GRILA} />
                <XAxis dataKey="iteratie" {...axa} />
                <YAxis {...axa} width={52} tickFormatter={(v: number) => v.toFixed(3)} domain={["auto", "auto"]} />
                <Tooltip content={<TooltipSimplu format={(v) => v.toFixed(4)} titlu={(l) => `Iterația ${l}`} />} />
                <Line dataKey="cost" name="Cost" stroke={CULOARE_METODA.factori} strokeWidth={2} dot={{ r: 4 }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>
        <Card titlu="Calitatea pe date nevăzute (validare)" subtitlu={`Recall@10 după fiecare iterație; ne oprim la ${iteratii}.`}>
          <div className="grafic">
            <ResponsiveContainer>
              <LineChart data={curba} margin={{ top: 16, right: 16, left: 0, bottom: 8 }}>
                <CartesianGrid stroke={GRILA} />
                <XAxis dataKey="iteratie" {...axa} />
                <YAxis {...axa} width={44} tickFormatter={procentAxa} domain={["auto", "auto"]} />
                <Tooltip content={<TooltipSimplu format={(v) => procent(v)} titlu={(l) => `Iterația ${l}`} />} />
                <ReferenceLine x={iteratii} stroke={NEUTRU} strokeDasharray="5 4" />
                <Line dataKey="recall" name="Recall@10 validare" stroke={CULOARE_METODA.factori} strokeWidth={2} dot={{ r: 4 }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>
        <Card titlu="Hiperparametri aleși pe validare" subtitlu="Cel mai bun Recall@10 pentru fiecare combinație: k = numărul de stiluri latente, λ = regularizarea.">
          <div className="tabel-container">
            <table className="tabel">
              <thead><tr><th>k \ λ</th>{valoriL.map((l) => <th key={l}>{l}</th>)}</tr></thead>
              <tbody>
                {valoriK.map((kk) => (
                  <tr key={kk}>
                    <td>{kk}</td>
                    {valoriL.map((l) => (
                      <td key={l} style={kk === k && l === lambda ? { background: "#e8f1fc", fontWeight: 700 } : undefined}>{procent(celMaiBun(kk, l), 1)}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="mic" style={{ marginTop: 10 }}>
            Ales: k = {k}, λ = {lambda}, {iteratii} iterații. Testul nu a fost folosit la alegere.
          </p>
        </Card>
      </div>
    </>
  );
}

function Diversitate({ ev }: { ev: Evaluare }) {
  const date = ev.metode.map((m) => ({ ...m, nume: NUME_METODA[m.metoda] }));
  return (
    <>
      <h2 className="sectiune-titlu">Diversitatea catalogului</h2>
      <div className="grila grila-2">
        <Card titlu="Ce procent din catalog ajunge recomandat cuiva" subtitlu={`Din ${numar(ev.catalogTrain)} filme recomandabile; top 10 pentru fiecare dintre cei ${ev.utilizatoriEvaluati} utilizatori de test.`}>
          <div className="grafic">
            <ResponsiveContainer>
              <BarChart data={date} layout="vertical" margin={{ top: 0, right: 56, left: 8, bottom: 0 }}>
                <CartesianGrid horizontal={false} stroke={GRILA} />
                <XAxis type="number" {...axa} tickFormatter={procentAxa} />
                <YAxis type="category" dataKey="nume" {...axa} width={110} />
                <Tooltip cursor={{ fill: "rgba(0,0,0,0.04)" }} content={<TooltipSimplu format={(v) => procent(v)} />} />
                <Bar dataKey="acoperire" name="Acoperire" radius={[0, 4, 4, 0]} maxBarSize={30}>
                  {date.map((d) => <Cell key={d.metoda} fill={CULOARE_METODA[d.metoda]} />)}
                  <LabelList dataKey="acoperire" position="right" formatter={(v: unknown) => procent(Number(v), 1)} style={{ fill: "#191919", fontSize: 13 }} />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
        <Card titlu="Concentrarea pe filmele populare (popularity bias)"
          subtitlu={`Procentul recomandărilor care vin din top 1% cele mai apreciate filme (${ev.filmeTop1} filme).`}>
          <div className="grafic">
            <ResponsiveContainer>
              <BarChart data={date} layout="vertical" margin={{ top: 0, right: 56, left: 8, bottom: 0 }}>
                <CartesianGrid horizontal={false} stroke={GRILA} />
                <XAxis type="number" {...axa} tickFormatter={procentAxa} domain={[0, 1]} />
                <YAxis type="category" dataKey="nume" {...axa} width={110} />
                <Tooltip cursor={{ fill: "rgba(0,0,0,0.04)" }} content={<TooltipSimplu format={(v) => procent(v, 1)} />} />
                <Bar dataKey="procentTop1" name="Din top 1% filme" radius={[0, 4, 4, 0]} maxBarSize={30}>
                  {date.map((d) => <Cell key={d.metoda} fill={CULOARE_METODA[d.metoda]} />)}
                  <LabelList dataKey="procentTop1" position="right" formatter={(v: unknown) => procent(Number(v), 0)} style={{ fill: "#191919", fontSize: 13 }} />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="tabel-container">
            <table className="tabel">
              <thead><tr><th>Metodă</th><th>Aprecieri medii ale filmelor recomandate</th></tr></thead>
              <tbody>{ev.metode.map((m) => <tr key={m.metoda} className={m.metoda === METODA_PRINCIPALA ? "evidentiat" : ""}><td>{NUME_METODA[m.metoda]}</td><td>{numar(m.aprecieriMedii)}</td></tr>)}</tbody>
            </table>
          </div>
        </Card>
      </div>
    </>
  );
}

const SERII: Metoda[] = ["factori", "knn", "hibrid"];

function PeUtilizatori({ ev }: { ev: Evaluare }) {
  const { grupe, histograma, zero } = useMemo(() => {
    const n = ev.perUtilizator.userId.length;
    const ordine = [...Array(n).keys()].sort((a, b) => ev.perUtilizator.ratinguriTrain[a] - ev.perUtilizator.ratinguriTrain[b]);
    const grupe = [0, 1, 2, 3].map((q) => {
      const membri = ordine.slice(Math.floor((q * n) / 4), Math.floor(((q + 1) * n) / 4));
      const r = membri.map((i) => ev.perUtilizator.ratinguriTrain[i]);
      const rand: Record<string, number | string> = { grupa: `${Math.min(...r)}–${Math.max(...r)}`, utilizatori: membri.length };
      for (const m of METODE) rand[m] = membri.reduce((s, i) => s + ev.perUtilizator.recall[m][i], 0) / membri.length;
      return rand;
    });
    const margini = [0, 0.05, 0.1, 0.2, 0.4, 1.0001];
    const etichete = ["0–5%", "5–10%", "10–20%", "20–40%", "≥ 40%"];
    const histograma = etichete.map((eticheta, b) => {
      const rand: Record<string, number | string> = { eticheta: b === 0 ? "0–5%" : eticheta };
      for (const m of SERII) rand[m] = ev.perUtilizator.recall[m].filter((v) => (b === 0 ? v < margini[1] : v >= margini[b] && v < margini[b + 1])).length;
      return rand;
    });
    const zero = Object.fromEntries(METODE.map((m) => [m, ev.perUtilizator.recall[m].filter((v) => v === 0).length / n])) as Record<Metoda, number>;
    return { grupe, histograma, zero };
  }, [ev]);

  const legenda = SERII.map((m) => ({ nume: NUME_METODA[m], culoare: CULOARE_METODA[m] }));
  return (
    <>
      <h2 className="sectiune-titlu">La cine funcționează bine și la cine nu</h2>
      <div className="grila grila-2">
        <Card titlu="Recall@10 mediu după activitatea utilizatorului"
          subtitlu="Utilizatorii de test, împărțiți în patru grupe egale după numărul de ratinguri din antrenare.">
          <Legenda elemente={legenda} />
          <div className="grafic">
            <ResponsiveContainer>
              <BarChart data={grupe} margin={{ top: 8, right: 8, left: 0, bottom: 20 }} barGap={2}>
                <CartesianGrid vertical={false} stroke={GRILA} />
                <XAxis dataKey="grupa" {...axa} label={{ value: "ratinguri în antrenare", position: "insideBottom", offset: -14, fill: "#5c5c5c", fontSize: 13 }} />
                <YAxis {...axa} tickFormatter={procentAxa} width={44} />
                <Tooltip cursor={{ fill: "rgba(0,0,0,0.04)" }} content={<TooltipSimplu format={(v) => procent(v)} titlu={(l) => `${l} ratinguri`} />} />
                {SERII.map((m) => <Bar key={m} dataKey={m} name={NUME_METODA[m]} fill={CULOARE_METODA[m]} radius={[4, 4, 0, 0]} maxBarSize={28} />)}
              </BarChart>
            </ResponsiveContainer>
          </div>
          <p className="mic">
            Recall-ul scade pentru utilizatorii foarte activi: ei au zeci de filme apreciate în test și doar 10 locuri în listă.
            Modelul care învață rămâne primul în toate cele patru grupe.
          </p>
        </Card>
        <Card titlu="Distribuția Recall@10 pe utilizatori" subtitlu="Câți utilizatori au fiecare nivel de recall.">
          <Legenda elemente={legenda} />
          <div className="grafic">
            <ResponsiveContainer>
              <BarChart data={histograma} margin={{ top: 8, right: 8, left: 0, bottom: 20 }} barGap={2}>
                <CartesianGrid vertical={false} stroke={GRILA} />
                <XAxis dataKey="eticheta" {...axa} label={{ value: "Recall@10 al utilizatorului", position: "insideBottom", offset: -14, fill: "#5c5c5c", fontSize: 13 }} />
                <YAxis {...axa} width={40} allowDecimals={false} domain={[0, (max: number) => Math.ceil(max / 100) * 100]} tickCount={5} />
                <Tooltip cursor={{ fill: "rgba(0,0,0,0.04)" }} content={<TooltipSimplu format={(v) => `${v} utilizatori`} titlu={(l) => `Recall ${l}`} />} />
                {SERII.map((m) => <Bar key={m} dataKey={m} name={NUME_METODA[m]} fill={CULOARE_METODA[m]} radius={[4, 4, 0, 0]} maxBarSize={28} />)}
              </BarChart>
            </ResponsiveContainer>
          </div>
          <p className="mic">
            Utilizatori fără nicio recomandare nimerită: {SERII.map((m) => `${NUME_METODA[m]} ${procent(zero[m], 0)}`).join(" · ")}.
          </p>
        </Card>
      </div>
    </>
  );
}

function ExplorareDate({ st }: { st: Statistici }) {
  const genuri = st.genuri.map(([gen, filme, ratinguri, aprecieri]) => ({ gen, filme, ratinguri, aprecieri }));
  return (
    <>
      <h2 className="sectiune-titlu">Explorarea datelor</h2>
      <div className="grila grila-3">
        <Card titlu="Distribuția notelor" subtitlu={`${numar(st.aprecieri)} aprecieri (≥ 4★) din ${numar(st.ratinguri)} ratinguri.`}>
          <div className="grafic">
            <ResponsiveContainer>
              <BarChart data={st.distributieRatinguri.map(([r, n]) => ({ rating: r.toFixed(1).replace(".", ","), n, apreciere: r >= 4 }))} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
                <CartesianGrid vertical={false} stroke={GRILA} />
                <XAxis dataKey="rating" {...axa} />
                <YAxis {...axa} width={52} tickFormatter={(v: number) => `${v / 1000}k`} />
                <Tooltip cursor={{ fill: "rgba(0,0,0,0.04)" }} content={<TooltipSimplu format={(v) => numar(v)} titlu={(l) => `${l}★`} />} />
                <Bar dataKey="n" name="Ratinguri" radius={[4, 4, 0, 0]}>
                  {st.distributieRatinguri.map(([r]) => <Cell key={r} fill={r >= 4 ? CULOARE_METODA.factori : "#b9bec6"} />)}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
          <Legenda elemente={[{ nume: "apreciere (≥ 4★)", culoare: CULOARE_METODA.factori }, { nume: "sub 4★", culoare: "#b9bec6" }]} />
        </Card>
        <Card titlu="Activitatea utilizatorilor" subtitlu={`Câte ratinguri are fiecare utilizator (mediana: ${st.medianaPeUtilizator}).`}>
          <div className="grafic">
            <ResponsiveContainer>
              <BarChart data={st.ratinguriPeUtilizator.map(([interval, n]) => ({ interval, n }))} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
                <CartesianGrid vertical={false} stroke={GRILA} />
                <XAxis dataKey="interval" {...axa} interval={0} angle={-35} textAnchor="end" height={60} tick={{ fontSize: 12 }} />
                <YAxis {...axa} width={40} />
                <Tooltip cursor={{ fill: "rgba(0,0,0,0.04)" }} content={<TooltipSimplu format={(v) => `${v} utilizatori`} titlu={(l) => `${l} ratinguri`} />} />
                <Bar dataKey="n" name="Utilizatori" fill={NEUTRU} radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
        <Card titlu="Genurile" subtitlu="Aprecieri pe gen (un film poate avea mai multe genuri).">
          <div className="grafic inalt">
            <ResponsiveContainer>
              <BarChart data={genuri} layout="vertical" margin={{ top: 0, right: 16, left: 8, bottom: 0 }}>
                <CartesianGrid horizontal={false} stroke={GRILA} />
                <XAxis type="number" {...axa} tickFormatter={(v: number) => `${v / 1000}k`} />
                <YAxis type="category" dataKey="gen" {...axa} width={92} interval={0} tick={{ fontSize: 12 }} />
                <Tooltip cursor={{ fill: "rgba(0,0,0,0.04)" }} content={<TooltipGen />} />
                <Bar dataKey="aprecieri" name="Aprecieri" fill={CULOARE_METODA.factori} radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>
    </>
  );
}

function TooltipGen({ active, payload }: { active?: boolean; payload?: { payload: { gen: string; filme: number; ratinguri: number; aprecieri: number } }[] }) {
  if (!active || !payload?.length) return null;
  const d = payload[0].payload;
  return (
    <div className="tooltip">
      <div className="t-titlu">{d.gen}</div>
      <div>{numar(d.filme)} filme · {numar(d.ratinguri)} ratinguri</div>
      <div><b>{numar(d.aprecieri)}</b> aprecieri ({procent(d.aprecieri / d.ratinguri, 0)} din ratinguri)</div>
    </div>
  );
}

function CumFunctioneaza({ ev, st }: { ev: Evaluare; st: Statistici }) {
  const f = ev.factori;
  return (
    <>
      <h2 className="sectiune-titlu">Cum funcționează</h2>
      <Card>
        <div className="pipeline">
          <div className="pas"><h3>Date</h3><p>{numar(st.ratinguri)} ratinguri (0,5–5★) de la {st.utilizatori} utilizatori; genurile a {numar(st.filme)} filme.</p></div>
          <div className="sageata" aria-hidden>→</div>
          <div className="pas"><h3>Aprecieri</h3><p>Rating ≥ 4★ = apreciere. Matrice rară utilizator × film.</p></div>
          <div className="sageata" aria-hidden>→</div>
          <div className="pas ramuri">
            <div><h3>KNN item-based</h3><p>15 vecini per film, după similaritatea cosinus.</p></div>
            <div><h3>Genuri</h3><p>Profil de genuri, similaritate cosinus.</p></div>
            <div className="cheie"><h3>Factori latenți (ALS)</h3><p>Învață {f.numar_factori} stiluri pentru fiecare om, film și gen.</p></div>
          </div>
          <div className="sageata" aria-hidden>→</div>
          <div className="pas"><h3>Scor</h3><p>Hibrid: α · KNN + (1 − α) · genuri, cu α = {ev.alpha}. Factori: preferința prezisă x<sub>u</sub> · y<sub>f</sub>.</p></div>
          <div className="sageata" aria-hidden>→</div>
          <div className="pas"><h3>Top 10</h3><p>Fără filmele deja văzute; la egalitate decide popularitatea.</p></div>
        </div>
        <div className="pasi-metodologie">
          <div><h3>Split per utilizator, în timp</h3><p>Pentru fiecare om, primele 80% din ratinguri sunt antrenare ({numar(ev.ratinguriTrain)}), ultimele 20% sunt test ({numar(ev.ratinguriTest)}). Prezicem viitorul.</p></div>
          <div><h3>Validare separată</h3><p>Antrenarea se împarte din nou 80/20. Pe validare se aleg α (pas 0,1) și k, λ și numărul de iterații pentru factori.</p></div>
          <div><h3>Test folosit o singură dată</h3><p>Metricile de pe pagină vin din evaluarea pe test a {ev.utilizatoriEvaluati} utilizatori, cu hiperparametrii deja fixați.</p></div>
          <div><h3>Metrici</h3><p>Recall@10: proporția filmelor apreciate în viitor care apar în top 10. Precizie@10: câte din 10 sunt nimerite. Acoperire: diversitatea catalogului.</p></div>
        </div>
      </Card>
    </>
  );
}
