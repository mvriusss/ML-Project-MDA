import { lazy, Suspense, useEffect, useState } from "react";

const PaginaUtilizator = lazy(() => import("./pagini/Utilizator"));
const PaginaCompanie = lazy(() => import("./pagini/Companie"));

type Pagina = "utilizator" | "companie";
const citeste = (): Pagina => (window.location.hash.includes("companie") ? "companie" : "utilizator");

export default function App() {
  const [pagina, setPagina] = useState<Pagina>(citeste);
  useEffect(() => {
    const laSchimbare = () => {
      setPagina(citeste());
      window.scrollTo(0, 0);
    };
    window.addEventListener("hashchange", laSchimbare);
    return () => window.removeEventListener("hashchange", laSchimbare);
  }, []);

  return (
    <>
      <header className="antet">
        <div className="antet-interior">
          <div className="sigla">
            <div className="sigla-semn" aria-hidden>M</div>
            <div>
              Recomandări de filme
              <small>Proiect Machine Learning · MovieLens</small>
            </div>
          </div>
          <nav className="navigare" aria-label="Pagini">
            <a href="#/utilizator" className={pagina === "utilizator" ? "activ" : ""}>Utilizator</a>
            <a href="#/companie" className={pagina === "companie" ? "activ" : ""}>Companie</a>
          </nav>
        </div>
      </header>
      <main>
        <Suspense fallback={<p className="incarcare">Se încarcă…</p>}>
          {pagina === "utilizator" ? <PaginaUtilizator /> : <PaginaCompanie />}
        </Suspense>
      </main>
      <footer className="subsol">
        Date: MovieLens Latest Small (GroupLens). Toate cifrele provin din evaluarea exportată de <code>export_dashboard.py</code>.
      </footer>
    </>
  );
}
