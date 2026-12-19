// La fecha fija hace que armarlo dos veces de el mismo archivo. La huella de las fuentes
// la escribe build.py, y report_test la busca en el PDF versionado.
#set document(
  title: "TinyLLM: un motor de inferencia y un servidor en C++ y CUDA",
  author: "Diego Lewensztain",
  keywords: ("fuentes $fuentes$",),
  date: datetime(year: 2026, month: 12, day: 18),
)
// Todo entra en 25 paginas: letra de 9,5 puntos, margenes de 1,7 cm, los capitulos
// seguidos y las figuras de a dos (eso lo arma build.py).
#set page(paper: "a4", margin: (x: 1.7cm, top: 1.6cm, bottom: 1.7cm), numbering: "1")
#set text(lang: "es", size: 9.5pt)
#set par(justify: true, leading: 0.56em, spacing: 0.8em)
#set list(spacing: 0.55em)
#set enum(spacing: 0.55em)
#show raw: set text(size: 0.98em)
#show raw.where(block: true): block.with(fill: luma(245), inset: 6pt, radius: 3pt, width: 100%)
#show link: set text(fill: rgb("#1f5fa8"))
#show heading.where(level: 1): it => { set text(size: 14pt); block(above: 18pt, below: 9pt, it) }
#show heading.where(level: 2): it => { set text(size: 11pt); block(above: 12pt, below: 6pt, it) }
#show heading.where(level: 3): it => { set text(size: 9.5pt); block(above: 9pt, below: 5pt, it) }
#set table(inset: (x: 4pt, y: 2.8pt), stroke: (x, y) => (bottom: if y == 0 { 0.8pt + luma(90) } else { 0.4pt + luma(210) }))
#show table: set text(size: 7.5pt)
#show table: set par(justify: false, leading: 0.5em)
#show table.cell.where(y: 0): set text(weight: "bold")
// Una tabla se parte entre dos paginas solo si es larga. Se le cambia la regla a la
// figura y no se la reemplaza por un bloque propio: asi, una tabla mas alta que la
// pagina sigue en la siguiente en lugar de encimar sus ultimos renglones.
#let text-width = 21cm - 2 * 1.7cm
#show figure.where(kind: table): it => context {
  set block(breakable: measure(block(width: text-width, it.body)).height > 9cm)
  set align(left)
  it
}
// Un renglon no queda mitad en una pagina y mitad en la otra.
#set table.cell(breakable: false)
#show figure.where(kind: image): set block(breakable: false)
// Una figura sola va arriba o abajo de la pagina y el texto sigue: si quedara donde se
// la nombra, cada una que no entra dejaria media pagina en blanco.
#show figure.where(kind: image): set figure(placement: auto)
#show figure: set block(above: 9pt, below: 9pt)
#show figure.caption: set text(size: 7.5pt, fill: luma(80))
#set figure(numbering: none, supplement: none, gap: 4pt)
// Una figura sola. Las que van de a dos ocupan cada una su mitad.
#set image(width: 64%)
#let horizontalrule = line(length: 100%, stroke: 0.5pt + luma(180))

#align(center, stack(spacing: 7pt,
  text(size: 20pt, weight: "bold")[TinyLLM],
  text(size: 11.5pt)[Un motor de inferencia y un servidor para un modelo de lenguaje pequeño, en C++ y CUDA],
  text(size: 9.5pt)[Diego Lewensztain · Proyecto final de Computación Concurrente, Paralela y Distribuida (LIA-221)],
  text(size: 8.5pt, fill: luma(80))[Versión del 18 de diciembre de 2026 · #link("https://github.com/Wylewis/cuda-llm-engine")[github.com/Wylewis/cuda-llm-engine]],
))
#v(2pt)
#line(length: 100%, stroke: 0.5pt + luma(180))
#[
  #set text(size: 8.5pt)
  #show outline.entry: set block(spacing: 0.5em)
  // El alto hace que el indice se reparta en las tres columnas.
  #block(height: 4.9em, columns(3, gutter: 14pt, outline(title: none, depth: 1)))
]
#line(length: 100%, stroke: 0.5pt + luma(180))
// Despues del indice, para que su numeracion no alcance a otra cosa.
#show heading.where(level: 1): set heading(numbering: "1.")

$body$
