// La fecha fija hace que armarlo dos veces de el mismo archivo. La huella de las fuentes
// la escribe build.py, y report_test la busca en el PDF versionado.
#set document(
  title: "TinyLLM: un motor de inferencia y un servidor en C++ y CUDA",
  author: "Diego Lewensztain",
  keywords: ("fuentes $fuentes$",),
  date: datetime(year: 2026, month: 12, day: 18),
)
#set page(paper: "a4", margin: (x: 2cm, top: 2.2cm, bottom: 2cm), numbering: "1")
#set text(lang: "es", size: 10pt)
#set par(justify: true, leading: 0.62em)
#show raw: set text(size: 0.98em)
#show raw.where(block: true): block.with(fill: luma(245), inset: 8pt, radius: 3pt, width: 100%)
#show link: set text(fill: rgb("#1f5fa8"))
#show heading.where(level: 1): it => { pagebreak(weak: true); set text(size: 17pt); block(above: 0pt, below: 14pt, it) }
#show heading.where(level: 2): it => { set text(size: 12.5pt); block(above: 18pt, below: 9pt, it) }
#show heading.where(level: 3): it => { set text(size: 10.5pt); block(above: 13pt, below: 7pt, it) }
#set table(inset: 4.5pt, stroke: (x, y) => (bottom: if y == 0 { 0.8pt + luma(90) } else { 0.4pt + luma(210) }))
#show table: set text(size: 8pt)
#show table: set par(justify: false)
#show table.cell.where(y: 0): set text(weight: "bold")
// Una tabla se parte entre dos paginas solo si es larga.
#show figure.where(kind: table): it => layout(page => {
  let body = align(left, it.body)
  block(width: 100%, breakable: measure(block(width: page.width, body)).height > 9cm, body)
})
#show figure.where(kind: image): set block(breakable: false)
#show figure.caption: set text(size: 8.5pt, fill: luma(80))
#set figure(numbering: none, supplement: none)
#set image(width: 72%)
#let horizontalrule = line(length: 100%, stroke: 0.5pt + luma(180))

#align(center)[
  #v(5cm)
  #text(size: 24pt, weight: "bold")[TinyLLM]
  #v(4pt)
  #text(size: 14pt)[Un motor de inferencia y un servidor para un modelo de lenguaje pequeño, en C++ y CUDA]
  #v(1.2cm)
  #text(size: 11pt)[Diego Lewensztain]
  #v(2pt)
  #text(size: 11pt)[Proyecto final de Computación Concurrente, Paralela y Distribuida (LIA-221)]
  #v(1.2cm)
  #text(size: 10pt, fill: luma(80))[Versión del 18 de diciembre de 2026.]
  #v(6pt)
  #link("https://github.com/Wylewis/cuda-llm-engine")[github.com/Wylewis/cuda-llm-engine]
]
#pagebreak()
#outline(title: [Contenido], depth: 1, indent: 1em)
// Despues del indice, para que su titulo no cuente como un capitulo.
#show heading.where(level: 1): set heading(numbering: "1.")

$body$
