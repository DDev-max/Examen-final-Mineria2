"""
Presentación en Streamlit del notebook `notebook_groceries.ipynb`
Grupo #2 · Minería de Datos II · Colegio Universitario de Cartago

Muestra el mismo proceso del notebook, en el mismo orden y con los mismos resultados.
Ejecutar:  streamlit run app.py
"""
import contextlib
import io
import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import pipeline_groceries as pg
from pipeline_groceries import CATEGORIAS, AssociationMiner, PipelineEDA, PipelineGroceries

warnings.filterwarnings("ignore")
plt.show = lambda *a, **k: None          # los gráficos se capturan, no se abren ventanas

BASE = Path(__file__).parent
RUTA_DATOS = BASE / "data" / "RA_groceries.csv"

st.set_page_config(page_title="Reglas de asociación · RA_groceries", page_icon="🛒",
                   layout="wide", initial_sidebar_state="expanded")

# ============================================================================
# ESTILOS (tonos claros)
# ============================================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp { font-family: 'Inter', sans-serif; }
.stApp { background: #F6F8FB; }
#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1180px; }

section[data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid #E3E9F1; }
section[data-testid="stSidebar"] .block-container { padding-top: 1.5rem; }
.brand { display:flex; align-items:center; gap:.7rem; margin-bottom:1.2rem; }
.brand .logo { width:42px; height:42px; border-radius:12px; display:flex; align-items:center;
  justify-content:center; font-size:1.3rem; background:linear-gradient(135deg,#2E5D8C,#1FA38A); }
.brand .t1 { font-weight:700; color:#1F2A37; line-height:1.15; font-size:.98rem; }
.brand .t2 { color:#6B7A8F; font-size:.75rem; }
.side-note { color:#6B7A8F; font-size:.78rem; line-height:1.5; }
.side-note b { color:#1F2A37; }

.page-title { font-size:1.9rem; font-weight:800; color:#1F2A37; margin:0 0 .15rem 0; letter-spacing:-.02em; }
.page-sub { color:#6B7A8F; font-size:1rem; margin-bottom:1.2rem; }

.hero { background:linear-gradient(120deg,#EAF2FB 0%,#E4F6F1 100%); border:1px solid #DCE8F3;
  border-radius:20px; padding:2.2rem 2.4rem; margin-bottom:1.5rem; }
.hero .eyebrow { color:#2E5D8C; font-weight:700; font-size:.78rem; letter-spacing:.12em; text-transform:uppercase; }
.hero h1 { font-size:2.1rem; font-weight:800; margin:.4rem 0 .6rem 0; color:#1F2A37; line-height:1.2; }
.hero p { color:#44546A; font-size:1.02rem; max-width:820px; margin:0; line-height:1.55; }
.hero .team { margin-top:1.2rem; color:#6B7A8F; font-size:.82rem; }

.card { background:#FFFFFF; border:1px solid #E3E9F1; border-radius:16px; padding:1.1rem 1.3rem;
  box-shadow:0 1px 2px rgba(31,42,55,.04); margin-bottom:.9rem; }
.card h4 { margin:0 0 .3rem 0; color:#1F2A37; font-size:1rem; font-weight:700; }
.card p { color:#44546A; font-size:.92rem; line-height:1.55; margin:0; }
.card .num { display:inline-block; min-width:30px; text-align:center; padding:.1rem .5rem; margin-right:.5rem;
  border-radius:8px; background:#EAF2FB; color:#2E5D8C; font-weight:800; font-size:.85rem; }

.paso { display:flex; align-items:center; gap:.6rem; margin:1.6rem 0 .6rem 0; }
.paso .badge { background:#2E5D8C; color:#fff; font-weight:700; font-size:.78rem; padding:.2rem .6rem;
  border-radius:8px; }
.paso .nm { color:#1F2A37; font-weight:700; font-size:1.15rem; }

div[data-testid="stCode"] { border:1px solid #E3E9F1; border-radius:12px; }
div[data-testid="stDataFrame"] { border:1px solid #E3E9F1; border-radius:12px; overflow:hidden; }
div[data-testid="stImage"] img, .stPyplot img { border:1px solid #E3E9F1; border-radius:14px; background:#fff; padding:.4rem; }
div[data-testid="stExpander"] { background:#fff; border:1px solid #E3E9F1; border-radius:12px; }
.foot { text-align:center; color:#9AA7B8; font-size:.78rem; margin-top:2.5rem; }
</style>
""", unsafe_allow_html=True)


# ============================================================================
# EJECUCIÓN DEL NOTEBOOK (mismas celdas, mismo orden; no escribe archivos)
# ============================================================================
class Registro:
    """Lista ordenada de lo que mostró una celda: ("txt", texto) | ("df", tabla) | ("fig", figura)."""

    def __init__(self):
        self.bloques = []

    def run(self, fn, *args, grafico_primero=False, **kwargs):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            res = fn(*args, **kwargs)
        figuras = [("fig", plt.figure(n)) for n in plt.get_fignums()]
        plt.close("all")
        texto = Registro()
        texto.txt(buf.getvalue())
        # Se respeta el orden en que el método muestra las cosas (gráfico y luego texto, o al revés)
        self.bloques += (figuras + texto.bloques) if grafico_primero else (texto.bloques + figuras)
        return res

    def txt(self, t):
        t = t.strip("\n")
        if t.strip():
            self.bloques.append(("txt", t))

    def df(self, d):
        self.bloques.append(("df", d))


def ejecutar_notebook():
    R = {}

    def nuevo(clave):
        R[clave] = Registro()
        return R[clave]

    # ---------------- 2. Carga y comprensión de los datos ----------------
    pipeline = PipelineEDA(str(RUTA_DATOS))
    r = nuevo("2.head"); r.df(pipeline.df.head())
    r = nuevo("2.analizar"); r.run(pipeline.analizar)

    # ---------------- 3. Preprocesamiento ----------------
    r = nuevo("3.1"); r.run(pipeline.tratar_nulos); r.run(pipeline.ver_nulos)
    r = nuevo("3.2"); r.run(pipeline.ver_duplicados)
    r = nuevo("3.3"); r.run(pipeline.normalizar_texto)
    r = nuevo("3.4"); r.df(r.run(pipeline.buscar_nombres_parecidos, umbral=0.80))
    r = nuevo("3.5"); r.run(pipeline.corregir_canastas); r.run(pipeline.validar_cantidad)
    r = nuevo("3.6"); r.run(pipeline.convertir_tipos)
    r = nuevo("3.7"); r.run(pipeline.ver_outliers)
    r = nuevo("3.8"); r.run(pipeline.ver_canastas_unitarias)
    r = nuevo("3.9"); r.run(pipeline.resumen_limpieza)

    # ---------------- 4. Análisis exploratorio ----------------
    r = nuevo("4.eda")                                    # pipeline.eda()
    r.run(pipeline.resumen_general)
    r.run(pipeline.graficar_distribuciones)
    r.run(pipeline.top_productos, grafico_primero=True)
    r.run(pipeline.cobertura_soporte)
    r.run(pipeline.graficar_coocurrencia)

    def concentracion():
        frecuencias = pipeline.frecuencias()
        acumulado = frecuencias.cumsum() / frecuencias.sum()
        for pct in (0.5, 0.8):
            print(f"{int((acumulado >= pct).values.argmax()) + 1} productos reúnen el {pct:.0%} "
                  f"de las unidades vendidas (de {len(frecuencias)})")
        print(f"Productos presentes en menos del 0,5 % de las canastas: "
              f"{(frecuencias / len(pipeline.df) < 0.005).sum()}")
    r = nuevo("4.conc"); r.run(concentracion)

    # ---------------- 4.1 Paso de los datos limpios al modelado ----------------
    modelo = PipelineGroceries(limpieza=pipeline, min_support=0.005, min_confidence=0.3,
                               min_lift=1.0, max_len=4, algoritmo="fpgrowth").ejecutar()
    r = nuevo("4.1")
    r.txt(f"{len(modelo.transacciones):,} canastas | {len(modelo.soporte_productos)} productos | "
          f"{len(modelo.reglas)} reglas")

    # ---------------- 5. Modelado ----------------
    r = nuevo("5.1")
    miner_cmp = AssociationMiner(modelo.transacciones)
    comparacion = miner_cmp.comparar_algoritmos(min_support=0.005, max_len=4, repeticiones=3)
    r.df(comparacion)
    t = comparacion.set_index("algoritmo")["tiempo_promedio_s"]
    r.txt(f"Eclat fue {t['apriori'] / t['eclat']:.1f} veces más rápido que Apriori "
          f"y {t['fpgrowth'] / t['eclat']:.1f} veces más rápido que FP-Growth en esta ejecución.")

    r = nuevo("5.2")
    calibracion = AssociationMiner(modelo.transacciones).calibrar_umbrales(
        soportes=(0.01, 0.005, 0.003), confianzas=(0.3, 0.4, 0.5), max_len=4)
    r.df(calibracion.pivot(index="soporte_min", columns="confianza_min", values="reglas")
         .rename_axis(index="soporte mínimo", columns="confianza mínima"))

    r = nuevo("5.3")
    reglas = modelo.reglas
    cols = ["antecedente", "consecuente", "soporte", "confianza", "lift"]
    tam = (reglas["antecedentes"].map(len) + reglas["consecuentes"].map(len)).value_counts().sort_index()
    r.txt(f"Total de reglas: {len(reglas)}\n"
          f"Reglas por cantidad de productos: {tam.to_dict()}\n"
          f"Reglas con lift > 2: {(reglas['lift'] > 2).sum()} | lift > 3: {(reglas['lift'] > 3).sum()} | "
          f"confianza >= 50%: {(reglas['confianza'] >= 0.5).sum()}\n"
          f"Reglas cuyo consecuente es whole milk u other vegetables: "
          f"{reglas['consecuente'].isin(['whole milk', 'other vegetables']).mean():.1%}")
    r.txt("Top 8 por lift:")
    r.df(reglas.sort_values("lift", ascending=False)[cols].head(8).round(3))
    r.txt("Top 5 por confianza:")
    r.df(reglas.sort_values("confianza", ascending=False)[cols].head(5).round(3))
    r.txt("Top 5 por soporte:")
    r.df(reglas.sort_values("soporte", ascending=False)[cols].head(5).round(3))
    r = nuevo("5.3.fig")
    r.run(modelo.minero.graficar_dispersion)
    r.run(modelo.minero.graficar_top_reglas, 10, "lift")

    # ---------------- 6. Sistema de recomendación ----------------
    r = nuevo("6")
    for carrito in [["yogurt", "whole milk"], ["root vegetables", "citrus fruit"], ["sausage"], ["bottled beer"]]:
        r.txt(f"Carrito: {carrito}")
        r.df(modelo.recomendar(carrito, n=4).round(3))
    try:
        modelo.recomendar(["yogur"])
    except KeyError as e:
        r.txt(f"Error controlado: {e}")

    # ---------------- 7. Evaluación del recomendador ----------------
    r = nuevo("7")
    evaluacion = modelo.evaluar_recomendador(test_size=0.2, n=5, seed=42)
    r.df(evaluacion)
    otras = pd.DataFrame({f"semilla {s}": modelo.evaluar_recomendador(seed=s)["valor"].values
                          for s in (1, 7, 123)}, index=evaluacion["metrica"])
    r.df(otras)

    # ---------------- 8. Estrategias de negocio ----------------
    r = nuevo("8")
    r.df(modelo.asesor.resumen(n=5).round(3))

    # ---------------- 9. Extra: reglas a nivel de categoría ----------------
    r = nuevo("9")
    r.df(pd.DataFrame({"categoría": list(CATEGORIAS), "productos": [len(v) for v in CATEGORIAS.values()]}))
    reglas_cat = modelo.reglas_por_categoria(min_support=0.03, min_confidence=0.3, max_len=3)
    r.txt(f"Reglas entre categorías: {len(reglas_cat)} | lift máximo: {reglas_cat['lift'].max():.2f} | "
          f"con lift > 1,5: {(reglas_cat['lift'] > 1.5).sum()}")
    r.df(reglas_cat.sort_values("lift", ascending=False)[cols].head(8).round(3))

    # ---------------- 10. Extra: segmentación de canastas ----------------
    r = nuevo("10.1")
    segmentador = modelo.segmentar(k=6)
    evaluacion_k = segmentador.evaluar_k(2, 10)
    r.df(evaluacion_k)
    r.run(segmentador.graficar_k, evaluacion_k)
    for k in (5, 6):
        r.txt(f"Estabilidad con k={k} (índice de Rand ajustado entre 10 semillas): "
              f"{segmentador.estabilidad(k):.3f}")

    r = nuevo("10.2")
    r.df(segmentador.perfil())
    r.run(segmentador.graficar_pca)

    r = nuevo("10.3")
    lineas = []
    for carrito in [["whole milk", "yogurt"], ["bottled beer", "red/blush wine"],
                    ["sausage", "soda", "rolls/buns"], ["beef", "onions", "root vegetables"]]:
        lineas.append(f"{carrito} -> {segmentador.predecir(carrito)['segmento']}")
    r.txt("\n".join(lineas))

    return R


# ============================================================================
# UTILIDADES
# ============================================================================
def html(s: str):
    st.markdown("\n".join(l.strip() for l in s.splitlines()), unsafe_allow_html=True)


def encabezado(titulo, sub=""):
    html(f'<div class="page-title">{titulo}</div><div class="page-sub">{sub}</div>')


@st.cache_data(show_spinner=False)
def celdas_notebook():
    try:
        nb = json.loads((BASE / "notebook_groceries.ipynb").read_text(encoding="utf-8"))
        return [("".join(c["source"]), c["cell_type"]) for c in nb["cells"]]
    except Exception:
        return []


def codigo(*indices):
    """Muestra el código exacto de las celdas del notebook que producen este paso."""
    celdas = celdas_notebook()
    fuentes = [celdas[i][0] for i in indices if i < len(celdas) and celdas[i][1] == "code"]
    if fuentes:
        with st.expander("Ver código del notebook"):
            st.code("\n\n".join(fuentes), language="python")


@st.cache_resource(show_spinner="Ejecutando el notebook paso a paso (unos 30 segundos, solo la primera vez)…")
def resultados():
    return ejecutar_notebook()


def mostrar(registro):
    """Muestra, en orden, lo que el notebook imprime, tabula o grafica."""
    for tipo, contenido in registro.bloques:
        if tipo == "txt":
            lineas = contenido.count("\n") + 1
            st.code(contenido, language=None, height=380 if lineas > 22 else "content")
        elif tipo == "df":
            st.dataframe(contenido, width="stretch")
        elif tipo == "fig":
            st.pyplot(contenido, width="content")


def paso(num, titulo):
    html(f'<div class="paso"><span class="badge">{num}</span><span class="nm">{titulo}</span></div>')


R = resultados()

# ============================================================================
# NAVEGACIÓN (mismas secciones del notebook)
# ============================================================================
PAGINAS = [
    "Inicio",
    "1. Arquitectura del pipeline",
    "2. Carga y comprensión de los datos",
    "3. Preprocesamiento",
    "4. Análisis exploratorio",
    "5. Modelado",
    "6. Sistema de recomendación",
    "7. Evaluación del recomendador",
    "8. Estrategias de negocio",
    "9. Extra: reglas por categoría",
    "10. Extra: segmentación de canastas",
    "Hallazgos del negocio",
]

with st.sidebar:
    html("""
    <div class="brand"><div class="logo">🛒</div>
    <div><div class="t1">Reglas de asociación</div><div class="t2">RA_groceries · Grupo #2</div></div></div>
    """)
    pagina = st.radio("Navegación", PAGINAS, label_visibility="collapsed")
    st.divider()
    html("""
    <div class="side-note"><b>Minería de Datos II · BD-162</b><br>
    Colegio Universitario de Cartago<br>IIIC-2026</div>
    """)


# ============================================================================
# PÁGINAS
# ============================================================================
def pagina_inicio():
    html("""
    <div class="hero">
      <div class="eyebrow">Examen final · Grupo 2 – Minería de datos II</div>
      <h1>Reglas de asociación y estrategias de negocio: dataset RA_groceries</h1>
      <p>Análisis de reglas de asociación y propuesta de decisiones estratégicas para el negocio, con un flujo de datos
      automatizado mediante un pipeline con programación orientada a objetos. Se utilizó la metodología CRISP-DM.</p>
      <div class="team">Coto Guevara Roberto · Montoya Leiva Roberto · Poveda Sánchez Claudio David ·
      Rojas Navarro Víctor Hugo · Solano Solís Kendall Josué</div>
    </div>
    """)
    st.markdown("#### Objetivos")
    c = st.columns(2)
    objetivos = ["Identificar los productos que se compran juntos", "Conocer los tipos de compra que hacen los clientes",
                 "Sugerir productos al cliente", "Proponer estrategias de ubicación en tienda"]
    for i, o in enumerate(objetivos):
        with c[i % 2]:
            html(f'<div class="card"><p><span class="num">{i + 1}</span>{o}</p></div>')
    st.markdown("#### Contenido del notebook")
    for p in PAGINAS[1:]:
        num, _, nombre = p.partition(". ")
        if not nombre:
            num, nombre = "★", p
        html(f'<div class="card" style="padding:.7rem 1.1rem;margin-bottom:.5rem"><p><span class="num">{num}</span>{nombre}</p></div>')


def pagina_arquitectura():
    encabezado("1. Arquitectura del pipeline orientado a objetos",
               "Todo el código vive en pipeline_groceries.py; el notebook solo lo importa y lo ejecuta.")
    clases = [l.strip(" -") for l in (pg.__doc__ or "").splitlines() if l.strip().startswith("- ")]
    c = st.columns(2)
    for i, linea in enumerate(clases):
        nombre, _, desc = linea.partition(":")
        with c[i % 2]:
            html(f'<div class="card"><h4>{nombre.strip()}</h4><p>{desc.strip()}</p></div>')
    codigo(2)


def pagina_carga():
    encabezado("2. Carga y comprensión de los datos")
    paso("2", "Primeras filas del dataset")
    mostrar(R["2.head"]); codigo(4)
    paso("2", "Información general (pipeline.analizar)")
    mostrar(R["2.analizar"]); codigo(5)


def pagina_preproceso():
    encabezado("3. Preprocesamiento")
    pasos = [("3.1", "Valores nulos", "3.1", 7), ("3.2", "Duplicados", "3.2", 9),
             ("3.3", "Texto de los productos", "3.3", 11), ("3.4", "Nombres parecidos", "3.4", 13),
             ("3.5", "Estructura de las canastas", "3.5", 15), ("3.6", "Tipos de datos", "3.6", 17),
             ("3.7", "Canastas atípicas (tamaño)", "3.7", 19), ("3.8", "Canastas de un solo producto", "3.8", 21),
             ("3.9", "Resultado de la limpieza", "3.9", 23)]
    for num, titulo, clave, celda in pasos:
        paso(num, titulo)
        mostrar(R[clave])
        codigo(celda)


def pagina_eda():
    encabezado("4. Análisis exploratorio")
    mostrar(R["4.eda"]); codigo(25)
    mostrar(R["4.conc"]); codigo(26)
    paso("4.1", "Paso de los datos limpios al modelado")
    mostrar(R["4.1"]); codigo(28)


def pagina_modelado():
    encabezado("5. Modelado: itemsets frecuentes y reglas de asociación")
    paso("5.1", "Comparación de algoritmos"); mostrar(R["5.1"]); codigo(30)
    paso("5.2", "Calibración de los umbrales"); mostrar(R["5.2"]); codigo(32)
    paso("5.3", "Reglas obtenidas"); mostrar(R["5.3"]); mostrar(R["5.3.fig"]); codigo(34, 35)


def pagina_recomendador():
    encabezado("6. Sistema de recomendación")
    mostrar(R["6"]); codigo(37, 38)


def pagina_evaluacion():
    encabezado("7. Evaluación del recomendador")
    mostrar(R["7"]); codigo(40)


def pagina_estrategias():
    encabezado("8. Estrategias de negocio")
    mostrar(R["8"]); codigo(42)


def pagina_categorias():
    encabezado("9. Extra: reglas a nivel de categoría")
    mostrar(R["9"]); codigo(44)


def pagina_clustering():
    encabezado("10. Extra: segmentación de canastas (clustering)")
    paso("10.1", "Elección del número de segmentos"); mostrar(R["10.1"]); codigo(46)
    paso("10.2", "Perfil de los segmentos"); mostrar(R["10.2"]); codigo(48)
    paso("10.3", "Predicción: ¿a qué segmento pertenece un carrito?"); mostrar(R["10.3"]); codigo(50)


def pagina_hallazgos():
    encabezado("Hallazgos del negocio")
    celdas = celdas_notebook()
    texto = celdas[52][0].split("\n", 1)[1].strip() if len(celdas) > 52 else ""
    with st.container(border=True):
        st.markdown(texto)


{
    "Inicio": pagina_inicio,
    "1. Arquitectura del pipeline": pagina_arquitectura,
    "2. Carga y comprensión de los datos": pagina_carga,
    "3. Preprocesamiento": pagina_preproceso,
    "4. Análisis exploratorio": pagina_eda,
    "5. Modelado": pagina_modelado,
    "6. Sistema de recomendación": pagina_recomendador,
    "7. Evaluación del recomendador": pagina_evaluacion,
    "8. Estrategias de negocio": pagina_estrategias,
    "9. Extra: reglas por categoría": pagina_categorias,
    "10. Extra: segmentación de canastas": pagina_clustering,
    "Hallazgos del negocio": pagina_hallazgos,
}[pagina]()

html('<div class="foot">Grupo #2 · Minería de Datos II (BD-162) · Colegio Universitario de Cartago · Profesor: Ronald Córdoba Vega</div>')