"""Pipeline de reglas de asociación para RA_groceries (examen final, Grupo #2).

Todo el código del proyecto vive en este archivo:
  - PipelineEDA        : carga, limpieza y análisis exploratorio
  - AssociationMiner   : Apriori, FP-Growth, Eclat y reglas de asociación
  - Recommender        : sistema de recomendación basado en reglas
  - AsesorEstrategias  : estrategias de negocio a partir de las reglas
  - ClusterModel       : clustering de canastas (misiones de compra)
  - PipelineGroceries  : orquestador del flujo completo
"""
import contextlib
import io
import math
import os
import random
import time
from collections import Counter
from difflib import SequenceMatcher, get_close_matches
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from mlxtend.frequent_patterns import apriori as _apriori
from mlxtend.frequent_patterns import fpgrowth as _fpgrowth
from mlxtend.preprocessing import TransactionEncoder
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score


class PipelineEDA:
    # Texto que en realidad significa "celda vacía"
    _TEXTO_VACIO = {"", "nan", "none", "null", "na", "n/a", "-"}

    # Se mantienen privadas las propiedades y se crean los get para evitar que sean modificadas
    def __init__(self, ruta_archivo, col_cantidad="Item(s)", prefijo_items="Item "):
        self._ruta_archivo = ruta_archivo
        self._nombre_archivo = os.path.basename(ruta_archivo)
        self._df = pd.read_csv(ruta_archivo)
        self._filas_iniciales = len(self._df)

        # Formato ancho: una fila = un ticket, "Item 1".."Item 32" = productos comprados
        self._col_cantidad = col_cantidad
        self._cols_items = [c for c in self._df.columns if c.startswith(prefijo_items)]
        if not self._cols_items:
            raise ValueError(f"No se encontraron columnas que empiecen con '{prefijo_items}'")
        # Columnas que definen una canasta (el ID de ticket no cuenta, siempre es distinto)
        self._cols_canasta = [self._col_cantidad] + self._cols_items

        self._registro = {}  # cuántas correcciones hizo cada paso de la limpieza
        self._basket_sets = None  # matriz booleana de transacciones
        self._reglas = None

    @property
    def nombre_archivo(self):
        return self._nombre_archivo

    @property
    def df(self):
        return self._df.copy()

    # Imprime cuántas filas se fueron en cada paso
    def _reporte(self, filas_antes):
        print(f"Filas eliminadas: {filas_antes - len(self._df):,}")
        print(f"Filas restantes: {len(self._df):,}")

    # Todos los productos comprados, uno por celda (sin los espacios vacíos)
    def _productos(self):
        return pd.Series(self._df[self._cols_items].values.ravel()).dropna()

    # Cuántos tickets contienen cada producto (en un ticket limpio no hay repetidos)
    def _frecuencias(self):
        return self._productos().value_counts()

    # ----------------- ANALISIS -----------------

    def informacion(self):
        print("=" * 50)
        print("ARCHIVO:", self.nombre_archivo)
        print("=" * 50)

        print("\nINFORMACION GENERAL DEL DATASET:")
        self._df.info()

        print("\n")
        print(self._df[[self._col_cantidad]].describe())

        print("\n")
        print(self._df[self._cols_items].describe().T)

        print("\nDIMENSIONES DEL DATASET:")
        print(f"Filas: {self._df.shape[0]}")
        print(f"Columnas: {self._df.shape[1]}")

    def ver_nulos(self):
        print("\n" + "=" * 50)
        print("ANALISIS DE VALORES NULOS")
        print("=" * 50)

        tabla_nulos = pd.DataFrame({
            "Cantidad de nulos": self._df.isnull().sum(),
            "Porcentaje de nulos": self._df.isnull().mean() * 100
        })

        print("\nTABLA DE VALORES NULOS:")
        print(tabla_nulos)

        total_nulos = self._df[self._cols_items].isnull().sum().sum()

        print("\nESPACIOS VACIOS EN LAS CANASTAS (esperados, un ticket no llena las 32 columnas):")
        print(f"{total_nulos:,} de {self._df[self._cols_items].size:,} celdas "
              f"({total_nulos / self._df[self._cols_items].size:.1%})")

        print("\nNULOS QUE SI SERIAN UN ERROR (ticket sin cantidad o sin primer producto):")
        print(f"{self._col_cantidad}: {self._df[self._col_cantidad].isnull().sum()}")
        print(f"{self._cols_items[0]}: {self._df[self._cols_items[0]].isnull().sum()}")

    def ver_duplicados(self, n=5):
        # OJO: aquí NO se eliminan. El archivo no trae ID de ticket, así que dos filas iguales son dos
        # compras distintas con la misma canasta (ej: dos clientes que solo compraron "soda").
        # Borrarlas bajaría el soporte de los productos más comprados y alteraría confianza y lift.
        duplicadas = self._df.duplicated(subset=self._cols_canasta)
        unitarias = (duplicadas & (self._df[self._col_cantidad] == 1)).sum()

        print(f"Filas duplicadas: {duplicadas.sum():,} ({duplicadas.mean():.1%} de los tickets)")
        print(f"  De ellas, {unitarias:,} son canastas de 1 solo producto")
        print(f"\nCanastas que más se repiten (se CONSERVAN, son tickets distintos):")

        canastas = self._df[self._cols_items].apply(lambda f: " | ".join(sorted(f.dropna())), axis=1)
        print(canastas.value_counts().head(n).to_string())

    def analizar(self):
        self.informacion()
        self.ver_nulos()

    # ----------------- LIMPIEZA -----------------

    def tratar_nulos(self):
        # Los espacios vacíos de Item 2..Item 32 NO se tocan: son parte del formato.
        # Solo se eliminan tickets sin ningún producto, porque no sirven como transacción
        filas_antes = len(self._df)
        sin_productos = self._df[self._cols_items].isnull().all(axis=1)
        self._df = self._df[~sin_productos]
        self._registro["Tickets sin productos eliminados"] = int(sin_productos.sum())

        print(f"Tickets sin productos eliminados: {sin_productos.sum():,}")
        print(f"Espacios vacíos conservados: {self._df[self._cols_items].isnull().sum().sum():,}")
        self._reporte(filas_antes)

    def normalizar_texto(self):
        # Quita espacios sobrantes, deja todo en minúsculas y convierte a vacío el texto tipo "nan" o "-".
        # Si "UHT-milk" y "uht-milk" conviven, para las reglas serían dos productos distintos
        bloque = self._df[self._cols_items]

        def limpiar(valor):
            if pd.isna(valor):
                return np.nan
            texto = " ".join(str(valor).split()).lower()
            return np.nan if texto in self._TEXTO_VACIO else texto

        limpio = bloque.apply(lambda col: col.map(limpiar))
        cambiadas = (bloque.notna() & bloque.ne(limpio)).values

        antes = bloque.values[cambiadas]
        despues = limpio.values[cambiadas]
        self._df[self._cols_items] = limpio
        self._registro["Celdas de texto corregidas"] = int(cambiadas.sum())

        print(f"Celdas corregidas: {cambiadas.sum():,}")
        if cambiadas.any():
            detalle = pd.DataFrame({"Antes": antes, "Después": despues}).fillna("(vacío)")
            print(detalle.value_counts().head(10).to_string())
        print(f"Productos distintos: {self._frecuencias().shape[0]}")

    def buscar_nombres_parecidos(self, umbral=0.80):
        # Solo busca y muestra, NO unifica nada: hay que revisar a mano si es un typo del mismo producto
        # (ej: "wole milk") o dos productos reales parecidos (ej: "frozen fish" y "frozen fruits")
        freq = self._frecuencias()
        filas = []
        for a, b in combinations(sorted(freq.index), 2):
            similitud = SequenceMatcher(None, a, b).ratio()
            if similitud >= umbral:
                filas.append({"Producto A": a, "Producto B": b, "Similitud": round(similitud, 2),
                              "Tickets A": int(freq[a]), "Tickets B": int(freq[b])})

        tabla = pd.DataFrame(filas, columns=["Producto A", "Producto B", "Similitud", "Tickets A", "Tickets B"])
        tabla = tabla.sort_values("Similitud", ascending=False).reset_index(drop=True)
        print(f"Productos revisados: {len(freq)} | Pares con similitud >= {umbral}: {len(tabla)}")
        return tabla

    def corregir_canastas(self):
        # Cada ticket debe tener sus productos pegados a la izquierda (sin huecos) y sin repetir el
        # mismo producto. Un producto repetido contaría doble en el soporte
        bloque = self._df[self._cols_items]
        ancho = len(self._cols_items)
        filas, con_huecos, con_repetidos, repetidos_quitados = [], 0, 0, 0

        for fila in bloque.itertuples(index=False):
            productos = [p for p in fila if pd.notna(p)]
            sin_repetir = list(dict.fromkeys(productos))  # conserva el orden de compra
            con_huecos += any(pd.isna(p) for p in fila[:len(productos)])
            con_repetidos += len(sin_repetir) < len(productos)
            repetidos_quitados += len(productos) - len(sin_repetir)
            filas.append(sin_repetir + [np.nan] * (ancho - len(sin_repetir)))

        self._df[self._cols_items] = pd.DataFrame(filas, index=bloque.index, columns=bloque.columns, dtype=object)
        self._registro["Tickets con huecos corregidos"] = int(con_huecos)
        self._registro["Tickets con productos repetidos"] = int(con_repetidos)

        print(f"Tickets con huecos entre productos: {con_huecos:,}")
        print(f"Tickets con productos repetidos: {con_repetidos:,} ({repetidos_quitados:,} celdas quitadas)")

    def validar_cantidad(self):
        # Item(s) se recalcula SIEMPRE a partir de los productos que de verdad hay en la fila
        real = self._df[self._cols_items].notna().sum(axis=1)
        distintas = self._df[self._col_cantidad].isnull() | (self._df[self._col_cantidad] != real)
        self._df[self._col_cantidad] = real
        self._registro["Cantidades Item(s) corregidas"] = int(distintas.sum())

        print(f"Tickets donde {self._col_cantidad} no coincidía con sus productos: {distintas.sum():,}")
        print(f"Total de productos vendidos: {int(real.sum()):,}")

    def convertir_tipos(self):
        self._df[self._col_cantidad] = self._df[self._col_cantidad].astype("int64")
        if "Ticket" in self._df.columns:
            self._df["Ticket"] = self._df["Ticket"].astype("int64")

        print(f"{self._col_cantidad}: {self._df[self._col_cantidad].dtype}")
        if "Ticket" in self._df.columns:
            print(f"Ticket: {self._df['Ticket'].dtype}")
        print(f"Columnas de productos: {self._df[self._cols_items].dtypes.astype(str).unique().tolist()}")

    def ver_outliers(self):
        # Solo informa, NO elimina: una canasta grande es una compra real, no un error de captura
        tam = self._df[self._col_cantidad]
        q1, q3 = tam.quantile([0.25, 0.75])
        valla = q3 + 1.5 * (q3 - q1)
        fuera = tam > valla

        print(f"Tamaño de canasta: Q1={q1:.0f}, Q3={q3:.0f}, valla superior (IQR)={valla:.0f}")
        print(f"Percentil 99: {tam.quantile(0.99):.0f} | máximo: {tam.max()}")
        print(f"Tickets por encima de la valla: {fuera.sum():,} ({fuera.mean():.1%})")
        print("Se conservan: son compras grandes reales y todos sus productos son válidos.")

    def ver_canastas_unitarias(self, n=5):
        # No se eliminan: no generan reglas por sí solas, pero cuentan en el total de transacciones,
        # que es el denominador del soporte
        unitarias = self._df[self._col_cantidad] == 1
        print(f"Canastas de 1 solo producto: {unitarias.sum():,} ({unitarias.mean():.1%} de los tickets)")
        print("Se conservan para que el soporte se calcule sobre todas las compras.")
        print(f"\nProductos más comprados solos:")
        print(self._df.loc[unitarias, self._cols_items[0]].value_counts().head(n).to_string())

    def resumen_limpieza(self):
        eliminadas = self._filas_iniciales - len(self._df)
        bloque = self._df[self._cols_items]
        presentes = bloque.notna()
        reales = presentes.sum(axis=1)

        print("=" * 50)
        print("RESUMEN DE LIMPIEZA")
        print("=" * 50)
        print(f"Filas iniciales: {self._filas_iniciales:,}")
        print(f"Filas finales: {len(self._df):,}")
        print(f"Eliminadas: {eliminadas:,} ({eliminadas / self._filas_iniciales:.1%})")
        print(f"Espacios vacíos conservados: {(~presentes).sum().sum():,}")
        print(f"Duplicados conservados (tickets distintos): "
              f"{self._df.duplicated(subset=self._cols_canasta).sum():,}")
        print(f"Productos distintos: {self._frecuencias().shape[0]}")

        print("\nCorrecciones realizadas:")
        for paso, cantidad in self._registro.items():
            print(f"  {paso}: {cantidad:,}")

        texto = self._productos()
        verificaciones = {
            "Item(s) coincide con los productos de cada ticket": (self._df[self._col_cantidad] == reales).all(),
            "Todos los tickets tienen al menos un producto": presentes.iloc[:, 0].all(),
            "Productos sin huecos dentro del ticket": (presentes.values[:, :-1] >= presentes.values[:, 1:]).all(),
            "Sin productos repetidos dentro de un ticket": (bloque.nunique(axis=1) == reales).all(),
            "Texto en minúsculas y sin espacios sobrantes": (texto == texto.map(lambda s: " ".join(s.split()).lower())).all(),
        }
        if "Ticket" in self._df.columns:
            verificaciones["Cada ticket tiene un ID único"] = self._df["Ticket"].is_unique

        print("\nVerificaciones:")
        for nombre, ok in verificaciones.items():
            print(f"  [{'OK' if ok else 'ERROR'}] {nombre}")

    def guardar(self, ruta_salida):
        # Los espacios vacíos se guardan como celdas vacías, igual que en el archivo original
        self._df.to_csv(ruta_salida, index=False)
        print(f"Guardado en: {ruta_salida}")

    # ----------------- EDA -----------------

    # Matriz booleana: una fila por ticket, una columna por producto
    def _construir_matriz(self):
        transacciones = [[p for p in fila if pd.notna(p)]
                         for fila in self._df[self._cols_items].itertuples(index=False)]
        codificador = TransactionEncoder()
        matriz = codificador.fit(transacciones).transform(transacciones)
        indice = self._df["Ticket"] if "Ticket" in self._df.columns else np.arange(1, len(self._df) + 1)
        return pd.DataFrame(matriz, columns=codificador.columns_, index=pd.Index(indice, name="Ticket"))

    def resumen_general(self):
        tam = self._df[self._col_cantidad]
        freq = self._frecuencias()

        print("=" * 50)
        print("RESUMEN GENERAL")
        print("=" * 50)
        print(f"Tickets             : {len(self._df):,}")
        print(f"Productos vendidos  : {int(tam.sum()):,}")
        print(f"Productos distintos : {len(freq):,}")
        print(f"Tamaño de canasta   : promedio {tam.mean():.2f} | mediana {tam.median():.0f} | "
              f"desviación {tam.std():.2f} | rango {tam.min()}-{tam.max()}")
        print(f"Canastas de 1 ítem  : {(tam == 1).mean():.1%}")
        print(f"Producto más vendido: {freq.index[0]} ({freq.iloc[0]:,} tickets, {freq.iloc[0] / len(self._df):.1%})")
        print(f"Densidad de la matriz: {tam.sum() / (len(self._df) * len(freq)):.2%} de las combinaciones "
              f"ticket-producto tienen compra")

    def graficar_distribuciones(self):
        tam = self._df[self._col_cantidad]
        conteo = tam.value_counts().sort_index()

        fig, ejes = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw={"width_ratios": [3, 1]})
        ejes[0].bar(conteo.index, conteo.values, color="steelblue")
        ejes[0].axvline(tam.mean(), color="crimson", linestyle="--", label=f"Promedio ({tam.mean():.2f})")
        ejes[0].axvline(tam.median(), color="green", linestyle="--", label=f"Mediana ({tam.median():.0f})")
        ejes[0].set_title("Tamaño de las canastas (productos por ticket)")
        ejes[0].set_xlabel("Productos por ticket")
        ejes[0].set_ylabel("Tickets")
        ejes[0].legend()

        ejes[1].boxplot(tam)
        ejes[1].set_title("Boxplot")
        ejes[1].set_xticks([])
        plt.tight_layout()
        plt.show()

    def top_productos(self, n=15):
        freq = self._frecuencias()
        top = freq.head(n).sort_values()

        plt.figure(figsize=(9, 5.5))
        barras = plt.barh(top.index, top.values, color="teal")
        plt.bar_label(barras, labels=[f"{v / len(self._df):.1%}" for v in top.values], padding=3)
        plt.title(f"Top {n} productos más vendidos (% de tickets que lo contienen)")
        plt.xlabel("Tickets")
        plt.xlim(0, top.max() * 1.15)
        plt.tight_layout()
        plt.show()

        print(f"\nLos {min(n, 8)} productos menos vendidos:")
        print(freq.tail(min(n, 8)).to_string())

    def cobertura_soporte(self, umbrales=(0.001, 0.005, 0.01, 0.02, 0.05)):
        # Sirve para elegir el soporte mínimo: cuántos productos sobreviven con cada umbral
        freq = self._frecuencias()
        total_tickets = len(self._df)
        filas = []
        for umbral in umbrales:
            quedan = freq[freq / total_tickets >= umbral]
            filas.append({
                "Soporte mínimo": umbral,
                "Productos que cumplen": len(quedan),
                "% de los productos": len(quedan) / len(freq) * 100,
                "% de las ventas que cubren": quedan.sum() / freq.sum() * 100,
            })
        tabla = pd.DataFrame(filas).set_index("Soporte mínimo").round(1)
        print("\nPRODUCTOS QUE SOBREVIVEN SEGUN EL SOPORTE MINIMO:")
        print(tabla.to_string())

        acumulado = freq.sort_values(ascending=False).cumsum() / freq.sum() * 100
        plt.figure(figsize=(9, 4.5))
        plt.plot(range(1, len(acumulado) + 1), acumulado.values, color="darkorange")
        plt.axhline(80, color="gray", linestyle=":")
        plt.title("Cola larga: ventas acumuladas por producto")
        plt.xlabel("Productos (de más a menos vendido)")
        plt.ylabel("% acumulado de las ventas")
        plt.tight_layout()
        plt.show()
        return tabla

    def graficar_coocurrencia(self, n=12):
        # Lift entre los n productos más vendidos: > 1 significa que se compran juntos más de lo esperado
        matriz = self._construir_matriz()
        top = matriz.sum().sort_values(ascending=False).head(n).index
        m = matriz[top].astype(int)
        juntos = m.T.dot(m) / len(m)
        lift = juntos / np.outer(m.mean(), m.mean())

        plt.figure(figsize=(10, 8))
        sns.heatmap(lift, mask=np.eye(len(top), dtype=bool), annot=True, fmt=".2f",
                    cmap="coolwarm", center=1)
        plt.title(f"Lift entre los {n} productos más vendidos (1 = sin relación)")
        plt.tight_layout()
        plt.show()

    # Corre todo el EDA de una vez

    def eda(self):
        self.resumen_general()
        self.graficar_distribuciones()
        self.top_productos()
        self.cobertura_soporte()
        self.graficar_coocurrencia()

    # ----------------- SALIDA PARA EL MODELADO -----------------

    def frecuencias(self):
        """Cantidad de tickets que contienen cada producto (de mayor a menor)."""
        return self._frecuencias()

    def transacciones(self):
        """Lista de canastas limpias: una tupla ordenada de productos por ticket."""
        return [tuple(sorted(p for p in fila if pd.notna(p)))
                for fila in self._df[self._cols_items].itertuples(index=False)]


# =====================================================================
# CATEGORÍAS (definidas por el equipo; el dataset no las trae)
# =====================================================================
CATEGORIAS = {
 "Frutas y verduras": ["berries","citrus fruit","grapes","herbs","onions","other vegetables","pip fruit","root vegetables","specialty vegetables","tropical fruit","packaged fruit/vegetables"],
 "Lácteos y huevos": ["butter","butter milk","condensed milk","cream","cream cheese","curd","curd cheese","domestic eggs","hard cheese","margarine","processed cheese","sliced cheese","soft cheese","spread cheese","specialty cheese","uht-milk","whipped/sour cream","whole milk","yogurt"],
 "Carnes y pescado": ["beef","chicken","fish","frankfurter","ham","hamburger meat","liver loaf","meat","meat spreads","organic sausage","pork","sausage","turkey"],
 "Panadería": ["brown bread","white bread","rolls/buns","pastry","semi-finished bread","long life bakery product","zwieback","waffles","cake bar","roll products"],
 "Bebidas sin alcohol": ["bottled water","soda","fruit/vegetable juice","beverages","misc. beverages","cocoa drinks","coffee","instant coffee","tea"],
 "Bebidas alcohólicas": ["bottled beer","canned beer","brandy","liqueur","liquor","liquor (appetizer)","prosecco","red/blush wine","rum","sparkling wine","whisky","white wine"],
 "Despensa y conservas": ["artif. sweetener","baking powder","canned fish","canned fruit","canned vegetables","cereals","flour","honey","jam","ketchup","mayonnaise","mustard","oil","pasta","pickled vegetables","pudding powder","rice","salad dressing","salt","sauces","soups","ready soups","spices","sugar","sweet spreads","syrup","vinegar","instant food products","finished products","organic products","specialty fat","cooking chocolate"],
 "Snacks y dulces": ["candy","chewing gum","chocolate","chocolate marshmallow","nut snack","nuts/prunes","popcorn","salty snack","snack products","specialty bar","specialty chocolate","tidbits","dessert"],
 "Congelados": ["frozen chicken","frozen dessert","frozen fish","frozen fruits","frozen meals","frozen potato products","frozen vegetables","ice cream","potato products"],
 "Limpieza del hogar": ["abrasive cleaner","bathroom cleaner","cleaner","decalcifier","detergent","dish cleaner","house keeping products","kitchen towels","napkins","softener","toilet cleaner","cling film/bags","preservation products"],
 "Cuidado personal y bebé": ["baby cosmetics","baby food","dental care","female sanitary products","hair spray","hygiene articles","make up remover","male cosmetics","skin care","soap","rubbing alcohol"],
 "Mascotas": ["cat food","dog food","pet care"],
 "Hogar y otros": ["bags","shopping bags","candles","cookware","dishes","kitchen utensil","light bulbs","flower (seeds)","flower soil/fertilizer","potted plants","seasonal products","newspapers","photo/film","sound storage medium"],
}
PRODUCTO_A_CAT = {p: c for c, ps in CATEGORIAS.items() for p in ps}


def a_categorias(transacciones):
    """Convierte cada canasta de productos en el conjunto de categorías que contiene."""
    return [tuple(sorted({PRODUCTO_A_CAT[p] for p in t})) for t in transacciones]


def _bits(x):
    return x.bit_count() if hasattr(x, "bit_count") else bin(x).count("1")


# =====================================================================
# MINERÍA DE REGLAS DE ASOCIACIÓN
# =====================================================================
class AssociationMiner:
    """Apriori, FP-Growth y Eclat, y generación de reglas de asociación.

    Apriori y FP-Growth usan mlxtend; Eclat está implementado aquí con listas
    verticales de canastas (bitsets). Las reglas se generan con una función
    propia a partir del soporte de los itemsets, así que funcionan igual con
    cualquiera de los tres algoritmos.
    """

    def __init__(self, transacciones):
        self.transacciones = transacciones
        self.n = len(transacciones)
        self.onehot = None
        self.itemsets = {}
        self.tiempos = {}
        self.reglas = None

    def codificar(self):
        te = TransactionEncoder()
        matriz = te.fit(self.transacciones).transform(self.transacciones)
        self.onehot = pd.DataFrame(matriz, columns=te.columns_)
        return self.onehot

    @staticmethod
    def _a_dict(df):
        return {frozenset(fs): float(s) for s, fs in zip(df["support"], df["itemsets"])}

    def apriori(self, min_support, max_len=None):
        if self.onehot is None:
            self.codificar()
        t0 = time.perf_counter()
        df = _apriori(self.onehot, min_support=min_support, use_colnames=True, max_len=max_len)
        self.tiempos["apriori"] = time.perf_counter() - t0
        self.itemsets["apriori"] = self._a_dict(df)
        return self.itemsets["apriori"]

    def fpgrowth(self, min_support, max_len=None):
        if self.onehot is None:
            self.codificar()
        t0 = time.perf_counter()
        df = _fpgrowth(self.onehot, min_support=min_support, use_colnames=True, max_len=max_len)
        self.tiempos["fpgrowth"] = time.perf_counter() - t0
        self.itemsets["fpgrowth"] = self._a_dict(df)
        return self.itemsets["fpgrowth"]

    def eclat(self, min_support, max_len=None):
        t0 = time.perf_counter()
        n = self.n
        min_count = math.ceil(min_support * n - 1e-9)
        vertical = {}
        for i, canasta in enumerate(self.transacciones):
            bit = 1 << i
            for p in canasta:
                vertical[p] = vertical.get(p, 0) | bit
        base = sorted(((p, m) for p, m in vertical.items() if _bits(m) >= min_count),
                      key=lambda x: (_bits(x[1]), x[0]))
        resultado = {}

        def explorar(prefijo, candidatos):
            for i, (p, mascara) in enumerate(candidatos):
                nuevo = prefijo + (p,)
                resultado[frozenset(nuevo)] = _bits(mascara) / n
                if max_len is None or len(nuevo) < max_len:
                    siguientes = []
                    for p2, m2 in candidatos[i + 1:]:
                        comun = mascara & m2
                        if _bits(comun) >= min_count:
                            siguientes.append((p2, comun))
                    if siguientes:
                        explorar(nuevo, siguientes)

        explorar((), base)
        self.tiempos["eclat"] = time.perf_counter() - t0
        self.itemsets["eclat"] = resultado
        return resultado

    def comparar_algoritmos(self, min_support, max_len=None, repeticiones=3):
        """Ejecuta los tres algoritmos varias veces y compara tiempo y resultados."""
        medias = {"apriori": [], "fpgrowth": [], "eclat": []}
        for _ in range(repeticiones):
            for nombre in medias:
                getattr(self, nombre)(min_support, max_len)
                medias[nombre].append(self.tiempos[nombre])
        referencia = self.itemsets["apriori"]
        filas = []
        for nombre, tiempos in medias.items():
            filas.append({
                "algoritmo": nombre,
                "tiempo_promedio_s": round(sum(tiempos) / len(tiempos), 4),
                "tiempo_min_s": round(min(tiempos), 4),
                "itemsets": len(self.itemsets[nombre]),
                "mismo_resultado_que_apriori": self._iguales(referencia, self.itemsets[nombre]),
            })
        return pd.DataFrame(filas)

    @staticmethod
    def _iguales(a, b, tol=1e-9):
        return a.keys() == b.keys() and all(abs(a[k] - b[k]) < tol for k in a)

    def generar_reglas(self, algoritmo="fpgrowth", min_confidence=0.3, min_lift=1.0):
        """Reglas A -> C con soporte, confianza, lift, leverage y convicción.

        Se conservan las reglas con confianza >= min_confidence y lift > min_lift.
        """
        if algoritmo not in self.itemsets:
            raise ValueError(f"Primero ejecute {algoritmo}(min_support, max_len).")
        its = self.itemsets[algoritmo]
        filas = []
        for conjunto, sup in its.items():
            if len(conjunto) < 2:
                continue
            elementos = list(conjunto)
            for r in range(1, len(elementos)):
                for ant in combinations(elementos, r):
                    ant = frozenset(ant)
                    con = conjunto - ant
                    sa, sc = its.get(ant), its.get(con)
                    if not sa or not sc:
                        continue
                    conf = sup / sa
                    if conf < min_confidence:
                        continue
                    lift = conf / sc
                    if lift <= min_lift:
                        continue
                    filas.append({
                        "antecedentes": ant, "consecuentes": con,
                        "antecedente": ", ".join(sorted(ant)), "consecuente": ", ".join(sorted(con)),
                        "soporte_antecedente": sa, "soporte_consecuente": sc,
                        "soporte": sup, "confianza": conf, "lift": lift,
                        "leverage": sup - sa * sc,
                        "conviccion": float("inf") if conf >= 1 else (1 - sc) / (1 - conf),
                    })
        cols = ["antecedentes", "consecuentes", "antecedente", "consecuente", "soporte_antecedente",
                "soporte_consecuente", "soporte", "confianza", "lift", "leverage", "conviccion"]
        df = pd.DataFrame(filas, columns=cols)
        if not df.empty:
            df = df.sort_values(["lift", "confianza"], ascending=False).reset_index(drop=True)
        self.reglas = df
        return df

    def calibrar_umbrales(self, soportes=(0.01, 0.005, 0.003), confianzas=(0.3, 0.4, 0.5), max_len=4):
        """Cuenta reglas (lift > 1) para varias combinaciones de umbrales."""
        filas = []
        for s in soportes:
            self.fpgrowth(s, max_len)
            for c in confianzas:
                reglas = self.generar_reglas("fpgrowth", c, 1.0)
                filas.append({"soporte_min": s, "confianza_min": c,
                              "itemsets": len(self.itemsets["fpgrowth"]), "reglas": len(reglas)})
        return pd.DataFrame(filas)

    def graficar_dispersion(self, guardar=None):
        r = self.reglas
        fig, ax = plt.subplots(figsize=(8, 5.5))
        sc = ax.scatter(r["soporte"] * 100, r["confianza"] * 100, c=r["lift"], cmap="viridis", s=25, alpha=0.8)
        fig.colorbar(sc, label="Lift")
        ax.set_xlabel("Soporte (%)")
        ax.set_ylabel("Confianza (%)")
        ax.set_title(f"{len(r)} reglas: soporte vs. confianza (color = lift)")
        fig.tight_layout()
        if guardar:
            fig.savefig(guardar, dpi=130, bbox_inches="tight")
        return fig

    def graficar_top_reglas(self, n=10, por="lift", guardar=None):
        r = self.reglas.sort_values(por, ascending=False).head(n).iloc[::-1]
        etiquetas = r["antecedente"] + "  →  " + r["consecuente"]
        fig, ax = plt.subplots(figsize=(9, 5.5))
        ax.barh(etiquetas, r[por], color="#2E5D8C")
        ax.set_xlabel(por.capitalize())
        ax.set_title(f"Top {n} reglas por {por}")
        ax.tick_params(axis="y", labelsize=8)
        fig.tight_layout()
        if guardar:
            fig.savefig(guardar, dpi=130, bbox_inches="tight")
        return fig


# =====================================================================
# SISTEMA DE RECOMENDACIÓN
# =====================================================================
class Recommender:
    """Sugiere productos a partir de lo que el cliente ya lleva en el carrito.

    Usa las reglas cuyo antecedente está contenido en el carrito y cuyo consecuente
    es un solo producto nuevo. Si ninguna regla aplica, recurre a los productos más
    populares (soporte) que el cliente aún no lleva.
    """

    def __init__(self, reglas, soporte_productos):
        simples = reglas[reglas["consecuentes"].map(len) == 1]
        self.reglas = simples.reset_index(drop=True)
        self.soporte_productos = soporte_productos
        self.catalogo = set(soporte_productos)
        self._populares = sorted(soporte_productos, key=soporte_productos.get, reverse=True)

    def _normalizar(self, carrito):
        if isinstance(carrito, str):
            carrito = [carrito]
        return [p.strip().lower() for p in carrito if p and p.strip()]

    def validar(self, carrito):
        """Productos desconocidos con sugerencias de nombres parecidos."""
        desconocidos = [p for p in self._normalizar(carrito) if p not in self.catalogo]
        return {p: get_close_matches(p, self.catalogo, n=3, cutoff=0.5) for p in desconocidos}

    def recomendar(self, carrito, n=5, criterio="lift", usar_popularidad=True):
        """Hasta n productos sugeridos con su regla de origen y métricas."""
        items = frozenset(self._normalizar(carrito))
        if not items:
            raise ValueError("El carrito está vacío.")
        desconocidos = self.validar(items)
        if desconocidos:
            raise KeyError(f"Productos no encontrados en el catálogo: {desconocidos}")

        aplica = self.reglas[self.reglas["antecedentes"].map(lambda a: a <= items)]
        mejores = {}
        for _, r in aplica.iterrows():
            producto = next(iter(r["consecuentes"]))
            if producto in items:
                continue
            if producto not in mejores or r[criterio] > mejores[producto][criterio]:
                mejores[producto] = r
        filas = [{"producto_sugerido": p, "motivo": "regla", "regla": f"{r['antecedente']}  →  {p}",
                  "soporte": r["soporte"], "confianza": r["confianza"], "lift": r["lift"]}
                 for p, r in mejores.items()]
        resultado = pd.DataFrame(filas, columns=["producto_sugerido", "motivo", "regla",
                                                  "soporte", "confianza", "lift"])
        if not resultado.empty:
            resultado = resultado.sort_values(criterio, ascending=False)
        resultado = resultado.head(n)

        if usar_popularidad and len(resultado) < n:
            ya = set(resultado["producto_sugerido"]) | items
            extra = [p for p in self._populares if p not in ya][: n - len(resultado)]
            relleno = pd.DataFrame([{
                "producto_sugerido": p, "motivo": "popularidad", "regla": "(sin regla aplicable)",
                "soporte": self.soporte_productos[p], "confianza": float("nan"), "lift": float("nan"),
            } for p in extra])
            resultado = pd.concat([resultado, relleno], ignore_index=True)
        return resultado.reset_index(drop=True)


# =====================================================================
# ESTRATEGIAS DE NEGOCIO
# =====================================================================
class AsesorEstrategias:
    """Convierte reglas de asociación en acciones comerciales con su evidencia.

    - Packs: pares con lift alto (se compran juntos mucho más de lo esperado).
    - Venta cruzada: reglas de confianza alta con un solo consecuente.
    - Ubicación en tienda: pares muy frecuentes (soporte alto) con lift > 1.
    - Productos ancla: productos que aparecen en más reglas como antecedente.
    """

    COLUMNAS = ["estrategia", "regla", "soporte", "confianza", "lift", "canastas_oportunidad", "accion"]

    def __init__(self, reglas, n_canastas, soporte_productos=None):
        self.reglas = reglas.copy()
        self.n = n_canastas
        self.soporte_productos = soporte_productos or {}
        self.reglas["tamano"] = self.reglas["antecedentes"].map(len) + self.reglas["consecuentes"].map(len)

    def _oportunidad(self, r):
        """Canastas que llevan el antecedente pero no el consecuente."""
        return int(round((r["soporte_antecedente"] - r["soporte"]) * self.n))

    def _pares_unicos(self, df):
        if df.empty:
            return df
        df = df.copy()
        df["_clave"] = [frozenset(a | c) for a, c in zip(df["antecedentes"], df["consecuentes"])]
        return df.drop_duplicates("_clave").drop(columns="_clave")

    def _fila(self, estrategia, r, accion):
        return {"estrategia": estrategia, "regla": f"{r['antecedente']}  →  {r['consecuente']}",
                "soporte": r["soporte"], "confianza": r["confianza"], "lift": r["lift"],
                "canastas_oportunidad": self._oportunidad(r), "accion": accion}

    def packs(self, n=5, min_soporte=0.005):
        c = self.reglas[(self.reglas["tamano"] == 2) & (self.reglas["soporte"] >= min_soporte)]
        c = self._pares_unicos(c.sort_values("lift", ascending=False)).head(n)
        return pd.DataFrame([self._fila(
            "Pack / combo", r,
            f"Armar un combo de «{r['antecedente']}» + «{r['consecuente']}» o dar descuento al llevar ambos.")
            for _, r in c.iterrows()], columns=self.COLUMNAS)

    def venta_cruzada(self, n=5, min_lift=1.5):
        c = self.reglas[(self.reglas["consecuentes"].map(len) == 1) & (self.reglas["lift"] >= min_lift)]
        c = c.sort_values("confianza", ascending=False).drop_duplicates("consecuente").head(n)
        return pd.DataFrame([self._fila(
            "Venta cruzada", r,
            f"Si el carrito tiene «{r['antecedente']}», sugerir «{r['consecuente']}» "
            f"(lo compra el {r['confianza']:.0%} de quienes llevan lo anterior).")
            for _, r in c.iterrows()], columns=self.COLUMNAS)

    def ubicacion(self, n=5, min_lift=1.2):
        c = self.reglas[(self.reglas["tamano"] == 2) & (self.reglas["lift"] >= min_lift)]
        c = self._pares_unicos(c.sort_values("soporte", ascending=False)).head(n)
        return pd.DataFrame([self._fila(
            "Ubicación en tienda", r,
            f"Colocar «{r['antecedente']}» y «{r['consecuente']}» en góndolas cercanas: "
            f"aparecen juntos en el {r['soporte']:.1%} de las canastas.")
            for _, r in c.iterrows()], columns=self.COLUMNAS)

    def productos_ancla(self, n=5):
        grupos = {}
        for _, r in self.reglas.iterrows():
            for p in r["antecedentes"]:
                grupos.setdefault(p, []).append((r["confianza"], r["lift"]))
        top = sorted(grupos.items(), key=lambda x: len(x[1]), reverse=True)[:n]
        filas = []
        for producto, lista in top:
            k = len(lista)
            soporte = self.soporte_productos.get(producto, float("nan"))
            filas.append({
                "estrategia": "Producto ancla", "regla": f"{producto}  (antecedente en {k} reglas)",
                "soporte": soporte, "confianza": sum(c for c, _ in lista) / k, "lift": sum(l for _, l in lista) / k,
                "canastas_oportunidad": int(round(soporte * self.n)) if soporte == soporte else 0,
                "accion": f"«{producto}» activa {k} reglas: usarlo como producto líder de promociones "
                          f"para arrastrar la venta de otros (confianza y lift son promedios de sus reglas).",
            })
        return pd.DataFrame(filas, columns=self.COLUMNAS)

    def resumen(self, n=5):
        return pd.concat([self.packs(n), self.venta_cruzada(n), self.ubicacion(n), self.productos_ancla(n)],
                         ignore_index=True)


# =====================================================================
# CLUSTERING DE CANASTAS (misiones de compra)
# =====================================================================
class ClusterModel:
    """Agrupa canastas según la proporción de productos de cada categoría (K-Means).

    Se excluyen por defecto las canastas de un solo producto, porque no aportan
    información sobre qué se compra junto.
    """

    UMBRAL_DOMINANTE = 0.25    # peso mínimo para nombrar un segmento por su categoría dominante

    def __init__(self, transacciones, min_items=2, seed=42):
        self.categorias = list(CATEGORIAS)
        self.seed = seed
        self.canastas = [t for t in transacciones if len(t) >= min_items]
        self.X = np.vstack([self._vector(t) for t in self.canastas])
        self.k = None
        self.modelo = None
        self.etiquetas = None
        self.nombres = {}

    def _vector(self, canasta):
        v = np.zeros(len(self.categorias))
        for p in canasta:
            v[self.categorias.index(PRODUCTO_A_CAT[p])] += 1
        return v / v.sum()

    def evaluar_k(self, k_min=2, k_max=10):
        filas = []
        for k in range(k_min, k_max + 1):
            km = KMeans(k, n_init=10, random_state=self.seed).fit(self.X)
            filas.append({
                "k": k, "inercia": round(km.inertia_, 1),
                "silhouette": round(silhouette_score(self.X, km.labels_, sample_size=4000, random_state=1), 4),
                "davies_bouldin": round(davies_bouldin_score(self.X, km.labels_), 3),
            })
        return pd.DataFrame(filas)

    def estabilidad(self, k, repeticiones=10):
        """Índice de Rand ajustado promedio entre ejecuciones con distintas semillas (1 = idéntico)."""
        base = KMeans(k, n_init=10, random_state=self.seed).fit(self.X).labels_
        valores = [adjusted_rand_score(base, KMeans(k, n_init=10, random_state=s).fit(self.X).labels_)
                   for s in range(100, 100 + repeticiones)]
        return float(np.mean(valores))

    def ajustar(self, k):
        self.k = k
        self.modelo = KMeans(k, n_init=20, random_state=self.seed).fit(self.X)
        self.etiquetas = self.modelo.labels_
        centros = pd.DataFrame(self.modelo.cluster_centers_, columns=self.categorias)
        self.nombres = {}
        for c in range(k):
            dominante = centros.loc[c].idxmax()
            self.nombres[c] = dominante if centros.loc[c].max() >= self.UMBRAL_DOMINANTE else "Compra surtida"
        repetidos = [n for n, v in Counter(self.nombres.values()).items() if v > 1]
        for c, n in self.nombres.items():
            if n in repetidos:
                self.nombres[c] = f"{n} ({c})"
        return self

    def _requiere_ajuste(self):
        if self.modelo is None:
            raise RuntimeError("Primero llame a ajustar(k).")

    def productos_distintivos(self, cluster, n=5, min_soporte=0.05):
        """Productos más sobre-representados en el segmento (soporte local / soporte global)."""
        self._requiere_ajuste()
        global_ = Counter(p for t in self.canastas for p in t)
        miembros = [t for t, e in zip(self.canastas, self.etiquetas) if e == cluster]
        local = Counter(p for t in miembros for p in t)
        lista = []
        for p, k in local.items():
            s_local = k / len(miembros)
            if s_local >= min_soporte:
                lista.append((p, s_local / (global_[p] / len(self.canastas)), s_local))
        return sorted(lista, key=lambda x: x[1], reverse=True)[:n]

    def perfil(self):
        self._requiere_ajuste()
        filas = []
        for c in range(self.k):
            idx = np.where(self.etiquetas == c)[0]
            comp = self.modelo.cluster_centers_[c]
            distintivos = self.productos_distintivos(c, 4)
            filas.append({
                "cluster": c, "segmento": self.nombres[c], "canastas": len(idx),
                "porcentaje": round(len(idx) / len(self.canastas) * 100, 1),
                "productos_por_canasta": round(np.mean([len(self.canastas[i]) for i in idx]), 2),
                "categoria_dominante": self.categorias[int(comp.argmax())],
                "peso_dominante": round(float(comp.max()), 2),
                "productos_distintivos": ", ".join(f"{p} ({l:.1f}x)" for p, l, _ in distintivos),
            })
        return pd.DataFrame(filas).sort_values("canastas", ascending=False).reset_index(drop=True)

    def predecir(self, carrito):
        """Asigna un carrito al segmento más cercano."""
        self._requiere_ajuste()
        carrito = [p.strip().lower() for p in ([carrito] if isinstance(carrito, str) else carrito)]
        desconocidos = [p for p in carrito if p not in PRODUCTO_A_CAT]
        if desconocidos:
            raise KeyError(f"Productos no encontrados: {desconocidos}")
        c = int(self.modelo.predict(self._vector(carrito).reshape(1, -1))[0])
        return {"cluster": c, "segmento": self.nombres[c]}

    def graficar_k(self, evaluacion, guardar=None):
        fig, ejes = plt.subplots(1, 3, figsize=(14, 3.8))
        for ax, col, titulo in zip(ejes, ["inercia", "silhouette", "davies_bouldin"],
                                   ["Método del codo (inercia)", "Silhouette (mayor es mejor)",
                                    "Davies-Bouldin (menor es mejor)"]):
            ax.plot(evaluacion["k"], evaluacion[col], marker="o", color="#2E5D8C")
            ax.set_title(titulo)
            ax.set_xlabel("k")
        fig.tight_layout()
        if guardar:
            fig.savefig(guardar, dpi=130, bbox_inches="tight")
        return fig

    def graficar_pca(self, guardar=None):
        self._requiere_ajuste()
        pca = PCA(2, random_state=self.seed).fit(self.X)
        z = pca.transform(self.X)
        fig, ax = plt.subplots(figsize=(8, 6))
        for c in range(self.k):
            m = self.etiquetas == c
            ax.scatter(z[m, 0], z[m, 1], s=8, alpha=0.35, label=self.nombres[c])
        ax.set_xlabel(f"Componente 1 ({pca.explained_variance_ratio_[0]:.0%})")
        ax.set_ylabel(f"Componente 2 ({pca.explained_variance_ratio_[1]:.0%})")
        ax.set_title("Canastas proyectadas en 2 dimensiones (PCA)")
        leyenda = ax.legend(fontsize=8)
        for h in leyenda.legend_handles:
            h.set_sizes([40])
        fig.tight_layout()
        if guardar:
            fig.savefig(guardar, dpi=130, bbox_inches="tight")
        return fig


# =====================================================================
# ORQUESTADOR
# =====================================================================
class PipelineGroceries:
    """Ejecuta el flujo completo: limpieza -> reglas -> recomendador -> estrategias.

    Puede recibir un PipelineEDA ya limpiado (como en el notebook, donde cada paso
    se muestra por separado) o, si no se le pasa, hacer la limpieza por su cuenta.
    """

    def __init__(self, ruta_archivo="data/RA_groceries.csv", limpieza=None, min_support=0.005,
                 min_confidence=0.3, min_lift=1.0, max_len=4, algoritmo="fpgrowth"):
        self.ruta_archivo = ruta_archivo
        self.limpieza = limpieza
        self.min_support = min_support
        self.min_confidence = min_confidence
        self.min_lift = min_lift
        self.max_len = max_len
        self.algoritmo = algoritmo
        self.transacciones = None
        self.soporte_productos = None
        self.minero = None
        self.reglas = None
        self.recomendador = None
        self.asesor = None
        self.segmentos = None

    def ejecutar(self):
        if self.limpieza is None:
            self.limpieza = PipelineEDA(self.ruta_archivo)
            with contextlib.redirect_stdout(io.StringIO()):      # limpieza sin imprimir cada paso
                self.limpieza.tratar_nulos()
                self.limpieza.normalizar_texto()
                self.limpieza.corregir_canastas()
                self.limpieza.validar_cantidad()
                self.limpieza.convertir_tipos()
        self.transacciones = self.limpieza.transacciones()
        n = len(self.transacciones)
        self.soporte_productos = (self.limpieza.frecuencias() / n).to_dict()

        self.minero = AssociationMiner(self.transacciones)
        getattr(self.minero, self.algoritmo)(self.min_support, self.max_len)
        self.reglas = self.minero.generar_reglas(self.algoritmo, self.min_confidence, self.min_lift)

        self.recomendador = Recommender(self.reglas, self.soporte_productos)
        self.asesor = AsesorEstrategias(self.reglas, n, self.soporte_productos)
        return self

    def recomendar(self, carrito, n=5):
        return self.recomendador.recomendar(carrito, n=n)

    def reglas_por_categoria(self, min_support=0.03, min_confidence=0.3, max_len=3):
        """Reglas de asociación entre las 13 categorías en lugar de los 169 productos."""
        minero = AssociationMiner(a_categorias(self.transacciones))
        minero.fpgrowth(min_support, max_len)
        return minero.generar_reglas("fpgrowth", min_confidence, 1.0)

    def segmentar(self, k=6, min_items=2):
        """Agrupa las canastas en segmentos (misiones de compra) con K-Means."""
        self.segmentos = ClusterModel(self.transacciones, min_items=min_items).ajustar(k)
        return self.segmentos

    def evaluar_recomendador(self, test_size=0.2, n=5, seed=42, criterio="lift"):
        """Evaluación offline: se oculta un producto de cada canasta de prueba y se mide si
        aparece entre las n sugerencias. Se compara con recomendar siempre los más populares."""
        azar = random.Random(seed)
        indices = list(range(len(self.transacciones)))
        azar.shuffle(indices)
        corte = int(len(indices) * (1 - test_size))
        train = [self.transacciones[i] for i in indices[:corte]]
        test = [self.transacciones[i] for i in indices[corte:]]

        minero = AssociationMiner(train)
        getattr(minero, self.algoritmo)(self.min_support, self.max_len)
        reglas = minero.generar_reglas(self.algoritmo, self.min_confidence, self.min_lift)
        conteo = Counter(p for t in train for p in t)
        soporte = {p: k / len(train) for p, k in conteo.items()}
        rec = Recommender(reglas, soporte)
        populares = sorted(soporte, key=soporte.get, reverse=True)

        evaluadas = cubiertas = acierto_reglas = acierto_total = acierto_base = 0
        for canasta in test:
            if len(canasta) < 2:
                continue
            oculto = azar.choice(canasta)
            carrito = [p for p in canasta if p != oculto and p in soporte]
            if oculto not in soporte or not carrito:
                continue
            evaluadas += 1
            solo_reglas = rec.recomendar(carrito, n=n, criterio=criterio, usar_popularidad=False)
            total = rec.recomendar(carrito, n=n, criterio=criterio, usar_popularidad=True)
            base = [p for p in populares if p not in carrito][:n]
            cubiertas += int(not solo_reglas.empty)
            acierto_reglas += int(oculto in set(solo_reglas["producto_sugerido"]))
            acierto_total += int(oculto in set(total["producto_sugerido"]))
            acierto_base += int(oculto in base)
        r = lambda x: round(x / evaluadas, 4)
        return pd.DataFrame({
            "metrica": ["Canastas de prueba evaluadas", "Cobertura de las reglas",
                        f"Acierto@{n}: solo reglas", f"Acierto@{n}: reglas + popularidad",
                        f"Acierto@{n}: línea base (solo populares)"],
            "valor": [evaluadas, r(cubiertas), r(acierto_reglas), r(acierto_total), r(acierto_base)],
        })

    def guardar_resultados(self, carpeta="reports"):
        os.makedirs(carpeta, exist_ok=True)
        cols = ["antecedente", "consecuente", "soporte", "confianza", "lift", "leverage", "conviccion"]
        self.reglas[cols].to_csv(os.path.join(carpeta, "reglas_asociacion.csv"), index=False)
        self.asesor.resumen().to_csv(os.path.join(carpeta, "estrategias.csv"), index=False)
        print(f"Resultados guardados en {carpeta}/")
