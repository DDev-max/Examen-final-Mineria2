import inspect
import os
import time
from difflib import SequenceMatcher
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from mlxtend.frequent_patterns import apriori as _apriori
from mlxtend.frequent_patterns import association_rules as _association_rules
from mlxtend.frequent_patterns import fpgrowth as _fpgrowth
from mlxtend.preprocessing import TransactionEncoder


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
    def ruta_archivo(self):
        return self._ruta_archivo

    @property
    def nombre_archivo(self):
        return self._nombre_archivo

    @property
    def df(self):
        return self._df.copy()

    @property
    def cols_items(self):
        return list(self._cols_items)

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

