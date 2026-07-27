## Código Funcional

```c

# =========================================================
# Búsqueda vectorial semántica - Álgebra Lineal
# Producto punto, norma y similitud coseno
# Los embeddings se calculan con la librería sentence-transformers (Transformer)
# =========================================================

import math
from sentence_transformers import SentenceTransformer


# -----------------------------------------------------------
# Funciones de álgebra lineal (se usan en las dos secciones)
# -----------------------------------------------------------
def producto_punto(v1, v2):
    suma = 0
    for i in range(len(v1)):
        suma += v1[i] * v2[i]
    return suma


def norma(v):
    suma = 0
    for i in range(len(v)):
        suma += v[i] ** 2
    return math.sqrt(suma)


def similitud_coseno(v1, v2):
    return producto_punto(v1, v2) / (norma(v1) * norma(v2))


# =========================================================
# SECCIÓN A - Verificación de la Parte 1 (vectores manuales)
# Estos son EXACTAMENTE los mismos vectores usados a mano en
# el cuaderno, para comprobar que los cálculos coinciden.
# =========================================================
print("============================================")
print(" VERIFICACIÓN DE LA PARTE 1 (vectores manuales)")
print("============================================\n")

Q_manual = [0.9127, 0.0000, 0.5438, 0.3021, 0.2564]

documentos_manual = {
    "D1": [0.9483, 0.0000, 0.7562, 0.3104, 0.6045],
    "D2": [0.7215, 0.0000, 0.8934, 0.1027, 0.4189],
    "D3": [0.5062, 0.0000, 0.6178, 0.8493, 0.7826],
    "D4": [0.0000, 0.9456, 0.0000, 0.4032, 0.3187],
    "D5": [0.0000, 0.7089, 0.0000, 0.9012, 0.8534],
}

resultados_manual = []
n_Q_manual = norma(Q_manual)
print(f"Norma de Q = {n_Q_manual:.4f}\n")

for nombre, vector in documentos_manual.items():
    dp = producto_punto(Q_manual, vector)
    n_doc = norma(vector)
    sim = similitud_coseno(Q_manual, vector)
    resultados_manual.append((nombre, dp, n_doc, sim))
    print(f"{nombre}: producto punto = {dp:.4f} | norma = {n_doc:.4f} | similitud coseno = {sim:.4f}")

print("\n--- Ranking de la verificación manual ---")
for nombre, dp, n_doc, sim in sorted(resultados_manual, key=lambda x: -x[3]):
    print(f"{nombre}: {sim:.4f}")


# =========================================================
# SECCIÓN B - Parte 2 real: 50 documentos con embeddings
# generados por un modelo Transformer (requisito de la guía)
# =========================================================
print("\n\n============================================")
print(" PARTE 2 - Búsqueda automática con Transformer")
print("============================================\n")

# -----------------------------------------------------------
# 1) Cargar el modelo Transformer que convierte texto en vectores (embeddings)
#    Este modelo genera vectores de 384 dimensiones para cada frase.
# -----------------------------------------------------------
print("Cargando modelo de embeddings, espera un momento...")
modelo = SentenceTransformer('all-MiniLM-L6-v2')

# -----------------------------------------------------------
# 2) Colección de 50 documentos.
#    Los primeros 5 (D1 a D5) son los MISMOS documentos usados
#    en la parte manual del cuaderno, para poder comparar resultados.
# -----------------------------------------------------------
documentos = [
    "El futbolista anotó un gol increíble en el partido.",          # D1 (manual)
    "El equipo entrenó duro para ganar el campeonato.",             # D2 (manual)
    "Los aficionados celebraron la victoria en el estadio.",        # D3 (manual)
    "La cantante lanzó un nuevo álbum de música pop.",              # D4 (manual)
    "El concierto tuvo miles de espectadores emocionados.",         # D5 (manual)

    # ---- Deportes (22 documentos adicionales) ----
    "El equipo de baloncesto ganó el torneo nacional.",
    "El tenista clasificó a la final del campeonato.",
    "Los corredores compitieron en el maratón de la ciudad.",
    "El entrenador felicitó a sus jugadores por el esfuerzo.",
    "El árbitro sancionó una falta en el área.",
    "El nadador rompió el récord mundial en la piscina.",
    "El ciclista lideró la carrera durante varias etapas.",
    "El equipo local remontó el marcador en el segundo tiempo.",
    "Los hinchas llenaron el estadio para apoyar a su equipo.",
    "El boxeador ganó por nocaut en el tercer asalto.",
    "La selección se clasificó al mundial de fútbol.",
    "El portero atajó un penal decisivo en el partido.",
    "El equipo de vóleibol ganó el campeonato regional.",
    "El delantero marcó un hat-trick en la victoria.",
    "Los atletas se prepararon para los juegos olímpicos.",
    "El equipo perdió la final por un solo punto.",
    "El gimnasta obtuvo la medalla de oro en la competencia.",
    "El club fichó a un nuevo jugador para la temporada.",
    "El estadio se llenó para ver el clásico de fútbol.",
    "El equipo femenino ganó el título de la liga.",
    "El jugador fue expulsado tras una tarjeta roja.",
    "El equipo celebró el ascenso a primera división.",

    # ---- Música (23 documentos adicionales) ----
    "La banda presentó su nuevo sencillo en la radio.",
    "El pianista interpretó una sonata clásica en el teatro.",
    "El grupo de rock lanzó su álbum debut.",
    "La orquesta tocó una sinfonía en el auditorio.",
    "El DJ mezcló música electrónica en la fiesta.",
    "El cantante ganó un premio por su interpretación vocal.",
    "La cantautora escribió una canción sobre el amor.",
    "El festival de música reunió a miles de fanáticos.",
    "El guitarrista dio un solo impresionante en el concierto.",
    "El coro cantó villancicos durante la navidad.",
    "La banda de jazz improvisó durante toda la noche.",
    "El productor musical grabó un nuevo disco en el estudio.",
    "El violinista tocó una pieza de música clásica.",
    "La cantante pop debutó con un video musical.",
    "El grupo de mariachi tocó en la celebración.",
    "El compositor escribió la banda sonora de la película.",
    "El público coreó la canción durante todo el concierto.",
    "La banda de reggaetón lanzó un tema viral.",
    "El baterista marcó el ritmo en la canción.",
    "La cantante grabó un dueto con otro artista famoso.",
    "El músico callejero tocó guitarra en la plaza.",
    "El álbum alcanzó el número uno en las listas.",
    "La radio transmitió el nuevo éxito musical del verano.",
]

print(f"Total de documentos cargados: {len(documentos)}")

# -----------------------------------------------------------
# 3) Convertir todos los documentos en vectores (embeddings)
# -----------------------------------------------------------
print("Generando embeddings de los documentos...")
vectores_documentos = modelo.encode(documentos)


# -----------------------------------------------------------
# 4) Pedir la consulta al usuario y convertirla en vector
#    con el MISMO modelo (mismo criterio) que los documentos
# -----------------------------------------------------------
consulta = input("\nEscribe tu consulta de búsqueda: ")
vector_consulta = modelo.encode(consulta)

# -----------------------------------------------------------
# 5) Calcular producto punto, norma y similitud coseno
#    entre la consulta y cada uno de los 50 documentos
# -----------------------------------------------------------
resultados = []

for i in range(len(documentos)):
    dp = producto_punto(vector_consulta, vectores_documentos[i])
    n_doc = norma(vectores_documentos[i])
    sim = similitud_coseno(vector_consulta, vectores_documentos[i])
    resultados.append((documentos[i], dp, n_doc, sim))

n_consulta = norma(vector_consulta)

# -----------------------------------------------------------
# 6) Ordenar de mayor a menor similitud coseno
# -----------------------------------------------------------
resultados.sort(key=lambda x: x[3], reverse=True)

# -----------------------------------------------------------
# 7) Mostrar resultados
# -----------------------------------------------------------
print("\n============================================")
print(f"Consulta: {consulta}")
print(f"Norma del vector consulta: {n_consulta:.4f}")
print("============================================")

print("\n--- TOP 5 documentos más similares ---\n")
for i in range(5):
    texto, dp, n_doc, sim = resultados[i]
    print(f"{i + 1}. \"{texto}\"")
    print(f"   Producto punto = {dp:.4f}")
    print(f"   Norma del documento = {n_doc:.4f}")
    print(f"   Similitud coseno = {sim:.4f}")
    print()

```
