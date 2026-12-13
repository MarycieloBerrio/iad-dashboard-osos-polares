"""Panel de una página basado en la matriz P1 de BerrioZapataM.ipynb."""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


CRITERIOS = ["Costo", "Demora", "Cobertura", "Detección", "Emisiones"]
BENEFICIO = pd.Series([False, False, True, True, False], index=CRITERIOS)
IDS = list("ABCDE")
CLAVES_PESOS = {
    "Costo": "peso_costo",
    "Demora": "peso_demora",
    "Cobertura": "peso_cobertura",
    "Detección": "peso_deteccion",
    "Emisiones": "peso_emisiones",
}
EMISIONES_MAXIMAS_SIN_FILTRO = 6.0
ASSETS = Path(__file__).resolve().parent / "assets"


def matriz_p1() -> tuple[pd.DataFrame, pd.Series]:
    """Reproduce los datos y las fórmulas de la celda 2 del notebook."""
    ofertas = pd.DataFrame(
        {
            "Servicio": [
                "Cámaras autónomas",
                "Patrullas terrestres",
                "Vuelos semanales",
                "Cámaras y vuelos selectivos",
                "Cámaras y patrullas selectivas",
            ],
            "Costo_kCAD": [28, 36, 76, 49, 42],
            "Demora_dias": [6, 2, 3, 4, 3],
            "Sectores_semana_validos": [128, 148, 188, 174, 166],
            "Deteccion_pct": [62, 77, 90, 91, 86],
            "Diesel_L": [112, 310, 96, 142, 170],
            "Horas_vuelo": [0, 0, 20, 6, 0],
            "Electricidad_kWh": [120, 140, 210, 190, 180],
        },
        index=pd.Index(IDS, name="Oferta"),
    )
    combustible_vuelo_l = 96 * ofertas["Horas_vuelo"]
    huella_fija_kg = (
        combustible_vuelo_l * 2.55 + ofertas["Electricidad_kWh"] * 0.04
    )
    p1 = pd.DataFrame(
        {
            "Costo": ofertas["Costo_kCAD"],
            "Demora": ofertas["Demora_dias"],
            "Cobertura": 100 * ofertas["Sectores_semana_validos"] / (20 * 10),
            "Detección": ofertas["Deteccion_pct"],
            "Emisiones": (huella_fija_kg + ofertas["Diesel_L"] * 2.70) / 1000,
        }
    )
    return p1, ofertas["Servicio"]


def vector_ahp(matriz: np.ndarray) -> np.ndarray:
    """Autovector principal normalizado, como en la celda 4."""
    autovalores, autovectores = np.linalg.eig(matriz)
    indice = autovalores.real.argmax()
    vector = np.abs(autovectores[:, indice].real)
    return vector / vector.sum()


def pesos_originales() -> pd.Series:
    grupos = np.array(
        [[1, 1 / 2, 1 / 3], [2, 1, 1 / 2], [3, 2, 1]], dtype=float
    )
    peso_grupo = vector_ahp(grupos)
    peso_local = vector_ahp(np.array([[1, 2], [1 / 2, 1]], dtype=float))
    return pd.Series(
        [
            peso_grupo[0] * peso_local[0],
            peso_grupo[0] * peso_local[1],
            peso_grupo[1] * peso_local[0],
            peso_grupo[1] * peso_local[1],
            peso_grupo[2],
        ],
        index=CRITERIOS,
        name="Peso global",
    )


def brechas_al_ideal(p1: pd.DataFrame) -> pd.DataFrame:
    minimo, maximo = p1.min(), p1.max()
    ideal = maximo.where(BENEFICIO, minimo)
    rango = (maximo - minimo).replace(0, np.nan)
    return ((p1 - ideal).abs() / rango).fillna(0)


def compromiso(brechas: pd.DataFrame, pesos: pd.Series) -> pd.DataFrame:
    ponderadas = brechas * pesos
    return pd.DataFrame(
        {
            "L1": ponderadas.sum(axis=1),
            "L2": np.sqrt((ponderadas**2).sum(axis=1)),
            "L∞": ponderadas.max(axis=1),
        }
    )


def prioridades_ahp(p1: pd.DataFrame, pesos: pd.Series) -> pd.Series:
    locales = {}
    for criterio in CRITERIOS:
        dato = p1[criterio].to_numpy()
        desempeno = dato if BENEFICIO[criterio] else 1 / dato
        pares = desempeno[:, None] / desempeno[None, :]
        locales[criterio] = vector_ahp(pares)
    return pd.DataFrame(locales, index=p1.index) @ pesos


def posiciones_base(p1: pd.DataFrame, pesos: pd.Series) -> pd.DataFrame:
    ahp = prioridades_ahp(p1, pesos)
    distancias = compromiso(brechas_al_ideal(p1), pesos)
    return pd.DataFrame(
        {
            "AHP": ahp.round(12).rank(ascending=False, method="min").astype(int),
            **{
                metodo: distancias[metodo].round(12).rank(method="min").astype(int)
                for metodo in distancias
            },
        }
    )


def victorias_base(brechas: pd.DataFrame, pesos: pd.Series) -> pd.Series:
    """Los 20 juegos Dirichlet(32 × pesos) con semilla 26 de la celda 8."""
    juegos = np.random.default_rng(26).dirichlet(32 * pesos.to_numpy(), size=20)
    ganadoras = [
        compromiso(brechas, pd.Series(juego, index=CRITERIOS))["L2"].idxmin()
        for juego in juegos
    ]
    return pd.Series(ganadoras).value_counts().reindex(IDS, fill_value=0)


def restaurar_originales() -> None:
    for criterio, clave in CLAVES_PESOS.items():
        st.session_state[clave] = float(PESOS_BASE[criterio])
    st.session_state["cobertura_minima"] = 0
    st.session_state["emisiones_maximas"] = EMISIONES_MAXIMAS_SIN_FILTRO


P1, SERVICIOS = matriz_p1()
PESOS_BASE = pesos_originales()
BRECHAS_BASE = brechas_al_ideal(P1)
PUESTOS_BASE = posiciones_base(P1, PESOS_BASE)
VICTORIAS_BASE = victorias_base(BRECHAS_BASE, PESOS_BASE)

st.set_page_config(
    page_title="Monitoreo de osos polares | Bahía de Hudson",
    page_icon=":material/analytics:",
    layout="wide",
)

st.html(
    """
    <style>
      @keyframes entrada-suave {
        from { opacity: 0; transform: translateY(12px); }
        to { opacity: 1; transform: translateY(0); }
      }
      .st-key-introduccion,
      .st-key-paisaje,
      .st-key-recomendacion,
      .st-key-grafico-cobertura,
      .st-key-grafico-victorias,
      .st-key-habitat {
        animation: entrada-suave 650ms ease-out both;
      }
      .st-key-paisaje { animation-delay: 80ms; }
      .st-key-recomendacion { animation-delay: 150ms; }
      .st-key-grafico-cobertura,
      .st-key-grafico-victorias { animation-delay: 190ms; }
      .st-key-paisaje img,
      .st-key-habitat img { border-radius: 10px; }
      .st-key-recomendacion {
        border-left: 4px solid #347D95;
        transition: box-shadow 220ms ease;
      }
      .st-key-recomendacion:hover {
        box-shadow: 0 8px 24px rgba(34, 87, 109, 0.10);
      }
      @media (prefers-reduced-motion: reduce) {
        .st-key-introduccion,
        .st-key-paisaje,
        .st-key-recomendacion,
        .st-key-grafico-cobertura,
        .st-key-grafico-victorias,
        .st-key-habitat {
          animation: none;
          transition: none;
        }
      }
    </style>
    """
)

if "cobertura_minima" not in st.session_state:
    st.session_state["cobertura_minima"] = 0
if "emisiones_maximas" not in st.session_state:
    st.session_state["emisiones_maximas"] = EMISIONES_MAXIMAS_SIN_FILTRO
for criterio, clave in CLAVES_PESOS.items():
    if clave not in st.session_state:
        st.session_state[clave] = float(PESOS_BASE[criterio])

with st.sidebar:
    st.header("Filtros y preferencias")
    cobertura_minima = st.slider(
        "Cobertura mínima (%)", 0, 100, key="cobertura_minima"
    )
    emisiones_maximas = st.number_input(
        "Emisiones máximas (t CO₂e)",
        min_value=0.0,
        max_value=EMISIONES_MAXIMAS_SIN_FILTRO,
        step=0.01,
        format="%.2f",
        key="emisiones_maximas",
    )
    st.subheader("Pesos editables")
    pesos_ingresados = pd.Series(
        {
            criterio: st.number_input(
                f"{criterio} (peso)",
                min_value=0.0,
                max_value=1.0,
                step=0.01,
                format="%.4f",
                key=clave,
            )
            for criterio, clave in CLAVES_PESOS.items()
        }
    )
    st.button(
        "Restaurar valores originales",
        icon=":material/restart_alt:",
        on_click=restaurar_originales,
        width="stretch",
    )
    st.caption(
        "Los pesos se normalizan a suma 1. L2 conserva el ideal y los rangos "
        "de la matriz P1 original, incluso al filtrar ofertas."
    )

with st.container(key="introduccion"):
    st.title("Monitoreo de osos polares en la bahía de Hudson")
    st.caption(
        "Comparación de cinco ofertas simuladas para 20 sectores costeros durante "
        "10 semanas · Datos y método: BerrioZapataM.ipynb"
    )

with st.container(key="paisaje"):
    st.image(
        ASSETS / "oso-polar-costa.png",
        width="stretch",
        alt="Un oso polar camina por una costa nevada junto al agua y el hielo.",
    )
    st.caption("Paisaje ilustrativo generado con IA; no es una observación de la campaña.")

suma_pesos = pesos_ingresados.sum()
pesos_actuales = pesos_ingresados / suma_pesos if suma_pesos > 0 else None
admisibles = P1.index[
    (P1["Cobertura"] >= cobertura_minima)
    & (P1["Emisiones"] <= emisiones_maximas)
]

with st.container(border=True, key="recomendacion"):
    st.subheader("Recomendación por L2")
    if pesos_actuales is None:
        st.error("Ingresa al menos un peso mayor que cero para calcular L2.")
    elif len(admisibles) == 0:
        st.warning("Ninguna oferta simulada cumple los filtros seleccionados.")
    else:
        distancias_actuales = compromiso(BRECHAS_BASE, pesos_actuales)["L2"]
        ganadora = distancias_actuales.loc[admisibles].idxmin()
        st.markdown(f"**{ganadora} — {SERVICIOS[ganadora]}** · oferta simulada")
        with st.container(horizontal=True):
            st.metric("Cobertura", f"{P1.loc[ganadora, 'Cobertura']:.0f} %")
            st.metric("Emisiones", f"{P1.loc[ganadora, 'Emisiones']:.4f} t CO₂e")
            st.metric("Distancia L2", f"{distancias_actuales[ganadora]:.4f}")

st.subheader("Comparación de alternativas")
tabla = pd.DataFrame(
    {
        "Oferta": P1.index,
        "Servicio simulado": SERVICIOS.to_numpy(),
        "Costo (mil CAD)": P1["Costo"].to_numpy(),
        "Demora (días)": P1["Demora"].to_numpy(),
        "Cobertura (%)": P1["Cobertura"].to_numpy(),
        "Detección (%)": P1["Detección"].to_numpy(),
        "Emisiones (t CO₂e)": P1["Emisiones"].round(4).to_numpy(),
        "AHP · puesto base": PUESTOS_BASE["AHP"].to_numpy(),
        "L1 · puesto base": PUESTOS_BASE["L1"].to_numpy(),
        "L2 · puesto base": PUESTOS_BASE["L2"].to_numpy(),
        "L∞ · puesto base": PUESTOS_BASE["L∞"].to_numpy(),
    }
)
st.dataframe(
    tabla,
    hide_index=True,
    width="stretch",
    alt="Cinco ofertas simuladas con criterios, unidades y posiciones originales por AHP y compromiso.",
)
st.caption(
    "Las posiciones de la tabla son las del análisis base con pesos originales. "
    "Desliza la tabla horizontalmente para ver todas las columnas."
)

st.subheader("Análisis base")
st.caption(
    "Las gráficas utilizan P1 y los pesos originales. La sensibilidad reúne 20 "
    "juegos de pesos Dirichlet con semilla 26; los filtros no cambian este análisis."
)
col_cobertura = st.container(key="grafico-cobertura")
col_victorias = st.container(key="grafico-victorias")
with col_cobertura:
    with st.container(border=True):
        st.markdown("**Cobertura frente a emisiones**")
        puntos = pd.DataFrame(
            {
                "Oferta": IDS,
                "Emisiones (t CO₂e)": P1["Emisiones"].to_numpy(),
                "Cobertura (%)": P1["Cobertura"].to_numpy(),
            }
        )
        st.echarts_chart(
            {
                "dataset": {"source": puntos},
                "tooltip": {"trigger": "item"},
                "grid": {"left": 65, "right": 22, "top": 30, "bottom": 64},
                "xAxis": {
                    "type": "value",
                    "name": "Emisiones (t CO₂e)",
                    "nameLocation": "middle",
                    "nameGap": 35,
                    "min": 0,
                    "max": 5.6,
                },
                "yAxis": {
                    "type": "value",
                    "name": "Cobertura (%)",
                    "nameLocation": "middle",
                    "nameGap": 44,
                    "min": 60,
                    "max": 100,
                },
                "series": [
                    {
                        "type": "scatter",
                        "symbolSize": 16,
                        "itemStyle": {"color": "#347D95"},
                        "label": {"show": True, "formatter": "{@Oferta}", "position": "top"},
                        "encode": {
                            "x": "Emisiones (t CO₂e)",
                            "y": "Cobertura (%)",
                            "tooltip": [
                                "Oferta",
                                "Cobertura (%)",
                                "Emisiones (t CO₂e)",
                            ],
                        },
                    }
                ],
            },
            height=320,
            alt="C tiene mayor cobertura y emisiones; E cubre 83 % con 0,4662 toneladas de CO₂ equivalente.",
        )

with col_victorias:
    with st.container(border=True):
        st.markdown("**Victorias en 20 escenarios de sensibilidad**")
        conteos = pd.DataFrame(
            {"Oferta": IDS, "Victorias": VICTORIAS_BASE.to_numpy()}
        )
        st.echarts_chart(
            {
                "dataset": {"source": conteos},
                "tooltip": {"trigger": "item"},
                "grid": {"left": 52, "right": 20, "top": 28, "bottom": 55},
                "xAxis": {"type": "category", "name": "Oferta"},
                "yAxis": {"type": "value", "name": "Victorias", "min": 0, "max": 21, "interval": 5},
                "series": [
                    {
                        "type": "bar",
                        "itemStyle": {"color": "#347D95"},
                        "label": {"show": True, "position": "top"},
                        "encode": {"x": "Oferta", "y": "Victorias"},
                    }
                ],
            },
            height=320,
            alt="E gana los 20 escenarios de sensibilidad; A, B, C y D no ganan ninguno.",
        )

with st.container(key="habitat"):
    st.subheader("Hábitat ilustrado")
    st.image(
        ASSETS / "osa-y-cria.png",
        width="stretch",
        alt="Una osa polar y su cría descansan juntas sobre hielo costero junto al agua.",
    )
    st.caption(
        "Imagen ilustrativa generada con IA. Las ofertas, la matriz P1 y los "
        "resultados del análisis provienen del notebook y son simulados."
    )

