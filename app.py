import pickle
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model.pickle"
ASSETS_DIR = ROOT / "assets"


@st.cache_resource
def load_model():
    with MODEL_PATH.open("rb") as file:
        artifact = pickle.load(file)
    return artifact["pipeline"], artifact["encoder"]


def show_eda_chart(filename, alt):
    chart_path = ASSETS_DIR / filename
    if chart_path.is_file():
        st.image(str(chart_path), width="stretch", alt=alt)
    else:
        st.info(f"График {filename} отсутствует в папке assets")


st.set_page_config(page_title="Оценка цены автомобиля", layout="wide")
st.title("Оценка цены автомобиля")

if not MODEL_PATH.is_file():
    st.error("Файл model.pickle отсутствует. Сохрани модель в части 5 ноутбука")
    st.stop()

pipeline, encoder = load_model()
cat_cols = encoder.feature_names_in_.tolist()
options = dict(
    zip(cat_cols, (values.tolist() for values in encoder.categories_), strict=True)
)

prediction_tab, eda_tab, weights_tab = st.tabs(
    ["Прогноз", "Анализ данных", "Веса Ridge"]
)

with prediction_tab:
    with st.form("car"):
        specs, categories = st.columns(2)
        with specs:
            year = st.number_input(
                "Год выпуска", 1900, date.today().year, 2015, format="%d", key="year"
            )
            km_driven = st.number_input(
                "Пробег, км", min_value=0, value=70_000, step=1_000, key="km_driven"
            )
            mileage = st.number_input(
                "Топливная экономичность",
                min_value=0.1,
                value=19.0,
                step=0.1,
                key="mileage",
            )
            engine = st.number_input(
                "Объём двигателя, см3", min_value=1, value=1_248, step=1, key="engine"
            )
            max_power = st.number_input(
                "Максимальная мощность, bhp",
                min_value=0.1,
                value=82.0,
                step=1.0,
                key="max_power",
            )

        with categories:
            fuel = st.selectbox(
                "Топливо",
                options["fuel"],
                index=options["fuel"].index("Diesel"),
                key="fuel",
            )
            seller = st.selectbox(
                "Тип продавца",
                options["seller_type"],
                index=options["seller_type"].index("Individual"),
                key="seller_type",
            )
            transmission = st.selectbox(
                "Коробка передач",
                options["transmission"],
                index=options["transmission"].index("Manual"),
                key="transmission",
            )
            owner = st.selectbox("Категория владельца", options["owner"], key="owner")
            seats = st.selectbox(
                "Число мест",
                options["seats"],
                index=options["seats"].index(5),
                key="seats",
            )

        submitted = st.form_submit_button("Рассчитать цену", type="primary")

    if submitted:
        car = pd.DataFrame(
            [
                {
                    "year": year,
                    "km_driven": km_driven,
                    "mileage": mileage,
                    "engine": engine,
                    "max_power": max_power,
                    "fuel": fuel,
                    "seller_type": seller,
                    "transmission": transmission,
                    "owner": owner,
                    "seats": seats,
                }
            ]
        )
        encoded = encoder.transform(car[cat_cols])
        features = pd.concat([car.drop(columns=cat_cols), encoded], axis=1)
        price = pipeline.predict(features.loc[:, pipeline.feature_names_in_])[0]
        if price > 0:
            st.metric("Прогноз цены", f"{price:,.0f}".replace(",", " "))
        else:
            st.warning(
                "Модель дала неположительную оценку. Проверь введённые характеристики"
            )

with eda_tab:
    left, right = st.columns(2)
    with left:
        st.subheader("Цены по типу коробки передач")
        show_eda_chart(
            "transmission.png",
            "У машин с автоматом выше медианная цена и больше разброс цен",
        )
    with right:
        st.subheader("Корреляции числовых признаков")
        show_eda_chart(
            "correlations.png",
            "Максимальная мощность сильнее всего положительно коррелирует с ценой",
        )

    with st.expander("Попарные графики на обучающей выборке"):
        show_eda_chart(
            "train_pairplot.png",
            "Распределения числовых признаков и их попарные связи на обучающих данных",
        )
    with st.expander("Попарные графики на тестовой выборке"):
        show_eda_chart(
            "test_pairplot.png",
            "Распределения числовых признаков и их попарные связи на тестовых данных",
        )


with weights_tab:
    weights = pd.Series(
        pipeline.named_steps["ridge"].coef_,
        index=pd.Index(pipeline.feature_names_in_, name="Признак"),
        name="Коэффициент",
    ).sort_values(key=lambda values: values.abs(), ascending=False)
    st.caption("Коэффициенты показаны для стандартизированных признаков")
    st.bar_chart(
        weights.reset_index(),
        x="Признак",
        y="Коэффициент",
        horizontal=True,
        sort=False,
        height=600,
        alt="Положительные и отрицательные коэффициенты 23 признаков модели Ridge",
    )
