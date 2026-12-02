from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title='Стоимость автомобиля', page_icon='🚗', layout='wide')
BASE = Path(__file__).resolve().parent
URL = 'https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv'

@st.cache_resource
def load_model():
    with (BASE / 'model.pickle').open('rb') as f:
        return pickle.load(f)

@st.cache_data
def load_data():
    df = pd.read_csv(URL)
    df = df.drop_duplicates(subset=df.columns.drop('selling_price')).drop(columns='torque')
    for col in ['mileage', 'engine', 'max_power']:
        df[col] = df[col].astype(str).str.extract(r'([\d.]+)')[0].astype(float)
    df = df.fillna(df.select_dtypes(include='number').median())
    return df

st.title('🚗 Предсказание стоимости автомобиля')
page = st.sidebar.radio('Раздел', ['EDA', 'Предсказание', 'Коэффициенты модели'])
if page == 'EDA':
    st.header('Анализ обучающих данных')
    try:
        df = load_data()
    except Exception as e:
        st.error(f'Не удалось загрузить данные: {e}')
        st.stop()
    st.write('Количество автомобилей:', len(df))
    st.dataframe(df.head(10))
    st.dataframe(df.describe())
    fig, ax = plt.subplots()
    sns.histplot(df['selling_price'], bins=50, ax=ax)
    ax.set_xlabel('Цена'); ax.set_title('Распределение стоимости')
    st.pyplot(fig); plt.close(fig)
    col = st.selectbox('Числовой признак', df.select_dtypes(include='number').columns.drop('selling_price'))
    fig, ax = plt.subplots()
    sns.scatterplot(data=df, x=col, y='selling_price', alpha=.4, ax=ax)
    st.pyplot(fig); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(df.select_dtypes(include='number').corr(), annot=True, fmt='.2f', cmap='coolwarm', ax=ax)
    st.pyplot(fig); plt.close(fig)
else:
    try:
        data = load_model()
        model, scaler, y_scaler = data['model'], data['scaler'], data['y_scaler']
        features = list(data['features'])
    except Exception as e:
        st.error(f'Не удалось загрузить model.pickle: {e}')
        st.stop()
    if page == 'Предсказание':
        st.header('Предсказание цены с ElasticNet')
        st.caption('Модель использует числовые признаки. Цена в единицах исходного датасета.')
        defaults = {'year': 2014, 'km_driven': 70000, 'mileage': 19.37, 'engine': 1248, 'max_power': 81.86, 'seats': 5}
        labels = {'year':'Год выпуска', 'km_driven':'Пробег (км)', 'mileage':'Экономичность (как в датасете)', 'engine':'Объём двигателя (см³)', 'max_power':'Мощность (л.с.)', 'seats':'Количество мест'}
        def predict(frame):
            x = frame[features].copy()
            for col in features:
                if col in ['mileage', 'engine', 'max_power']:
                    x[col] = x[col].astype(str).str.extract(r'([\d.]+)')[0]
                x[col] = pd.to_numeric(x[col], errors='coerce')
            if 'median_values' in data:
                x = x.fillna(pd.Series(data['median_values']))
            if x.isna().any().any() or not np.isfinite(x.to_numpy(dtype=float)).all():
                raise ValueError('Заполните все числовые признаки корректными значениями.')
            for col in ['engine','seats']:
                if col in x:
                    x[col] = x[col].astype(int)
            return y_scaler.inverse_transform(model.predict(scaler.transform(x)).reshape(-1, 1)).ravel()
        mode = st.radio('Способ ввода', ['Один автомобиль', 'CSV-файл'])
        if mode == 'Один автомобиль':
            with st.form('car'):
                values = {f: st.number_input(labels.get(f,f), min_value=0.0, value=float(defaults.get(f,0))) for f in features}
                submit = st.form_submit_button('Предсказать стоимость')
            if submit:
                try:
                    price = predict(pd.DataFrame([values]))[0]
                    st.metric('Предсказанная стоимость', f'{price:,.0f}')
                    if price < 0: st.warning('Модель выдала отрицательную цену: прогноз ненадёжен.')
                except Exception as e: st.error(str(e))
        else:
            st.write('Необходимые столбцы:', ', '.join(features))
            st.download_button('Скачать пример CSV', pd.DataFrame([{f: defaults.get(f,0) for f in features}]).to_csv(index=False), 'example.csv', 'text/csv')
            uploaded = st.file_uploader('Загрузите CSV', type='csv')
            if uploaded is not None:
                try:
                    frame = pd.read_csv(uploaded)
                    frame['predicted_price'] = predict(frame)
                    st.dataframe(frame)
                    st.download_button('Скачать прогнозы', frame.to_csv(index=False), 'predictions.csv', 'text/csv')
                    if (frame['predicted_price'] < 0).any(): st.warning('Некоторые прогнозы отрицательны.')
                except Exception as e: st.error(str(e))
    else:
        st.header('Коэффициенты ElasticNet')
        weights = pd.Series(np.asarray(model.coef_).ravel(), index=features).sort_values()
        fig, ax = plt.subplots()
        weights.plot.barh(ax=ax)
        ax.axvline(0, color='black', linewidth=.8)
        ax.set_xlabel('Коэффициент стандартизованной модели')
        st.pyplot(fig); plt.close(fig)
        st.dataframe(weights.rename('Коэффициент'))
        st.caption('Положительный вес увеличивает прогноз, отрицательный уменьшает его при прочих равных. Веса относятся к стандартизованным признакам.')
