import streamlit as st
import requests
import os
from dotenv import load_dotenv

load_dotenv()

API_URL = os.getenv("API_URL", "http://localhost:8000")
API_USER = os.getenv("API_USER", "admin")
API_PASSWORD = os.getenv("API_PASSWORD", "secret123")

st.set_page_config(page_title="ML Предсказание", page_icon="🤖")

st.title("Система предсказания классов")
st.write("Введите значения 5 признаков для получения предсказания от ML-модели.")


with st.form(key="prediction_form"):
    col1, col2 = st.columns(2)
    features = []
    with col1:
        f1 = st.number_input("Признак 1", min_value=0.0, max_value=100.0, step=0.1)
        f2 = st.number_input("Признак 2", min_value=0.0, max_value=100.0, step=0.1)
        f3 = st.number_input("Признак 3", min_value=0.0, max_value=100.0, step=0.1)
    with col2:
        f4 = st.number_input("Признак 4", min_value=0.0, max_value=100.0, step=0.1)
        f5 = st.number_input("Признак 5", min_value=0.0, max_value=100.0, step=0.1)
    
    features = [f1, f2, f3, f4, f5]
    submit_button = st.form_submit_button(label="Сделать предсказание")

if submit_button:
    with st.spinner("Модель обрабатывает ваш запрос"):
        try:
            
            response = requests.post(
                f"{API_URL}/predict",
                json={"features": features},
                auth=(API_USER, API_PASSWORD),
                timeout=5
            )
            
            
            if response.status_code == 401:
                st.error("Ошибка авторизации: неверный логин или пароль.")
            elif response.status_code == 422:
                st.error("Ошибка валидации: проверьте количество и тип признаков.")
            elif response.status_code >= 500:
                st.error("Внутренняя ошибка сервера модели.")
            else:
                response.raise_for_status()
                data = response.json()
                
                
                st.success("Предсказание успешно получено")
                st.metric(label="Предсказанный класс", value=data["prediction"])
                st.metric(label="Уверенность модели", value=f"{data['confidence']*100:.2f}%")
                
                st.subheader("Детали (Top-K):")
                for item in data["top_k"]:
                    st.progress(item["confidence"], text=f"{item['class']}: {item['confidence']*100:.2f}%")
                    
        except requests.exceptions.ConnectionError:
            st.error(" Не удалось подключиться к API. Убедитесь, что сервер запущен.")
        except Exception as e:
            st.error(f" Произошла непредвиденная ошибка: {str(e)}")


if st.sidebar.button(" Информация о модели"):
    try:
        info = requests.get(f"{API_URL}/info").json()
        st.sidebar.json(info)
    except:
        st.sidebar.error("Не удалось получить информацию")