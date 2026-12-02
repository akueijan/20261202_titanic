"""Titanic 生存預測 Streamlit 範例。"""

from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier


st.set_page_config(page_title="Titanic 生存預測", page_icon="🚢")
st.title("🚢 Titanic 生存預測")
st.write("輸入乘客資料，使用隨機森林模型預測生存機率。")

DATA_PATH = Path(__file__).resolve().parent / "titanic.csv"
FEATURES = [
    "pclass", "sex", "age", "sibsp", "parch", "fare",
    "embarked_C", "embarked_Q", "embarked_S",
]


@st.cache_data
def load_data() -> pd.DataFrame:
    """讀取清理後的 CSV，若檔案不存在則提示先執行資料準備程式。"""
    return pd.read_csv(DATA_PATH)


try:
    data = load_data()
except FileNotFoundError:
    st.error("找不到 titanic.csv。請先執行 `python prepare_data.py` 產生資料檔。")
    st.stop()

# 每次啟動 app 時，以 CSV 全部資料訓練隨機森林。
X = data[FEATURES]
y = data["survived"]
model = RandomForestClassifier(n_estimators=300, random_state=42, class_weight="balanced")
model.fit(X, y)

st.caption(f"模型訓練資料：{len(data)} 筆乘客資料")

with st.form("passenger_form"):
    st.subheader("乘客資料")
    col1, col2 = st.columns(2)

    with col1:
        pclass = st.selectbox("船艙等級", [1, 2, 3], format_func=lambda value: f"{value} 等艙")
        sex_label = st.selectbox("性別", ["女性", "男性"])
        age = st.number_input("年齡", min_value=0.0, max_value=100.0, value=30.0, step=1.0)
        fare = st.number_input("票價", min_value=0.0, max_value=600.0, value=32.0, step=1.0)

    with col2:
        sibsp = st.number_input("同行兄弟姊妹／配偶人數", min_value=0, max_value=10, value=0, step=1)
        parch = st.number_input("同行父母／子女人數", min_value=0, max_value=10, value=0, step=1)
        embarked_label = st.selectbox("登船港口", ["南安普敦 (S)", "瑟堡 (C)", "昆士城 (Q)"])

    submitted = st.form_submit_button("預測生存結果", type="primary")

if submitted:
    # 將頁面上的中文選項轉回 CSV 使用的數值欄位。
    embarked_code = {"瑟堡 (C)": "C", "昆士城 (Q)": "Q", "南安普敦 (S)": "S"}[embarked_label]
    passenger = pd.DataFrame([{
        "pclass": pclass,
        "sex": 1 if sex_label == "女性" else 0,
        "age": age,
        "sibsp": sibsp,
        "parch": parch,
        "fare": fare,
        "embarked_C": int(embarked_code == "C"),
        "embarked_Q": int(embarked_code == "Q"),
        "embarked_S": int(embarked_code == "S"),
    }], columns=FEATURES)

    prediction = int(model.predict(passenger)[0])
    survival_probability = float(model.predict_proba(passenger)[0][1])
    if prediction:
        st.success(f"模型預測：較可能生還（生還機率 {survival_probability:.1%}）")
    else:
        st.warning(f"模型預測：較可能未生還（生還機率 {survival_probability:.1%}）")

    st.progress(survival_probability, text="預測生還機率")
    st.caption("此結果僅供教學示範，並非歷史事實判定。")
