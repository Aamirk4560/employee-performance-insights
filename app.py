import pandas as pd
import streamlit as st

from insights import ID_COLUMN, build_prompt, clean, compare_with_department
from llm import LLMError, ask

SAMPLE_FILE = "data/employees_dataset.csv"
MAX_EMPLOYEES = 10

st.set_page_config(page_title="Employee Performance Insights", page_icon="📈", layout="wide")
st.title("📈 Employee Performance Insights")
st.write("Compare employees with their department and get suggestions for supporting them.")

uploaded = st.sidebar.file_uploader("Upload a CSV file", type="csv")
st.sidebar.caption("Without a file, the app uses the sample dataset.")
st.sidebar.info("Generating insights sends the selected rows to Groq, without ID, age and gender.")


@st.cache_data
def load(file) -> pd.DataFrame:
    return clean(pd.read_csv(file))


data = load(uploaded or SAMPLE_FILE)
if ID_COLUMN not in data.columns:
    st.error(f"The CSV needs an '{ID_COLUMN}' column.")
    st.stop()

st.subheader("Data")
st.dataframe(data.head(100), height=220)
st.caption(f"{len(data):,} employees. The first 100 are shown.")

ids = st.multiselect(
    "Employees to analyse",
    data[ID_COLUMN].unique(),
    default=data[ID_COLUMN].head(1).tolist(),
    max_selections=MAX_EMPLOYEES,
)
selected = data[data[ID_COLUMN].isin(ids)].drop_duplicates(ID_COLUMN)
comparisons = {}
for _, employee in selected.iterrows():
    comparisons[employee[ID_COLUMN]] = compare_with_department(employee, data)
    with st.expander(f"Employee {employee[ID_COLUMN]} compared with the department"):
        st.dataframe(comparisons[employee[ID_COLUMN]])

if st.button("Generate insights", type="primary", disabled=selected.empty):
    try:
        with st.spinner("Generating insights..."):
            texts = [
                ask(build_prompt(employee, comparisons[employee[ID_COLUMN]]))
                for _, employee in selected.iterrows()
            ]
    except LLMError as error:
        st.error(str(error))
    else:
        st.session_state.insights = selected.assign(insights=texts)

if "insights" in st.session_state:
    results = st.session_state.insights
    st.subheader("Insights")
    for _, row in results.iterrows():
        st.markdown(f"**Employee {row[ID_COLUMN]}**\n\n{row['insights']}")
    st.download_button(
        "Download insights",
        data=results.to_csv(index=False),
        file_name="employee_performance_with_insights.csv",
        mime="text/csv",
    )
