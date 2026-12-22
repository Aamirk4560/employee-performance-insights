import pandas as pd
from streamlit.testing.v1 import AppTest

from insights import build_prompt, clean, compare_with_department

STAFF = pd.DataFrame(
    {
        "employee_id": [1, 2, 2, 3],
        "department": ["HR", "HR", "HR", "Legal"],
        "gender": ["f", "m", "m", "f"],
        "age": [30, 40, 40, 50],
        "previous_year_rating": [4.0, None, None, 2.0],
        "avg_training_score": [60, 80, 80, 90],
    }
)


def test_clean():
    data = clean(STAFF)
    assert len(data) == 3
    assert data["previous_year_rating"].tolist() == [4, 3, 2]


def test_comparison_uses_own_department():
    data = clean(STAFF)
    table = compare_with_department(data.iloc[0], data)
    assert table.loc["avg_training_score"].tolist() == [60, 70]


def test_prompt_leaves_out_private_columns():
    data = clean(STAFF)
    prompt = build_prompt(data.iloc[0], compare_with_department(data.iloc[0], data))
    assert "avg_training_score" in prompt
    for private in ("employee_id", "gender", "'age'"):
        assert private not in prompt


def test_app_generates_downloadable_insights(monkeypatch):
    monkeypatch.setattr("llm.ask", lambda prompt: "Offer a mentor.")
    app = AppTest.from_file("app.py", default_timeout=60).run()
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert "Offer a mentor." in app.markdown[-1].value
