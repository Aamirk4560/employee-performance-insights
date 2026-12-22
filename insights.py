"""Cleaning of employee data and prompts for performance insights."""

import pandas as pd

ID_COLUMN = "employee_id"


def clean(data: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicates and fix gaps in the columns that are present."""
    data = data.drop_duplicates().reset_index(drop=True)
    if "previous_year_rating" in data:
        rating = data["previous_year_rating"]
        data["previous_year_rating"] = rating.fillna(rating.median())
    if "education" in data:
        data["education"] = data["education"].fillna("Unknown")
    return data


def compare_with_department(employee: pd.Series, data: pd.DataFrame) -> pd.DataFrame:
    """Put an employee's numbers next to the average of their department."""
    department = data
    if "department" in data:
        department = data[data["department"] == employee["department"]]
    numeric = department.select_dtypes("number").columns.drop(ID_COLUMN, errors="ignore")
    return pd.DataFrame(
        {
            "Employee": employee[numeric].astype(float),
            "Department average": department[numeric].mean().round(2),
        }
    )


def build_prompt(employee: pd.Series, comparison: pd.DataFrame) -> str:
    # Age and gender are left out so that they cannot influence the advice,
    # and the ID because the model does not need it.
    private = [ID_COLUMN, "gender", "age"]
    details = employee.drop(private, errors="ignore").to_dict()
    averages = comparison["Department average"].drop(private, errors="ignore").to_dict()
    return (
        "You help managers support their employees.\n"
        f"Employee data: {details}\n"
        f"Department averages: {averages}\n\n"
        "In at most 150 words, summarise this employee's strengths, the areas to improve, "
        "and two or three specific actions. Use only the data given."
    )
