
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import calendar
import sys
from pathlib import Path
from datetime import date

# =====================================================
# 1. PROJECT CONFIGURATION + SQLITE DATABASE
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

# Make project root available for importing src.database
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.database import (
    create_tables,
    add_expense as db_add_expense,
    get_all_expenses,
    update_expense as db_update_expense,
    delete_expense as db_delete_expense,
    save_monthly_budget,
    save_category_budget,
    get_category_budgets,
    get_all_budgets,
    delete_month as db_delete_month
)

DATA_PATH = BASE_DIR / "dataset"
MODEL_PATH = BASE_DIR / "models"

DATA_PATH.mkdir(exist_ok=True)
MODEL_PATH.mkdir(exist_ok=True)

# Create tables safely. This does not re-import CSV/JSON on every rerun.
create_tables()

CATEGORIES = [
    "Food",
    "Transportation",
    "Shopping",
    "Personal",
    "Healthcare",
    "Education",
    "Entertainment",
    "Housing",
    "Savings/Investments",
    "Debt Payments",
    "Miscellaneous"
]

EXPENSE_COLUMNS = [
    "id", "date", "description", "category",
    "amount", "anomaly_status"
]

st.set_page_config(
    page_title="AI Expense Intelligence",
    page_icon="💎",
    layout="wide"
)

# =====================================================
# 2. CUSTOM CSS
# =====================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #0b1120;
    color: #f1f5f9;
}

[data-testid="stSidebar"] {
    background: #111b2e;
}

[data-testid="stMetric"] {
    background: #17243a;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #293b55;
}

h1, h2, h3 {
    color: #f8fafc;
}

.stButton button {
    border-radius: 9px;
    font-weight: 600;
}

div[data-testid="stForm"] {
    background: #111b2e;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #293b55;
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# 3. SQLITE DATABASE DATA LOADING
# =====================================================

def load_expenses():

    records = get_all_expenses()
    df = pd.DataFrame(records, columns=EXPENSE_COLUMNS)

    if df.empty:
        return pd.DataFrame(columns=EXPENSE_COLUMNS).assign(
            date=pd.Series(dtype="datetime64[ns]"),
            amount=pd.Series(dtype="float64")
        )

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    df = df.dropna(subset=["date", "amount"])

    return df.reset_index(drop=True)


def load_budgets():

    result = {}

    for record in get_all_budgets():
        month = record["month"]
        result[month] = {
            "total": float(record["total"]),
            "categories": get_category_budgets(month)
        }

    return result


personal_df = load_expenses()
budgets = load_budgets()

# =====================================================
# 5. MODEL LOADING
# =====================================================

@st.cache_resource
def load_models():

    models = {}

    model_files = {
        "classifier": "expense_classifier.pkl",
        "anomaly": "expense_anomaly.pkl",
        "regression": "expense_regression.pkl"
    }

    for key, filename in model_files.items():

        path = MODEL_PATH / filename

        if path.exists():

            try:
                models[key] = joblib.load(path)

            except Exception:
                models[key] = None

        else:
            models[key] = None

    return models


models = load_models()

classifier = models.get("classifier")
anomaly_model = models.get("anomaly")
regression_model = models.get("regression")

# =====================================================
# 6. HELPER FUNCTIONS
# =====================================================

def month_key(selected_date):

    return selected_date.strftime("%Y-%m")


def get_month_data(month):

    if personal_df.empty:
        return personal_df.copy()

    return personal_df[
        personal_df["date"].dt.strftime("%Y-%m") == month
    ].copy()


def get_month_budget(month):

    return budgets.get(
        month,
        {"total": 0, "categories": {}}
    )


def format_money(value):

    return f"Rs. {value:,.2f}"


def classify_expense_description(description, confidence_threshold=0.35):
    """Classify common expenses with keyword rules, then use the trained ML model."""
    import re

    text = str(description).strip().lower()

    if len(text) < 2 or not any(ch.isalpha() for ch in text):
        return None, 0.0, "Please enter a meaningful expense description."

    if classifier is None:
        return None, 0.0, "Classification model is not available."

    # Common phrases are handled before the ML model because short descriptions
    # can receive low TF-IDF confidence even when their meaning is clear.
    # A score of -1.0 identifies a keyword-rule match; it is NOT an ML probability.
    keyword_rules = {
        "Food": [
            "grocery", "groceries", "supermarket", "vegetables", "fruits",
            "restaurant", "dinner", "lunch", "breakfast", "food", "meal",
            "food delivery", "takeaway"
        ],
        "Housing": [
            "electricity", "electric bill", "electricity bill", "utility bill",
            "rent", "mortgage", "water bill", "gas bill", "home repair",
            "house repair"
        ],
        "Transportation": [
            "taxi", "uber", "careem", "petrol", "fuel", "bus fare",
            "train fare", "metro", "parking", "toll", "transport fare",
            "ride fare"
        ],
        "Healthcare": [
            "fever", "flu", "cough", "headache", "migraine", "toothache",
            "allergy", "infection", "medicine", "medication", "doctor",
            "hospital", "clinic", "pharmacy", "tablet", "syrup", "injection",
            "treatment", "checkup", "check up", "prescription", "dental",
            "dentist", "blood test", "lab test", "x ray", "x-ray", "xray",
            "ambulance", "surgery", "medical bill", "health insurance",
            "vaccination", "vaccine", "physiotherapy", "paracetamol",
            "panadol", "antibiotic", "painkiller", "bandage", "medical test",
            "medical fee", "cold medicine"
        ],
        "Education": [
            "tuition", "textbook", "school fee", "college fee",
            "university fee", "course fee", "school supplies", "course book"
        ],
        "Entertainment": [
            "movie", "cinema", "concert", "gaming", "video game",
            "entertainment", "netflix subscription", "music subscription"
        ],
        "Shopping": [
            "clothes", "clothing", "shoes", "shopping", "electronics",
            "accessories", "online shopping"
        ],
        "Debt Payments": [
            "loan payment", "debt payment", "credit card payment",
            "loan installment", "loan repayment"
        ],
        "Savings/Investments": [
            "savings", "investment", "stock purchase", "mutual fund",
            "ira deposit", "emergency savings"
        ],
        "Personal": [
            "haircut", "salon", "personal care", "gym membership",
            "beauty products", "personal grooming"
        ]
    }

    # Match complete words/phrases to avoid accidental partial-word matches.
    for category, keywords in keyword_rules.items():
        for keyword in keywords:
            pattern = r"(?<![a-z0-9])" + re.escape(keyword) + r"(?![a-z0-9])"
            if re.search(pattern, text):
                return category, -1.0, None

    try:
        # Reject descriptions that have no overlap with the model vocabulary.
        vectorizer = None
        if hasattr(classifier, "named_steps"):
            for step in classifier.named_steps.values():
                if hasattr(step, "vocabulary_") and hasattr(step, "transform"):
                    vectorizer = step
                    break

        if vectorizer is not None:
            features = vectorizer.transform([text])
            if features.nnz == 0:
                return None, 0.0, (
                    "Unknown Category: this description does not match the "
                    "expense vocabulary learned by the AI model. Describe the "
                    "expense more clearly or select a category manually."
                )

        prediction = classifier.predict([text])[0]
        confidence = 1.0

        if hasattr(classifier, "predict_proba"):
            confidence = float(np.max(classifier.predict_proba([text])[0]))

        if prediction not in CATEGORIES:
            return None, confidence, "Unknown Category: unsupported category predicted."

        if confidence < confidence_threshold:
            return None, confidence, (
                f"AI confidence is too low ({confidence:.1%}). "
                "Enter a more detailed description or select a category manually."
            )

        return prediction, confidence, None

    except Exception as error:
        return None, 0.0, f"Could not classify this description: {error}"



def get_anomaly_status(amount, category):

    if anomaly_model is None:
        return "Not Checked"

    try:
        amount = float(amount)

        if not np.isfinite(amount) or amount <= 0:
            return "Not Checked"

        # Load historical training data
        dataset_path = (
            Path(__file__).resolve().parent.parent
            / "dataset"
            / "cleaned_expenses.csv"
        )

        training_df = pd.read_csv(dataset_path)

        # Flag expenses above the historical maximum
        historical_max = float(training_df["amount"].max())

        if amount > historical_max:
            return "Anomaly"

        # Isolation Forest prediction
        input_data = pd.DataFrame({
            "log_amount": [np.log1p(amount)],
            "category": [category]
        })

        prediction = anomaly_model.predict(input_data)[0]

        return "Anomaly" if prediction == -1 else "Normal"

    except Exception as e:
        print("Anomaly Detection Error:", e)
        return "Not Checked"



def add_expense(expense_date, description, category, amount):

    anomaly_status = get_anomaly_status(float(amount), category)

    db_add_expense(
        expense_date.strftime("%Y-%m-%d") if hasattr(expense_date, "strftime") else str(expense_date),
        description,
        category,
        float(amount),
        anomaly_status
    )


def available_months():

    months = set(budgets.keys())

    if not personal_df.empty:

        months.update(
            personal_df["date"].dt.strftime("%Y-%m").tolist()
        )

    months.add(date.today().strftime("%Y-%m"))

    return sorted(months, reverse=True)


def month_label(month):

    year, month_number = map(int, month.split("-"))

    return f"{calendar.month_name[month_number]} {year}"


def show_page_header(title, subtitle):

    st.title(title)
    st.caption(subtitle)
    st.divider()


# =====================================================
# 7. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.title("💎 AI Expense Intelligence")
st.sidebar.caption("Personal Finance Dashboard")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Manage Months",
        "My Budget",
        "Add New Expense",
        "Manage Expenses",
        "Expense Analytics",
        "AI Classification",
        "Anomaly Detection",
        "Future Prediction"
    ]
)

st.sidebar.divider()

st.sidebar.metric(
    "Personal Transactions",
    len(personal_df)
)

# =====================================================
# 8. OVERVIEW
# =====================================================

if page == "Overview":

    show_page_header(
        "Dashboard Overview",
        "Your personal financial overview"
    )

    months = available_months()

    selected_month = st.selectbox(
        "Select Month",
        months,
        format_func=month_label
    )

    month_df = get_month_data(selected_month)
    month_budget = get_month_budget(selected_month)

    total_budget = float(month_budget.get("total", 0))
    total_spent = float(month_df["amount"].sum())
    remaining = total_budget - total_spent

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Monthly Budget",
        format_money(total_budget)
    )

    col2.metric(
        "Total Spent",
        format_money(total_spent)
    )

    col3.metric(
        "Remaining",
        format_money(remaining),
        delta_color="normal"
    )

    col4.metric(
        "Transactions",
        len(month_df)
    )

    st.divider()

    st.subheader("Monthly Budget Progress")

    if total_budget > 0:

        progress = min(total_spent / total_budget, 1.0)

        st.progress(progress)

        st.write(
            f"{(total_spent / total_budget) * 100:.1f}% budget used"
        )

        if total_spent > total_budget:
            st.error("You have exceeded your monthly budget!")

        elif progress >= 0.8:
            st.warning("Warning: You have used 80% or more of your budget.")

        else:
            st.success("Your spending is within budget.")

    else:
        st.info("Set your monthly budget from My Budget.")

    st.divider()

    if month_df.empty:

        st.info(
            "No personal expenses found for this month. "
            "Add your first expense to get started."
        )

    else:

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Category-wise Spending")

            category_data = (
                month_df.groupby("category")["amount"]
                .sum()
                .sort_values(ascending=False)
            )

            st.bar_chart(category_data)

        with col2:

            st.subheader("Daily Spending")

            daily_data = (
                month_df.groupby(
                    month_df["date"].dt.date
                )["amount"].sum()
            )

            st.line_chart(daily_data)

        st.subheader("Recent Transactions")

        recent = month_df.sort_values(
            "date", ascending=False
        ).head(10)

        st.dataframe(
            recent[
                ["date", "description", "category", "amount"]
            ],
            use_container_width=True,
            hide_index=True
        )

# =====================================================
# 9. MANAGE MONTHS
# =====================================================

elif page == "Manage Months":

    show_page_header(
        "Manage Months",
        "Create new months and manage existing monthly records"
    )

    st.subheader("➕ Create New Month")

    with st.form("create_month_form"):

        new_month_date = st.date_input(
            "Choose Month",
            value=date.today(),
            help="Select any date from the month you want to create."
        )

        create_month = st.form_submit_button(
            "Create Month",
            use_container_width=True
        )

        if create_month:

            new_month = month_key(new_month_date)

            if new_month in budgets or new_month in available_months():

                st.warning(
                    f"{month_label(new_month)} already exists."
                )

            else:

                save_monthly_budget(new_month, 0)
                budgets = load_budgets()

                st.success(
                    f"{month_label(new_month)} created successfully."
                )

                st.rerun()

    st.divider()

    st.subheader("📅 Existing Months")

    months = available_months()

    for month in months:

        month_df = get_month_data(month)
        month_budget = get_month_budget(month)

        total_spent = float(month_df["amount"].sum())
        total_budget = float(month_budget.get("total", 0))

        with st.expander(month_label(month)):

            col1, col2, col3 = st.columns(3)

            col1.metric("Budget", format_money(total_budget))
            col2.metric("Spent", format_money(total_spent))
            col3.metric("Transactions", len(month_df))

            st.caption(
                "Deleting a month will also delete its expenses and budget."
            )

            confirm_key = f"confirm_month_{month}"

            confirmed = st.checkbox(
                f"I understand that deleting {month_label(month)} "
                "will permanently delete its records.",
                key=confirm_key
            )

            if st.button(
                f"Delete {month_label(month)}",
                key=f"delete_month_{month}",
                disabled=not confirmed
            ):

                db_delete_month(month)
                personal_df = load_expenses()
                budgets = load_budgets()

                st.success(
                    f"{month_label(month)} and its records deleted."
                )

                st.rerun()

# =====================================================
# 10. MY BUDGET
# =====================================================

elif page == "My Budget":

    show_page_header(
        "My Budget",
        "Set monthly and category-wise spending limits"
    )

    selected_month = st.selectbox(
        "Select Month",
        available_months(),
        format_func=month_label
    )

    current_budget = get_month_budget(selected_month)
    category_budgets = current_budget.get("categories", {})

    month_df = get_month_data(selected_month)

    with st.form("budget_form"):

        st.subheader("Total Monthly Budget")

        total_budget_input = st.number_input(
            "Monthly Budget (Rs.)",
            min_value=0.0,
            value=float(current_budget.get("total", 0)),
            step=500.0
        )

        st.subheader("Category-wise Budgets")

        new_category_budgets = {}

        col1, col2 = st.columns(2)

        for index, category in enumerate(CATEGORIES):

            target_col = col1 if index % 2 == 0 else col2

            with target_col:

                new_category_budgets[category] = st.number_input(
                    category,
                    min_value=0.0,
                    value=float(category_budgets.get(category, 0)),
                    step=100.0,
                    key=f"budget_{selected_month}_{category}"
                )

        save_budget = st.form_submit_button(
            "Save Budget",
            use_container_width=True
        )

        if save_budget:

            category_total = sum(new_category_budgets.values())

            if total_budget_input <= 0:

                st.error("Please enter a monthly budget greater than zero.")

            elif category_total > total_budget_input:

                st.error(
                    "Category budgets cannot exceed the total monthly budget."
                )

            else:

                save_monthly_budget(selected_month, total_budget_input)

                for category_name, category_amount in new_category_budgets.items():
                    save_category_budget(
                        selected_month,
                        category_name,
                        category_amount
                    )

                budgets = load_budgets()

                st.success("Budget saved successfully!")

                st.rerun()

    st.divider()

    st.subheader("Budget Summary")

    total_budget = float(current_budget.get("total", 0))
    total_spent = float(month_df["amount"].sum())

    col1, col2, col3 = st.columns(3)

    col1.metric("Budget", format_money(total_budget))
    col2.metric("Spent", format_money(total_spent))
    col3.metric("Remaining", format_money(total_budget - total_spent))

    for category in CATEGORIES:

        limit = float(category_budgets.get(category, 0))

        spent = float(
            month_df.loc[
                month_df["category"] == category, "amount"
            ].sum()
        )

        if limit > 0:

            st.write(f"**{category}** — {format_money(spent)} / {format_money(limit)}")

            st.progress(min(spent / limit, 1.0))

            if spent > limit:
                st.error(f"{category} budget exceeded!")

# =====================================================
# 11. ADD NEW EXPENSE
# =====================================================

elif page == "Add New Expense":

    show_page_header(
        "Add New Expense",
        "Record your personal daily expenses"
    )

    with st.form("add_expense_form"):

        expense_date = st.date_input("Expense Date", value=date.today())

        description = st.text_input(
            "Description",
            placeholder="Example: Dinner at restaurant"
        )

        amount = st.number_input(
            "Amount (Rs.)",
            min_value=0.0,
            step=100.0
        )

        category_option = st.selectbox(
            "Category",
            ["AI Auto Detect"] + CATEGORIES
        )

        submitted = st.form_submit_button(
            "Save Expense",
            use_container_width=True
        )

    if submitted:

        if not description.strip():
            st.error("Please enter an expense description.")

        elif amount <= 0:
            st.error("Amount must be greater than zero.")

        elif category_option == "AI Auto Detect":
            category, confidence, error_message = (
                classify_expense_description(description)
            )

            if error_message:
                st.error(error_message)
                st.info(
                    "Try a clear expense description such as 'Bought groceries', "
                    "'Paid electricity bill', or 'Taxi fare'. You can also "
                    "select a category manually."
                )
                st.stop()

            add_expense(expense_date, description.strip(), category, amount)
            if confidence < 0:
                st.success(
                    f"Expense saved! Category: {category} "
                    "(matched using common expense keywords)"
                )
            else:
                st.success(
                    f"Expense saved! Category: {category} "
                    f"(ML model confidence: {confidence:.1%})"
                )
            st.rerun()

        else:
            # A category explicitly selected by the user is accepted.
            add_expense(
                expense_date,
                description.strip(),
                category_option,
                amount
            )
            st.success(f"Expense saved! Category: {category_option}")
            st.rerun()

elif page == "Manage Expenses":

    show_page_header(
        "Manage Expenses",
        "Edit or delete your personal expense records"
    )

    if personal_df.empty:

        st.info("No expenses available. Add an expense first.")

    else:

        selected_month = st.selectbox(
            "Filter by Month",
            available_months(),
            format_func=month_label
        )

        month_df = get_month_data(selected_month)

        if month_df.empty:

            st.info("No expenses found in this month.")

        else:

            st.subheader("All Expenses")

            display_df = month_df.copy()

            display_df["date"] = display_df["date"].dt.strftime("%Y-%m-%d")

            st.dataframe(
                display_df[
                    ["date", "description", "category", "amount"]
                ],
                use_container_width=True,
                hide_index=True
            )

            st.divider()

            # UPDATE EXPENSE

            st.subheader("✏️ Update Expense")

            expense_options = {}

            for _, row in month_df.iterrows():

                label = (
                    f"{row['date'].strftime('%Y-%m-%d')} | "
                    f"{row['description']} | "
                    f"Rs. {row['amount']:,.2f}"
                )

                expense_options[label] = row["id"]

            selected_label = st.selectbox(
                "Select Expense to Update",
                list(expense_options.keys())
            )

            selected_id = expense_options[selected_label]

            selected_row = month_df[
                month_df["id"].astype(str) == str(selected_id)
            ].iloc[0]

            with st.form("update_expense_form"):

                updated_date = st.date_input(
                    "Update Date",
                    value=selected_row["date"].date()
                )

                updated_description = st.text_input(
                    "Update Description",
                    value=str(selected_row["description"])
                )

                current_category = selected_row["category"]

                category_index = (
                    CATEGORIES.index(current_category)
                    if current_category in CATEGORIES else 0
                )

                updated_category = st.selectbox(
                    "Update Category",
                    CATEGORIES,
                    index=category_index
                )

                updated_amount = st.number_input(
                    "Update Amount",
                    min_value=0.01,
                    value=float(selected_row["amount"]),
                    step=100.0
                )

                update_button = st.form_submit_button(
                    "Save Changes",
                    use_container_width=True
                )

                if update_button:

                    if not updated_description.strip():

                        st.error("Description cannot be empty.")

                    else:

                        updated = db_update_expense(
                            selected_id,
                            updated_date.strftime("%Y-%m-%d"),
                            updated_description.strip(),
                            updated_category,
                            float(updated_amount),
                            get_anomaly_status(updated_amount, updated_category)
                        )

                        if not updated:
                            st.error("Expense could not be updated. Please try again.")
                            st.stop()

                        personal_df = load_expenses()

                        st.success("Expense updated successfully!")

                        st.rerun()

            st.divider()

            # DELETE EXPENSE

            st.subheader("🗑️ Delete Expense")

            confirm_delete = st.checkbox(
                "I confirm that I want to permanently delete the selected expense.",
                key="confirm_single_delete"
            )

            if st.button(
                "Delete Selected Expense",
                disabled=not confirm_delete,
                type="primary"
            ):

                deleted = db_delete_expense(selected_id)

                if not deleted:
                    st.error("Expense could not be deleted. Please try again.")
                    st.stop()

                personal_df = load_expenses()

                st.success("Expense deleted successfully!")

                st.rerun()

# =====================================================
# 13. EXPENSE ANALYTICS
# =====================================================

elif page == "Expense Analytics":

    show_page_header(
        "Expense Analytics",
        "Analyze your personal spending patterns"
    )

    if personal_df.empty:

        st.info("Add personal expenses to see analytics.")

    else:

        selected_month = st.selectbox(
            "Select Month",
            available_months(),
            format_func=month_label
        )

        month_df = get_month_data(selected_month)

        if month_df.empty:

            st.info("No data available for this month.")

        else:

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Total Expenses",
                format_money(month_df["amount"].sum())
            )

            col2.metric(
                "Average Expense",
                format_money(month_df["amount"].mean())
            )

            col3.metric(
                "Highest Expense",
                format_money(month_df["amount"].max())
            )

            st.subheader("Category-wise Analysis")

            category_data = (
                month_df.groupby("category")["amount"]
                .sum()
                .sort_values(ascending=False)
            )

            st.bar_chart(category_data)

            st.subheader("Expense History")

            st.dataframe(
                month_df[
                    ["date", "description", "category", "amount"]
                ].sort_values("date", ascending=False),
                use_container_width=True,
                hide_index=True
            )

            csv_data = month_df.to_csv(index=False).encode("utf-8")

            st.download_button(
                "Download Monthly Expenses CSV",
                csv_data,
                file_name=f"expenses_{selected_month}.csv",
                mime="text/csv"
            )

# =====================================================
# 14. AI CLASSIFICATION
# =====================================================

elif page == "AI Classification":

    show_page_header(
        "AI Expense Classification",
        "Predict an expense category using Machine Learning"
    )

    if classifier is None:
        st.error("Classification model not found. Check models folder.")

    else:
        description = st.text_input(
            "Enter Expense Description",
            placeholder="Example: Bought groceries from supermarket"
        )

        if st.button("Predict Category"):

            if not description.strip():
                st.warning("Please enter a description.")

            else:
                prediction, confidence, error_message = (
                    classify_expense_description(description)
                )

                if error_message:
                    st.error(error_message)
                    st.caption(
                        "Try a clearer expense description or choose a category "
                        "manually when adding an expense."
                    )

                else:
                    if confidence < 0:
                        st.success(
                            f"Predicted Category: {prediction} "
                            "| Matched using common expense keywords"
                        )
                        st.caption(
                            "This is a keyword-rule match, not a probability "
                            "generated by the Logistic Regression model."
                        )
                    else:
                        st.success(
                            f"Predicted Category: {prediction} "
                            f"| ML model confidence: {confidence:.1%}"
                        )

                        if hasattr(classifier, "predict_proba"):
                            probabilities = classifier.predict_proba([description])[0]

                            probability_df = pd.DataFrame({
                                "Category": classifier.classes_,
                                "Probability": probabilities
                            }).sort_values(
                                "Probability", ascending=False
                            )

                            probability_df["Probability"] *= 100
                            st.subheader("Model Prediction Probabilities")
                            st.bar_chart(
                                probability_df.set_index("Category")
                            )

elif page == "Anomaly Detection":

    show_page_header(
        "AI Anomaly Detection",
        "Identify unusual spending patterns in your expenses"
    )

    if anomaly_model is None:

        st.error("Anomaly model not found. Check models folder.")

    else:

        if personal_df.empty:

            st.info("Add personal expenses to analyze unusual spending.")

        else:

            anomaly_df = personal_df[
                personal_df["anomaly_status"] == "Anomaly"
            ]

            normal_df = personal_df[
                personal_df["anomaly_status"] == "Normal"
            ]

            col1, col2, col3 = st.columns(3)

            col1.metric("Total Transactions", len(personal_df))
            col2.metric("Normal", len(normal_df))
            col3.metric("Anomalies", len(anomaly_df))

            st.subheader("Unusual Expenses")

            if anomaly_df.empty:

                st.success("No unusual expenses detected.")

            else:

                st.warning(
                    "An anomaly means an unusual pattern, not confirmed fraud."
                )

                st.dataframe(
                    anomaly_df[
                        ["date", "description", "category", "amount"]
                    ],
                    use_container_width=True,
                    hide_index=True
                )

        st.divider()

        st.subheader("Test an Expense")

        with st.form("anomaly_test_form"):

            test_amount = st.number_input(
                "Amount",
                min_value=0.01,
                value=1000.0
            )

            test_category = st.selectbox(
                "Category",
                CATEGORIES
            )

            test_button = st.form_submit_button("Check Expense")

            if test_button:

                result = get_anomaly_status(
                    test_amount,
                    test_category
                )

                if result == "Anomaly":
                    st.warning("AI detected an unusual expense.")

                elif result == "Normal":
                    st.success("AI classified this expense as normal.")

                else:
                    st.error("Could not check this expense.")

# =====================================================
# 16. FUTURE PREDICTION
# =====================================================



elif page == "Future Prediction":

    show_page_header(
        "2027 Expense Prediction",
        "Dynamic AI forecasting based on your personal expenses"
    )

    try:

        # =====================================
        # 1. LOAD PERSONAL EXPENSES FROM SQLITE
        # =====================================

        personal_expenses = get_all_expenses()

        if not personal_expenses:

            st.warning(
                "No personal expenses found. "
                "Please add expenses to generate a prediction."
            )

        else:

            expense_df = pd.DataFrame(personal_expenses)

            expense_df["date"] = pd.to_datetime(
                expense_df["date"],
                errors="coerce"
            )

            expense_df["amount"] = pd.to_numeric(
                expense_df["amount"],
                errors="coerce"
            )

            expense_df = expense_df.dropna(
                subset=["date", "amount"]
            )

            expense_df = expense_df[
                expense_df["amount"] >= 0
            ].copy()

            if expense_df.empty:

                st.warning(
                    "No valid personal expense records available."
                )

            else:

                # =====================================
                # 2. MONTHLY PERSONAL EXPENSES
                # =====================================

                expense_df["month"] = (
                    expense_df["date"]
                    .dt.to_period("M")
                    .astype(str)
                )

                monthly_df = (
                    expense_df.groupby("month")["amount"]
                    .sum()
                    .reset_index()
                    .sort_values("month")
                )

                monthly_df["month_number"] = (
                    pd.PeriodIndex(
                        monthly_df["month"],
                        freq="M"
                    ).asi8
                )

                # =====================================
                # 3. DYNAMIC LINEAR REGRESSION
                # =====================================

                x = monthly_df["month_number"].to_numpy(
                    dtype=float
                )

                y = monthly_df["amount"].to_numpy(
                    dtype=float
                )

                if len(monthly_df) >= 2:

                    slope, intercept = np.polyfit(
                        x,
                        y,
                        1
                    )

                    model_type = "Linear Regression"

                else:

                    slope = 0
                    intercept = float(y.mean())

                    model_type = "Average Spending"

                # =====================================
                # 4. GENERATE 2027 FORECAST
                # =====================================

                forecast_months = pd.date_range(
                    start="2027-01-01",
                    end="2027-12-01",
                    freq="MS"
                )

                forecast_df = pd.DataFrame({
                    "month": forecast_months.strftime("%Y-%m")
                })

                forecast_df["month_number"] = (
                    forecast_months.to_period("M").asi8
                )

                forecast_df["predicted_amount"] = (
                    slope * forecast_df["month_number"]
                    + intercept
                ).clip(lower=0)

                # =====================================
                # 5. FORECAST INFORMATION
                # =====================================

                st.info(
                    "Forecasts are recalculated directly from "
                    "your personal SQLite expense records. "
                    "Adding, editing or deleting expenses "
                    "automatically updates the prediction."
                )

                st.caption(
                    f"Model: {model_type} | "
                    f"Personal expense records: {len(expense_df)} | "
                    f"Months with data: {len(monthly_df)}"
                )

                if len(monthly_df) < 3:

                    st.warning(
                        "Limited personal history is available. "
                        "Prediction is experimental and may change "
                        "significantly when more expenses are added."
                    )

                # =====================================
                # 6. 2027 SUMMARY
                # =====================================

                st.subheader("2027 Financial Forecast")

                total_prediction = forecast_df[
                    "predicted_amount"
                ].sum()

                average_prediction = forecast_df[
                    "predicted_amount"
                ].mean()

                highest_prediction = forecast_df[
                    "predicted_amount"
                ].max()

                lowest_prediction = forecast_df[
                    "predicted_amount"
                ].min()

                col1, col2 = st.columns(2)

                with col1:

                    st.metric(
                        "Total Predicted Expenses",
                        format_money(total_prediction)
                    )

                with col2:

                    st.metric(
                        "Average Monthly Expense",
                        format_money(average_prediction)
                    )

                col3, col4 = st.columns(2)

                with col3:

                    st.metric(
                        "Highest Monthly Prediction",
                        format_money(highest_prediction)
                    )

                with col4:

                    st.metric(
                        "Lowest Monthly Prediction",
                        format_money(lowest_prediction)
                    )

                st.divider()

                # =====================================
                # 7. MONTHLY FORECAST CHART
                # =====================================

                st.subheader("Monthly Expense Forecast - 2027")

                chart_df = forecast_df[
                    ["month", "predicted_amount"]
                ].copy()

                chart_df = chart_df.set_index("month")

                st.bar_chart(
                    chart_df,
                    y="predicted_amount",
                    use_container_width=True
                )

                st.divider()

                # =====================================
                # 8. FORECAST DETAILS TABLE
                # =====================================

                st.subheader("2027 Monthly Prediction Details")

                display_df = forecast_df.copy()

                display_df["predicted_amount"] = (
                    display_df["predicted_amount"].apply(
                        lambda amount: f"Rs. {amount:,.2f}"
                    )
                )

                display_df = display_df.rename(columns={
                    "month": "Month",
                    "month_number": "Month Number",
                    "predicted_amount": "Predicted Expense"
                })

                st.dataframe(
                    display_df,
                    use_container_width=True,
                    hide_index=True
                )


                # =====================================
                # 8.1 BUDGET VS AI PREDICTION
                # =====================================

                st.divider()

                st.subheader("Monthly Budget vs AI Prediction")

                budget_records = get_all_budgets()

                budget_df = pd.DataFrame(budget_records)

                if not budget_df.empty:

                    budget_df["total"] = pd.to_numeric(
                        budget_df["total"],
                        errors="coerce"
                    ).fillna(0)

                    budget_lookup = dict(
                        zip(
                            budget_df["month"],
                            budget_df["total"]
                        )
                    )

                else:

                    budget_lookup = {}

                comparison_df = forecast_df[
                    ["month", "predicted_amount"]
                ].copy()

                comparison_df["monthly_budget"] = (
                    comparison_df["month"]
                    .map(budget_lookup)
                    .fillna(0)
                )

                comparison_df["difference"] = (
                    comparison_df["monthly_budget"]
                    - comparison_df["predicted_amount"]
                )

                comparison_df["status"] = np.where(
                    comparison_df["monthly_budget"] <= 0,
                    "Budget Not Set",
                    np.where(
                        comparison_df["difference"] >= 0,
                        "Within Budget",
                        "Over Budget"
                    )
                )

                comparison_display = comparison_df.copy()

                for column in [
                    "predicted_amount",
                    "monthly_budget",
                    "difference"
                ]:

                    comparison_display[column] = (
                        comparison_display[column].apply(
                            lambda amount: f"Rs. {amount:,.2f}"
                        )
                    )

                comparison_display = comparison_display.rename(
                    columns={
                        "month": "Month",
                        "predicted_amount": "AI Predicted Expense",
                        "monthly_budget": "Monthly Budget",
                        "difference": "Remaining Budget",
                        "status": "Budget Status"
                    }
                )

                st.dataframe(
                    comparison_display,
                    use_container_width=True,
                    hide_index=True
                )

                over_budget = comparison_df[
                    comparison_df["status"] == "Over Budget"
                ]

                if not over_budget.empty:

                    st.warning(
                        f"AI predicts expenses above budget in "
                        f"{len(over_budget)} month(s)."
                    )

                else:

                    st.success(
                        "No budget exceedance predicted for months "
                        "with a configured budget."
                    )

                st.caption(
                    "Budget changes affect this comparison only. "
                    "AI expense predictions are calculated separately "
                    "from actual expense records."
                )


                # =====================================
                # 9. DOWNLOAD FORECAST
                # =====================================

                csv_data = forecast_df.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    "Download 2027 Forecast CSV",
                    data=csv_data,
                    file_name="personal_expense_forecast_2027.csv",
                    mime="text/csv"
                )

                st.divider()

                # =====================================
                # 10. PERSONAL HISTORICAL EXPENSES
                # =====================================

                st.subheader("Your Historical Monthly Expenses")

                historical_chart = monthly_df[
                    ["month", "amount"]
                ].copy()

                historical_chart = historical_chart.set_index(
                    "month"
                )

                st.line_chart(
                    historical_chart,
                    y="amount",
                    use_container_width=True
                )

                st.caption(
                    "Historical data is loaded from your personal "
                    "SQLite database, not the original training CSV."
                )

                # =====================================
                # 11. PERSONAL EXPENSE RECORDS
                # =====================================

                with st.expander("View Personal Expense Records"):

                    records_df = expense_df[
                        ["date", "description", "category", "amount"]
                    ].copy()

                    records_df["date"] = (
                        records_df["date"].dt.strftime("%Y-%m-%d")
                    )

                    st.dataframe(
                        records_df.sort_values(
                            "date",
                            ascending=False
                        ),
                        use_container_width=True,
                        hide_index=True
                    )

    except Exception as error:

        st.error(
            f"Could not generate personal forecast: {error}"
        )



# =====================================================
# 17. FOOTER
# =====================================================

st.sidebar.divider()

st.sidebar.caption(
    "AI Expense Intelligence | Personal Finance System"
)
