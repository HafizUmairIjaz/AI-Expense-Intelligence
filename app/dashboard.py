
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import calendar
import re
import sys
from pathlib import Path
from datetime import date

import plotly.express as px
import plotly.graph_objects as go

# =====================================================
# 1. PROJECT CONFIGURATION + SQLITE DATABASE
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent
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
    delete_month as db_delete_month,
)

DATA_PATH = BASE_DIR / "dataset"
MODEL_PATH = BASE_DIR / "models"
DATA_PATH.mkdir(exist_ok=True)
MODEL_PATH.mkdir(exist_ok=True)
create_tables()

CATEGORIES = [
    "Food", "Transportation", "Shopping", "Personal", "Healthcare",
    "Education", "Entertainment", "Housing", "Savings/Investments",
    "Debt Payments", "Miscellaneous",
]

CATEGORY_ICONS = {
    "Food": "🍔", "Transportation": "🚗", "Shopping": "🛍️", "Personal": "💅",
    "Healthcare": "🏥", "Education": "🎓", "Entertainment": "🎬",
    "Housing": "🏠", "Savings/Investments": "💰", "Debt Payments": "💳",
    "Miscellaneous": "📦",
}

EXPENSE_COLUMNS = ["id", "date", "description", "category", "amount", "anomaly_status"]

PALETTE = ["#6366f1", "#22d3ee", "#f472b6", "#fbbf24", "#34d399", "#fb7185",
           "#a78bfa", "#60a5fa", "#f97316", "#2dd4bf", "#e879f9"]

st.set_page_config(page_title="AI Expense Intelligence", page_icon="💎", layout="wide")

# =====================================================
# 2. CUSTOM CSS
# =====================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.stApp {
    background:
        radial-gradient(circle at 10% 0%, rgba(99,102,241,.18), transparent 40%),
        radial-gradient(circle at 90% 10%, rgba(34,211,238,.12), transparent 40%),
        #0b1120;
    color: #f1f5f9;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #111b2e 0%, #0d1526 100%);
    border-right: 1px solid #22304a;
}
h1, h2, h3 { color: #f8fafc; letter-spacing: -0.02em; }

/* Page header */
.page-header {
    padding: 22px 26px; border-radius: 18px; margin-bottom: 18px;
    background: linear-gradient(120deg, rgba(99,102,241,.35), rgba(34,211,238,.15));
    border: 1px solid rgba(148,163,184,.2);
    animation: fadeIn .5s ease;
}
.page-header h1 { margin: 0; font-size: 1.9rem; }
.page-header p  { margin: 4px 0 0; color: #cbd5e1; }

/* KPI cards */
.kpi {
    background: linear-gradient(145deg, #17243a, #121c30);
    border: 1px solid #293b55; border-radius: 16px; padding: 18px 20px;
    transition: transform .2s ease, box-shadow .2s ease, border-color .2s ease;
    animation: fadeIn .5s ease;
}
.kpi:hover { transform: translateY(-4px); border-color: #6366f1;
             box-shadow: 0 10px 28px rgba(99,102,241,.25); }
.kpi .icon  { font-size: 1.4rem; }
.kpi .label { color: #94a3b8; font-size: .8rem; text-transform: uppercase;
              letter-spacing: .06em; margin-top: 6px; }
.kpi .value { font-size: 1.6rem; font-weight: 800; color: #f8fafc; }
.kpi .sub   { font-size: .8rem; color: #94a3b8; }
.kpi.good .value { color: #34d399; }
.kpi.bad  .value { color: #fb7185; }

/* Chips / badges */
.chip { display:inline-block; padding: 3px 10px; border-radius: 999px;
        font-size: .75rem; font-weight: 600; background:#1e2c46; color:#c7d2fe;
        border:1px solid #334768; margin-right: 6px; }
.chip.red { background:#3b1d2a; color:#fda4af; border-color:#6b2a3f; }
.chip.green { background:#143528; color:#6ee7b7; border-color:#1f5a41; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: 6px; }
.stTabs [data-baseweb="tab"] {
    background: #131e33; border-radius: 10px 10px 0 0; padding: 8px 18px;
}
.stTabs [aria-selected="true"] { background: #1f2f4d !important; }

/* Buttons / forms */
.stButton button, .stDownloadButton button, div[data-testid="stFormSubmitButton"] button {
    border-radius: 10px; font-weight: 600; transition: all .15s ease;
}
.stButton button:hover, .stDownloadButton button:hover { transform: translateY(-2px); }
div[data-testid="stForm"], div[data-testid="stExpander"] {
    background: #111b2e; border-radius: 14px; border: 1px solid #293b55;
}
[data-testid="stMetric"] {
    background: #17243a; padding: 16px; border-radius: 12px; border: 1px solid #293b55;
}

@keyframes fadeIn { from {opacity:0; transform: translateY(8px);} to {opacity:1; transform:none;} }
</style>
""", unsafe_allow_html=True)

# =====================================================
# 3. DATA LOADING
# =====================================================

def load_expenses():
    records = get_all_expenses()
    df = pd.DataFrame(records, columns=EXPENSE_COLUMNS)
    if df.empty:
        return pd.DataFrame(columns=EXPENSE_COLUMNS).assign(
            date=pd.Series(dtype="datetime64[ns]"),
            amount=pd.Series(dtype="float64"),
        )
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    df = df.dropna(subset=["date", "amount"])
    return df.reset_index(drop=True)


def load_budgets():
    result = {}
    for record in get_all_budgets():
        month = record["month"]
        result[month] = {"total": float(record["total"]),
                         "categories": get_category_budgets(month)}
    return result


personal_df = load_expenses()
budgets = load_budgets()

# =====================================================
# 4. MODEL LOADING
# =====================================================

@st.cache_resource
def load_models():
    models = {}
    files = {"classifier": "expense_classifier.pkl",
             "anomaly": "expense_anomaly.pkl",
             "regression": "expense_regression.pkl"}
    for key, filename in files.items():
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


@st.cache_data
def load_training_max():
    path = BASE_DIR / "dataset" / "cleaned_expenses.csv"
    return float(pd.read_csv(path)["amount"].max())

# =====================================================
# 5. HELPER FUNCTIONS
# =====================================================

def month_key(selected_date):
    return selected_date.strftime("%Y-%m")


def get_month_data(month):
    if personal_df.empty:
        return personal_df.copy()
    return personal_df[personal_df["date"].dt.strftime("%Y-%m") == month].copy()


def get_month_budget(month):
    return budgets.get(month, {"total": 0, "categories": {}})


def format_money(value):
    return f"Rs. {value:,.2f}"


def available_months():
    months = set(budgets.keys())
    if not personal_df.empty:
        months.update(personal_df["date"].dt.strftime("%Y-%m").tolist())
    months.add(date.today().strftime("%Y-%m"))
    return sorted(months, reverse=True)


def month_label(month):
    year, month_number = map(int, month.split("-"))
    return f"{calendar.month_name[month_number]} {year}"


def show_page_header(title, subtitle):
    st.markdown(
        f'<div class="page-header"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )
    # Flash message shown after a rerun (e.g. after saving)
    msg = st.session_state.pop("flash", None)
    if msg:
        st.toast(msg, icon="✅")
        st.success(msg)


def flash(message):
    st.session_state["flash"] = message


def kpi(label, value, sub="", icon="", tone=""):
    st.markdown(
        f'<div class="kpi {tone}"><div class="icon">{icon}</div>'
        f'<div class="label">{label}</div><div class="value">{value}</div>'
        f'<div class="sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def style_fig(fig, height=380):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", color="#e2e8f0"),
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="#1e293b", font_size=13),
        colorway=PALETTE,
    )
    fig.update_xaxes(gridcolor="rgba(148,163,184,.12)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(148,163,184,.12)", zeroline=False)
    return fig


def month_selector(label="📅 Select Month", key=None):
    return st.selectbox(label, available_months(), format_func=month_label, key=key)


def classify_expense_description(description, confidence_threshold=0.35):
    """Classify common expenses with keyword rules, then use the trained ML model."""
    text = str(description).strip().lower()

    if len(text) < 2 or not any(ch.isalpha() for ch in text):
        return None, 0.0, "Please enter a meaningful expense description."

    if classifier is None:
        return None, 0.0, "Classification model is not available."

    # A score of -1.0 identifies a keyword-rule match; it is NOT an ML probability.
    keyword_rules = {
        "Food": ["grocery", "groceries", "supermarket", "vegetables", "fruits",
                 "restaurant", "dinner", "lunch", "breakfast", "food", "meal",
                 "food delivery", "takeaway"],
        "Housing": ["electricity", "electric bill", "electricity bill", "utility bill",
                    "rent", "mortgage", "water bill", "gas bill", "home repair",
                    "house repair"],
        "Transportation": ["taxi", "uber", "careem", "petrol", "fuel", "bus fare",
                           "train fare", "metro", "parking", "toll", "transport fare",
                           "ride fare"],
        "Healthcare": ["fever", "flu", "cough", "headache", "migraine", "toothache",
                       "allergy", "infection", "medicine", "medication", "doctor",
                       "hospital", "clinic", "pharmacy", "tablet", "syrup", "injection",
                       "treatment", "checkup", "check up", "prescription", "dental",
                       "dentist", "blood test", "lab test", "x ray", "x-ray", "xray",
                       "ambulance", "surgery", "medical bill", "health insurance",
                       "vaccination", "vaccine", "physiotherapy", "paracetamol",
                       "panadol", "antibiotic", "painkiller", "bandage", "medical test",
                       "medical fee", "cold medicine"],
        "Education": ["tuition", "textbook", "school fee", "college fee",
                      "university fee", "course fee", "school supplies", "course book"],
        "Entertainment": ["movie", "cinema", "concert", "gaming", "video game",
                          "entertainment", "netflix subscription", "music subscription"],
        "Shopping": ["clothes", "clothing", "shoes", "shopping", "electronics",
                     "accessories", "online shopping"],
        "Debt Payments": ["loan payment", "debt payment", "credit card payment",
                          "loan installment", "loan repayment"],
        "Savings/Investments": ["savings", "investment", "stock purchase", "mutual fund",
                                "ira deposit", "emergency savings"],
        "Personal": ["haircut", "salon", "personal care", "gym membership",
                     "beauty products", "personal grooming"],
    }

    for category, keywords in keyword_rules.items():
        for keyword in keywords:
            pattern = r"(?<![a-z0-9])" + re.escape(keyword) + r"(?![a-z0-9])"
            if re.search(pattern, text):
                return category, -1.0, None

    try:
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

        if amount > load_training_max():
            return "Anomaly"

        input_data = pd.DataFrame({"log_amount": [np.log1p(amount)],
                                   "category": [category]})
        prediction = anomaly_model.predict(input_data)[0]
        return "Anomaly" if prediction == -1 else "Normal"
    except Exception as e:
        print("Anomaly Detection Error:", e)
        return "Not Checked"


def add_expense(expense_date, description, category, amount):
    anomaly_status = get_anomaly_status(float(amount), category)
    db_add_expense(
        expense_date.strftime("%Y-%m-%d") if hasattr(expense_date, "strftime") else str(expense_date),
        description, category, float(amount), anomaly_status,
    )

# =====================================================
# 6. SIDEBAR NAVIGATION
# =====================================================

NAV = {
    "🏠 Overview": "Overview",
    "🗓️ Manage Months": "Manage Months",
    "🎯 My Budget": "My Budget",
    "➕ Add New Expense": "Add New Expense",
    "🧾 Manage Expenses": "Manage Expenses",
    "📊 Expense Analytics": "Expense Analytics",
    "🤖 AI Classification": "AI Classification",
    "🚨 Anomaly Detection": "Anomaly Detection",
    "🔮 Future Prediction": "Future Prediction",
}

st.sidebar.markdown("## 💎 AI Expense Intelligence")
st.sidebar.caption("Personal Finance Dashboard")

page = NAV[st.sidebar.radio("Navigation", list(NAV.keys()), label_visibility="collapsed")]

st.sidebar.divider()

_this_month = date.today().strftime("%Y-%m")
_m_df = get_month_data(_this_month)
st.sidebar.markdown(f"**{month_label(_this_month)}**")
c1, c2 = st.sidebar.columns(2)
c1.metric("Transactions", len(_m_df))
c2.metric("Spent", f"{_m_df['amount'].sum() / 1000:,.1f}k" if not _m_df.empty else "0")
st.sidebar.caption(f"Total records: {len(personal_df)}")

# =====================================================
# 7. OVERVIEW
# =====================================================

if page == "Overview":

    show_page_header("Dashboard Overview", "Your personal financial overview at a glance")

    selected_month = month_selector()
    month_df = get_month_data(selected_month)
    month_budget = get_month_budget(selected_month)

    total_budget = float(month_budget.get("total", 0))
    total_spent = float(month_df["amount"].sum())
    remaining = total_budget - total_spent
    pct = (total_spent / total_budget * 100) if total_budget > 0 else 0

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi("Monthly Budget", format_money(total_budget), "Your spending limit", "🎯")
    with c2:
        kpi("Total Spent", format_money(total_spent), f"{pct:.1f}% of budget", "💸",
            "bad" if pct > 100 else "")
    with c3:
        kpi("Remaining", format_money(remaining),
            "Over budget!" if remaining < 0 else "Still available", "🏦",
            "bad" if remaining < 0 else "good")
    with c4:
        kpi("Transactions", len(month_df), "This month", "🧾")

    st.write("")

    if total_budget > 0:
        g_col, s_col = st.columns([1, 1.4])
        with g_col:
            gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=pct,
                number={"suffix": "%", "font": {"size": 40}},
                title={"text": "Budget Used"},
                gauge={
                    "axis": {"range": [0, max(120, pct)]},
                    "bar": {"color": "#6366f1"},
                    "steps": [
                        {"range": [0, 60], "color": "rgba(52,211,153,.25)"},
                        {"range": [60, 80], "color": "rgba(251,191,36,.25)"},
                        {"range": [80, max(120, pct)], "color": "rgba(251,113,133,.25)"},
                    ],
                    "threshold": {"line": {"color": "#fb7185", "width": 4}, "value": 100},
                },
            ))
            st.plotly_chart(style_fig(gauge, 300), use_container_width=True)
        with s_col:
            st.write("")
            st.write("")
            if total_spent > total_budget:
                st.error("🚨 You have exceeded your monthly budget!")
            elif pct >= 80:
                st.warning("⚠️ You have used 80% or more of your budget.")
            else:
                st.success("✅ Your spending is within budget.")

            days_in_month = calendar.monthrange(*map(int, selected_month.split("-")))[1]
            daily_avg = total_spent / max(days_in_month, 1)
            st.markdown(
                f'<span class="chip">Avg/day: {format_money(daily_avg)}</span>'
                f'<span class="chip">Left per day: '
                f'{format_money(max(remaining, 0) / max(days_in_month, 1))}</span>',
                unsafe_allow_html=True,
            )
            st.progress(min(total_spent / total_budget, 1.0))
    else:
        st.info("💡 Set your monthly budget from **My Budget**.")

    st.divider()

    if month_df.empty:
        st.info("No personal expenses found for this month. Add your first expense to get started.")
    else:
        tab1, tab2, tab3 = st.tabs(["📊 Categories", "📈 Daily Trend", "🧾 Transactions"])

        with tab1:
            col1, col2 = st.columns(2)
            cat = month_df.groupby("category")["amount"].sum().reset_index()
            with col1:
                fig = px.pie(cat, names="category", values="amount", hole=0.55,
                             title="Spending Share")
                fig.update_traces(textposition="inside", textinfo="percent+label",
                                  hovertemplate="%{label}<br>Rs. %{value:,.0f}<extra></extra>")
                st.plotly_chart(style_fig(fig), use_container_width=True)
            with col2:
                cat = cat.sort_values("amount")
                fig = px.bar(cat, x="amount", y="category", orientation="h",
                             color="category", title="Category-wise Spending")
                fig.update_layout(showlegend=False)
                st.plotly_chart(style_fig(fig), use_container_width=True)

        with tab2:
            daily = month_df.groupby(month_df["date"].dt.date)["amount"].sum().reset_index()
            daily.columns = ["date", "amount"]
            daily["cumulative"] = daily["amount"].cumsum()
            fig = go.Figure()
            fig.add_bar(x=daily["date"], y=daily["amount"], name="Daily",
                        marker_color="#6366f1")
            fig.add_scatter(x=daily["date"], y=daily["cumulative"], name="Cumulative",
                            mode="lines+markers", line=dict(color="#22d3ee", width=3))
            if total_budget > 0:
                fig.add_hline(y=total_budget, line_dash="dash", line_color="#fb7185",
                              annotation_text="Budget")
            fig.update_layout(title="Daily & Cumulative Spending", hovermode="x unified")
            st.plotly_chart(style_fig(fig, 420), use_container_width=True)

        with tab3:
            top_n = st.slider("Show latest transactions", 5, 50, 10, step=5)
            recent = month_df.sort_values("date", ascending=False).head(top_n)
            st.dataframe(
                recent[["date", "description", "category", "amount"]],
                use_container_width=True, hide_index=True,
                column_config={
                    "date": st.column_config.DateColumn("Date", format="DD MMM YYYY"),
                    "amount": st.column_config.NumberColumn("Amount", format="Rs. %.2f"),
                },
            )

# =====================================================
# 8. MANAGE MONTHS
# =====================================================

elif page == "Manage Months":

    show_page_header("Manage Months", "Create new months and manage existing monthly records")

    st.subheader("➕ Create New Month")

    with st.form("create_month_form"):
        new_month_date = st.date_input(
            "Choose Month", value=date.today(),
            help="Select any date from the month you want to create.",
        )
        create_month = st.form_submit_button("Create Month", use_container_width=True)

        if create_month:
            new_month = month_key(new_month_date)
            if new_month in budgets or new_month in available_months():
                st.warning(f"{month_label(new_month)} already exists.")
            else:
                save_monthly_budget(new_month, 0)
                budgets = load_budgets()
                flash(f"{month_label(new_month)} created successfully.")
                st.rerun()

    st.divider()
    st.subheader("📅 Existing Months")

    for month in available_months():
        month_df = get_month_data(month)
        month_budget = get_month_budget(month)
        total_spent = float(month_df["amount"].sum())
        total_budget = float(month_budget.get("total", 0))
        used = (total_spent / total_budget * 100) if total_budget > 0 else 0

        with st.expander(f"📆 {month_label(month)}  •  {len(month_df)} transactions"):
            col1, col2, col3 = st.columns(3)
            col1.metric("Budget", format_money(total_budget))
            col2.metric("Spent", format_money(total_spent))
            col3.metric("Transactions", len(month_df))

            if total_budget > 0:
                st.progress(min(used / 100, 1.0), text=f"{used:.1f}% used")

            st.caption("Deleting a month will also delete its expenses and budget.")
            confirmed = st.checkbox(
                f"I understand that deleting {month_label(month)} will permanently delete its records.",
                key=f"confirm_month_{month}",
            )
            if st.button(f"🗑️ Delete {month_label(month)}", key=f"delete_month_{month}",
                         disabled=not confirmed):
                db_delete_month(month)
                personal_df = load_expenses()
                budgets = load_budgets()
                flash(f"{month_label(month)} and its records deleted.")
                st.rerun()

# =====================================================
# 9. MY BUDGET
# =====================================================

elif page == "My Budget":

    show_page_header("My Budget", "Set monthly and category-wise spending limits")

    selected_month = month_selector()
    current_budget = get_month_budget(selected_month)
    category_budgets = current_budget.get("categories", {})
    month_df = get_month_data(selected_month)

    tab_set, tab_track = st.tabs(["⚙️ Set Budget", "📉 Budget vs Spending"])

    with tab_set:
        with st.form("budget_form"):
            st.subheader("Total Monthly Budget")
            total_budget_input = st.number_input(
                "Monthly Budget (Rs.)", min_value=0.0,
                value=float(current_budget.get("total", 0)), step=500.0,
            )

            st.subheader("Category-wise Budgets")
            new_category_budgets = {}
            col1, col2 = st.columns(2)
            for index, category in enumerate(CATEGORIES):
                with (col1 if index % 2 == 0 else col2):
                    new_category_budgets[category] = st.number_input(
                        f"{CATEGORY_ICONS[category]} {category}",
                        min_value=0.0,
                        value=float(category_budgets.get(category, 0)),
                        step=100.0,
                        key=f"budget_{selected_month}_{category}",
                    )

            save_budget = st.form_submit_button("💾 Save Budget", use_container_width=True)

            if save_budget:
                category_total = sum(new_category_budgets.values())
                if total_budget_input <= 0:
                    st.error("Please enter a monthly budget greater than zero.")
                elif category_total > total_budget_input:
                    st.error("Category budgets cannot exceed the total monthly budget.")
                else:
                    save_monthly_budget(selected_month, total_budget_input)
                    for name, amt in new_category_budgets.items():
                        save_category_budget(selected_month, name, amt)
                    budgets = load_budgets()
                    flash("Budget saved successfully!")
                    st.rerun()

    with tab_track:
        total_budget = float(current_budget.get("total", 0))
        total_spent = float(month_df["amount"].sum())

        col1, col2, col3 = st.columns(3)
        with col1:
            kpi("Budget", format_money(total_budget), icon="🎯")
        with col2:
            kpi("Spent", format_money(total_spent), icon="💸")
        with col3:
            kpi("Remaining", format_money(total_budget - total_spent), icon="🏦",
                tone="good" if total_budget - total_spent >= 0 else "bad")

        rows = []
        for category in CATEGORIES:
            limit = float(category_budgets.get(category, 0))
            spent = float(month_df.loc[month_df["category"] == category, "amount"].sum())
            if limit > 0 or spent > 0:
                rows.append({"Category": category, "Budget": limit, "Spent": spent})

        st.write("")
        if rows:
            comp = pd.DataFrame(rows)
            fig = go.Figure()
            fig.add_bar(x=comp["Category"], y=comp["Budget"], name="Budget", marker_color="#6366f1")
            fig.add_bar(x=comp["Category"], y=comp["Spent"], name="Spent", marker_color="#f472b6")
            fig.update_layout(barmode="group", title="Budget vs Spent by Category")
            st.plotly_chart(style_fig(fig), use_container_width=True)

            for r in rows:
                if r["Budget"] > 0:
                    ratio = r["Spent"] / r["Budget"]
                    st.write(f"**{CATEGORY_ICONS[r['Category']]} {r['Category']}** — "
                             f"{format_money(r['Spent'])} / {format_money(r['Budget'])}")
                    st.progress(min(ratio, 1.0))
                    if ratio > 1:
                        st.error(f"{r['Category']} budget exceeded!")
        else:
            st.info("No category budgets or spending for this month yet.")

# =====================================================
# 10. ADD NEW EXPENSE
# =====================================================

elif page == "Add New Expense":

    show_page_header("Add New Expense", "Record your daily expenses — AI can pick the category for you")

    n = st.session_state.setdefault("form_n", 0)

    left, right = st.columns([1.2, 1])

    with left:
        expense_date = st.date_input("📅 Expense Date", value=date.today(), key=f"d_{n}")
        description = st.text_input("📝 Description",
                                    placeholder="Example: Dinner at restaurant", key=f"desc_{n}")
        amount = st.number_input("💵 Amount (Rs.)", min_value=0.0, step=100.0, key=f"amt_{n}")
        category_option = st.selectbox("🏷️ Category", ["✨ AI Auto Detect"] + CATEGORIES,
                                       key=f"cat_{n}")

    with right:
        st.markdown("##### 🤖 Live AI Preview")
        if description.strip():
            if category_option == "✨ AI Auto Detect":
                cat, conf, err = classify_expense_description(description)
                if err:
                    st.warning(err)
                else:
                    src = "Keyword match" if conf < 0 else f"Confidence {conf:.0%}"
                    st.markdown(
                        f'<div class="kpi good"><div class="icon">{CATEGORY_ICONS[cat]}</div>'
                        f'<div class="label">Predicted Category</div>'
                        f'<div class="value">{cat}</div><div class="sub">{src}</div></div>',
                        unsafe_allow_html=True,
                    )
            else:
                st.info(f"Manual category: {CATEGORY_ICONS[category_option]} {category_option}")

            if amount > 0:
                chk_cat = category_option if category_option != "✨ AI Auto Detect" \
                    else (classify_expense_description(description)[0] or "Miscellaneous")
                status = get_anomaly_status(amount, chk_cat)
                chip = {"Anomaly": "red", "Normal": "green"}.get(status, "")
                st.markdown(f'<span class="chip {chip}">Anomaly check: {status}</span>',
                            unsafe_allow_html=True)
        else:
            st.caption("Type a description to see the AI category prediction here.")

        st.markdown("##### ⚡ Quick Add")
        quick = {"🍔 Lunch": "Lunch", "🚕 Taxi": "Taxi fare", "⛽ Petrol": "Petrol",
                 "🛒 Groceries": "Groceries"}
        qcols = st.columns(2)
        for i, (lbl, text) in enumerate(quick.items()):
            if qcols[i % 2].button(lbl, key=f"q_{i}_{n}", use_container_width=True):
                st.session_state[f"desc_{n}"] = text
                st.rerun()

    if st.button("💾 Save Expense", use_container_width=True, type="primary"):
        if not description.strip():
            st.error("Please enter an expense description.")
        elif amount <= 0:
            st.error("Amount must be greater than zero.")
        else:
            if category_option == "✨ AI Auto Detect":
                category, confidence, error_message = classify_expense_description(description)
                if error_message:
                    st.error(error_message)
                    st.info("Try a clear description such as 'Bought groceries', "
                            "'Paid electricity bill', or select a category manually.")
                    st.stop()
            else:
                category = category_option

            add_expense(expense_date, description.strip(), category, amount)
            st.session_state["form_n"] = n + 1  # resets the form fields
            st.balloons()
            flash(f"Expense saved! Category: {CATEGORY_ICONS[category]} {category}")
            st.rerun()

# =====================================================
# 11. MANAGE EXPENSES
# =====================================================

elif page == "Manage Expenses":

    show_page_header("Manage Expenses", "Search, filter, edit or delete your expense records")

    if personal_df.empty:
        st.info("No expenses available. Add an expense first.")
    else:
        f1, f2, f3 = st.columns([1, 1, 1.4])
        with f1:
            selected_month = month_selector("Month")
        with f2:
            cat_filter = st.multiselect("Category", CATEGORIES)
        with f3:
            search = st.text_input("🔍 Search description")

        month_df = get_month_data(selected_month)
        if cat_filter:
            month_df = month_df[month_df["category"].isin(cat_filter)]
        if search.strip():
            month_df = month_df[month_df["description"].str.contains(search.strip(), case=False, na=False)]

        if month_df.empty:
            st.info("No expenses found with these filters.")
        else:
            st.caption(f"{len(month_df)} records • Total {format_money(month_df['amount'].sum())}")

            st.dataframe(
                month_df[["date", "description", "category", "amount", "anomaly_status"]],
                use_container_width=True, hide_index=True,
                column_config={
                    "date": st.column_config.DateColumn("Date", format="DD MMM YYYY"),
                    "amount": st.column_config.NumberColumn("Amount", format="Rs. %.2f"),
                    "anomaly_status": "AI Status",
                },
            )

            st.divider()

            expense_options = {}
            for _, row in month_df.iterrows():
                label = (f"{row['date'].strftime('%Y-%m-%d')} | {row['description']} | "
                         f"Rs. {row['amount']:,.2f}")
                expense_options[label] = row["id"]

            selected_label = st.selectbox("Select an expense to edit or delete",
                                          list(expense_options.keys()))
            selected_id = expense_options[selected_label]
            selected_row = month_df[month_df["id"].astype(str) == str(selected_id)].iloc[0]

            tab_edit, tab_del = st.tabs(["✏️ Update", "🗑️ Delete"])

            with tab_edit:
                with st.form("update_expense_form"):
                    c1, c2 = st.columns(2)
                    updated_date = c1.date_input("Date", value=selected_row["date"].date())
                    updated_amount = c2.number_input("Amount", min_value=0.01,
                                                     value=float(selected_row["amount"]), step=100.0)
                    updated_description = st.text_input("Description",
                                                        value=str(selected_row["description"]))
                    current_category = selected_row["category"]
                    idx = CATEGORIES.index(current_category) if current_category in CATEGORIES else 0
                    updated_category = st.selectbox("Category", CATEGORIES, index=idx)

                    if st.form_submit_button("💾 Save Changes", use_container_width=True):
                        if not updated_description.strip():
                            st.error("Description cannot be empty.")
                        else:
                            ok = db_update_expense(
                                selected_id, updated_date.strftime("%Y-%m-%d"),
                                updated_description.strip(), updated_category,
                                float(updated_amount),
                                get_anomaly_status(updated_amount, updated_category),
                            )
                            if not ok:
                                st.error("Expense could not be updated. Please try again.")
                                st.stop()
                            flash("Expense updated successfully!")
                            st.rerun()

            with tab_del:
                st.warning("This action cannot be undone.")
                confirm_delete = st.checkbox("I confirm that I want to permanently delete this expense.",
                                             key="confirm_single_delete")
                if st.button("🗑️ Delete Selected Expense", disabled=not confirm_delete, type="primary"):
                    if not db_delete_expense(selected_id):
                        st.error("Expense could not be deleted. Please try again.")
                        st.stop()
                    flash("Expense deleted successfully!")
                    st.rerun()

# =====================================================
# 12. EXPENSE ANALYTICS
# =====================================================

elif page == "Expense Analytics":

    show_page_header("Expense Analytics", "Explore your spending patterns in depth")

    if personal_df.empty:
        st.info("Add personal expenses to see analytics.")
    else:
        selected_month = month_selector()
        month_df = get_month_data(selected_month)

        if month_df.empty:
            st.info("No data available for this month.")
        else:
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                kpi("Total Expenses", format_money(month_df["amount"].sum()), icon="💰")
            with c2:
                kpi("Average Expense", format_money(month_df["amount"].mean()), icon="📏")
            with c3:
                kpi("Highest Expense", format_money(month_df["amount"].max()), icon="🔺")
            with c4:
                top_cat = month_df.groupby("category")["amount"].sum().idxmax()
                kpi("Top Category", top_cat, icon=CATEGORY_ICONS.get(top_cat, "🏷️"))

            st.write("")
            t1, t2, t3, t4 = st.tabs(["🏷️ Categories", "📈 Trends", "🗓️ Weekdays", "📋 History"])

            with t1:
                col1, col2 = st.columns(2)
                with col1:
                    fig = px.treemap(month_df, path=["category", "description"],
                                     values="amount", title="Spending Treemap")
                    st.plotly_chart(style_fig(fig, 450), use_container_width=True)
                with col2:
                    fig = px.box(month_df, x="category", y="amount", color="category",
                                 points="all", title="Amount Distribution by Category")
                    fig.update_layout(showlegend=False)
                    st.plotly_chart(style_fig(fig, 450), use_container_width=True)

            with t2:
                trend = month_df.sort_values("date")
                fig = px.scatter(trend, x="date", y="amount", color="category",
                                 size="amount", hover_data=["description"],
                                 title="All Transactions Over Time")
                st.plotly_chart(style_fig(fig, 430), use_container_width=True)

            with t3:
                wd = month_df.copy()
                wd["weekday"] = wd["date"].dt.day_name()
                order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
                agg = wd.groupby("weekday")["amount"].sum().reindex(order).fillna(0).reset_index()
                fig = px.bar(agg, x="weekday", y="amount", color="amount",
                             color_continuous_scale="Purples", title="Spending by Day of Week")
                st.plotly_chart(style_fig(fig), use_container_width=True)

            with t4:
                st.dataframe(
                    month_df[["date", "description", "category", "amount"]].sort_values("date", ascending=False),
                    use_container_width=True, hide_index=True,
                    column_config={
                        "date": st.column_config.DateColumn("Date", format="DD MMM YYYY"),
                        "amount": st.column_config.NumberColumn("Amount", format="Rs. %.2f"),
                    },
                )
                st.download_button(
                    "⬇️ Download Monthly Expenses CSV",
                    month_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"expenses_{selected_month}.csv", mime="text/csv",
                )

# =====================================================
# 13. AI CLASSIFICATION
# =====================================================

elif page == "AI Classification":

    show_page_header("AI Expense Classification", "Predict an expense category using Machine Learning")

    if classifier is None:
        st.error("Classification model not found. Check models folder.")
    else:
        st.markdown("**Try an example:**")
        examples = ["Bought groceries from supermarket", "Paid electricity bill",
                    "Taxi fare to office", "Doctor consultation fee", "Netflix subscription"]
        ecols = st.columns(len(examples))
        for i, ex in enumerate(examples):
            if ecols[i].button(ex, key=f"ex_{i}", use_container_width=True):
                st.session_state["cls_text"] = ex

        description = st.text_input("Enter Expense Description",
                                    key="cls_text",
                                    placeholder="Example: Bought groceries from supermarket")

        if description.strip():
            prediction, confidence, error_message = classify_expense_description(description)

            if error_message:
                st.error(error_message)
                st.caption("Try a clearer description or choose a category manually when adding an expense.")
            elif confidence < 0:
                st.success(f"{CATEGORY_ICONS[prediction]} Predicted Category: **{prediction}** — matched using common expense keywords")
                st.caption("This is a keyword-rule match, not a probability from the Logistic Regression model.")
            else:
                st.success(f"{CATEGORY_ICONS[prediction]} Predicted Category: **{prediction}** | ML confidence: {confidence:.1%}")

                if hasattr(classifier, "predict_proba"):
                    probs = classifier.predict_proba([description])[0]
                    pdf = pd.DataFrame({"Category": classifier.classes_,
                                        "Probability": probs * 100}).sort_values("Probability")
                    fig = px.bar(pdf, x="Probability", y="Category", orientation="h",
                                 color="Probability", color_continuous_scale="Viridis",
                                 title="Model Prediction Probabilities (%)")
                    st.plotly_chart(style_fig(fig, 420), use_container_width=True)
        else:
            st.caption("Type a description or click an example — the prediction appears instantly.")

# =====================================================
# 14. ANOMALY DETECTION
# =====================================================

elif page == "Anomaly Detection":

    show_page_header("AI Anomaly Detection", "Identify unusual spending patterns in your expenses")

    if anomaly_model is None:
        st.error("Anomaly model not found. Check models folder.")
    else:
        tab_a, tab_b = st.tabs(["🔎 Detected Anomalies", "🧪 Test an Expense"])

        with tab_a:
            if personal_df.empty:
                st.info("Add personal expenses to analyze unusual spending.")
            else:
                anomaly_df = personal_df[personal_df["anomaly_status"] == "Anomaly"]
                normal_df = personal_df[personal_df["anomaly_status"] == "Normal"]

                c1, c2, c3 = st.columns(3)
                with c1:
                    kpi("Total Transactions", len(personal_df), icon="🧾")
                with c2:
                    kpi("Normal", len(normal_df), icon="✅", tone="good")
                with c3:
                    kpi("Anomalies", len(anomaly_df), icon="🚨", tone="bad" if len(anomaly_df) else "")

                st.write("")
                plot_df = personal_df[personal_df["anomaly_status"].isin(["Normal", "Anomaly"])]
                if not plot_df.empty:
                    fig = px.scatter(
                        plot_df, x="date", y="amount", color="anomaly_status",
                        color_discrete_map={"Normal": "#34d399", "Anomaly": "#fb7185"},
                        hover_data=["description", "category"],
                        title="Normal vs Anomalous Expenses",
                    )
                    fig.update_traces(marker=dict(size=11, line=dict(width=1, color="#0b1120")))
                    st.plotly_chart(style_fig(fig, 420), use_container_width=True)

                if anomaly_df.empty:
                    st.success("No unusual expenses detected.")
                else:
                    st.warning("An anomaly means an unusual pattern, not confirmed fraud.")
                    st.dataframe(
                        anomaly_df[["date", "description", "category", "amount"]],
                        use_container_width=True, hide_index=True,
                        column_config={
                            "date": st.column_config.DateColumn("Date", format="DD MMM YYYY"),
                            "amount": st.column_config.NumberColumn("Amount", format="Rs. %.2f"),
                        },
                    )

        with tab_b:
            col1, col2 = st.columns(2)
            test_amount = col1.number_input("Amount", min_value=0.01, value=1000.0, step=100.0)
            test_category = col2.selectbox("Category", CATEGORIES)

            # Updates instantly as the inputs change
            result = get_anomaly_status(test_amount, test_category)
            if result == "Anomaly":
                st.warning("🚨 AI detected an unusual expense.")
            elif result == "Normal":
                st.success("✅ AI classified this expense as normal.")
            else:
                st.error("Could not check this expense.")

# =====================================================
# 15. FUTURE PREDICTION
# =====================================================

elif page == "Future Prediction":

    show_page_header("2027 Expense Prediction", "Dynamic AI forecasting based on your personal expenses")

    try:
        personal_expenses = get_all_expenses()

        if not personal_expenses:
            st.warning("No personal expenses found. Please add expenses to generate a prediction.")
        else:
            expense_df = pd.DataFrame(personal_expenses)
            expense_df["date"] = pd.to_datetime(expense_df["date"], errors="coerce")
            expense_df["amount"] = pd.to_numeric(expense_df["amount"], errors="coerce")
            expense_df = expense_df.dropna(subset=["date", "amount"])
            expense_df = expense_df[expense_df["amount"] >= 0].copy()

            if expense_df.empty:
                st.warning("No valid personal expense records available.")
            else:
                expense_df["month"] = expense_df["date"].dt.to_period("M").astype(str)
                monthly_df = (expense_df.groupby("month")["amount"].sum()
                              .reset_index().sort_values("month"))
                monthly_df["month_number"] = pd.PeriodIndex(monthly_df["month"], freq="M").asi8

                x = monthly_df["month_number"].to_numpy(dtype=float)
                y = monthly_df["amount"].to_numpy(dtype=float)

                if len(monthly_df) >= 2:
                    slope, intercept = np.polyfit(x, y, 1)
                    model_type = "Linear Regression"
                else:
                    slope, intercept = 0, float(y.mean())
                    model_type = "Average Spending"

                forecast_months = pd.date_range("2027-01-01", "2027-12-01", freq="MS")
                forecast_df = pd.DataFrame({"month": forecast_months.strftime("%Y-%m")})
                forecast_df["month_number"] = forecast_months.to_period("M").asi8
                forecast_df["predicted_amount"] = (
                    slope * forecast_df["month_number"] + intercept
                ).clip(lower=0)

                st.info("Forecasts are recalculated from your SQLite expense records. "
                        "Adding, editing or deleting expenses updates the prediction automatically.")
                st.caption(f"Model: {model_type} | Records: {len(expense_df)} | "
                           f"Months with data: {len(monthly_df)}")

                if len(monthly_df) < 3:
                    st.warning("Limited history available. Prediction is experimental and may "
                               "change significantly when more expenses are added.")

                total_p = forecast_df["predicted_amount"].sum()
                avg_p = forecast_df["predicted_amount"].mean()
                high_p = forecast_df["predicted_amount"].max()
                low_p = forecast_df["predicted_amount"].min()

                c1, c2, c3, c4 = st.columns(4)
                with c1:
                    kpi("Total Predicted", format_money(total_p), "Year 2027", "📆")
                with c2:
                    kpi("Monthly Average", format_money(avg_p), icon="📊")
                with c3:
                    kpi("Highest Month", format_money(high_p), icon="🔺", tone="bad")
                with c4:
                    kpi("Lowest Month", format_money(low_p), icon="🔻", tone="good")

                st.write("")
                t1, t2, t3 = st.tabs(["📈 Forecast", "🎯 Budget vs Prediction", "📋 Details"])

                with t1:
                    fig = go.Figure()
                    fig.add_scatter(x=monthly_df["month"], y=monthly_df["amount"],
                                    name="Actual", mode="lines+markers",
                                    line=dict(color="#22d3ee", width=3))
                    fig.add_scatter(x=forecast_df["month"], y=forecast_df["predicted_amount"],
                                    name="Forecast", mode="lines+markers",
                                    line=dict(color="#a78bfa", width=3, dash="dash"),
                                    fill="tozeroy", fillcolor="rgba(167,139,250,.12)")
                    fig.update_layout(title="Actual vs Forecast Monthly Expenses",
                                      hovermode="x unified")
                    st.plotly_chart(style_fig(fig, 440), use_container_width=True)

                budget_lookup = {r["month"]: float(r["total"] or 0) for r in get_all_budgets()}
                comparison_df = forecast_df[["month", "predicted_amount"]].copy()
                comparison_df["monthly_budget"] = comparison_df["month"].map(budget_lookup).fillna(0)
                comparison_df["difference"] = comparison_df["monthly_budget"] - comparison_df["predicted_amount"]
                comparison_df["status"] = np.where(
                    comparison_df["monthly_budget"] <= 0, "Budget Not Set",
                    np.where(comparison_df["difference"] >= 0, "Within Budget", "Over Budget"),
                )

                with t2:
                    fig = go.Figure()
                    fig.add_bar(x=comparison_df["month"], y=comparison_df["monthly_budget"],
                                name="Budget", marker_color="#6366f1")
                    fig.add_bar(x=comparison_df["month"], y=comparison_df["predicted_amount"],
                                name="AI Prediction", marker_color="#f472b6")
                    fig.update_layout(barmode="group", title="Monthly Budget vs AI Prediction")
                    st.plotly_chart(style_fig(fig, 420), use_container_width=True)

                    over = comparison_df[comparison_df["status"] == "Over Budget"]
                    if not over.empty:
                        st.warning(f"AI predicts expenses above budget in {len(over)} month(s).")
                    else:
                        st.success("No budget exceedance predicted for months with a configured budget.")
                    st.caption("Budget changes affect this comparison only. Predictions are "
                               "calculated separately from actual expense records.")

                with t3:
                    disp = comparison_df.rename(columns={
                        "month": "Month", "predicted_amount": "AI Predicted Expense",
                        "monthly_budget": "Monthly Budget", "difference": "Remaining Budget",
                        "status": "Budget Status",
                    })
                    st.dataframe(
                        disp, use_container_width=True, hide_index=True,
                        column_config={
                            "AI Predicted Expense": st.column_config.NumberColumn(format="Rs. %.2f"),
                            "Monthly Budget": st.column_config.NumberColumn(format="Rs. %.2f"),
                            "Remaining Budget": st.column_config.NumberColumn(format="Rs. %.2f"),
                        },
                    )
                    st.download_button(
                        "⬇️ Download 2027 Forecast CSV",
                        forecast_df.to_csv(index=False).encode("utf-8"),
                        file_name="personal_expense_forecast_2027.csv", mime="text/csv",
                    )

                    with st.expander("View Personal Expense Records"):
                        rec = expense_df[["date", "description", "category", "amount"]].copy()
                        st.dataframe(rec.sort_values("date", ascending=False),
                                     use_container_width=True, hide_index=True)

    except Exception as error:
        st.error(f"Could not generate personal forecast: {error}")

# =====================================================
# 16. FOOTER
# =====================================================

st.sidebar.divider()
st.sidebar.caption("AI Expense Intelligence | Personal Finance System")