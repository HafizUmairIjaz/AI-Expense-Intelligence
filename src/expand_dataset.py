
import pandas as pd
from pathlib import Path
import shutil

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "dataset" / "cleaned_expenses.csv"
BACKUP_PATH = BASE_DIR / "dataset" / "cleaned_expenses_before_expansion.csv"

# 10 new examples for each category
NEW_EXAMPLES = {
    "Healthcare": [
        ("fever medicine purchase", "Medicine", 18.50),
        ("doctor consultation for fever", "Doctor", 45.00),
        ("pharmacy prescription refill", "Medicine", 22.00),
        ("blood test at medical lab", "Medical Test", 35.00),
        ("hospital consultation fee", "Hospital", 60.00),
        ("pain relief tablets", "Medicine", 12.00),
        ("dental cleaning appointment", "Dental", 75.00),
        ("annual health checkup", "Medical Checkup", 90.00),
        ("cough syrup from pharmacy", "Medicine", 9.50),
        ("eye examination at clinic", "Medical Checkup", 40.00)
    ],

    "Food": [
        ("weekly grocery shopping", "Groceries", 85),
        ("fresh vegetables from market", "Groceries", 24),
        ("lunch at local restaurant", "Restaurant", 18),
        ("coffee and sandwich", "Cafe", 11.5),
        ("bakery bread and pastries", "Bakery", 14),
        ("online food delivery order", "Food Delivery", 27),
        ("milk eggs and cheese", "Groceries", 19),
        ("family dinner at restaurant", "Restaurant", 62),
        ("fresh fruit purchase", "Groceries", 16),
        ("breakfast at cafe", "Cafe", 13)
    ],

    "Transportation": [
        ("petrol station fuel purchase", "Fuel", 45),
        ("city bus fare", "Public Transport", 3),
        ("taxi ride to office", "Taxi", 16),
        ("monthly train pass", "Public Transport", 55),
        ("car parking fee", "Parking", 8),
        ("vehicle oil change", "Vehicle Maintenance", 48),
        ("ride sharing trip", "Taxi", 12),
        ("highway toll payment", "Toll", 6.5),
        ("car tire replacement", "Vehicle Maintenance", 95),
        ("subway travel ticket", "Public Transport", 4)
    ],

    "Housing": [
        ("monthly apartment rent", "Rent", 950),
        ("home electricity bill", "Utilities", 78),
        ("monthly water bill", "Utilities", 25),
        ("home internet bill", "Utilities", 55),
        ("home cleaning supplies", "Household", 22),
        ("plumbing repair service", "Home Repair", 85),
        ("furniture repair expense", "Home Repair", 60),
        ("gas utility bill", "Utilities", 42),
        ("home maintenance service", "Home Maintenance", 110),
        ("kitchen household items", "Household", 34)
    ],

    "Education": [
        ("university tuition payment", "Tuition", 1200),
        ("computer science textbook", "Books", 65),
        ("online programming course", "Online Course", 49),
        ("school stationery supplies", "Stationery", 18),
        ("exam registration fee", "Exam Fee", 35),
        ("university lab fee", "Academic Fee", 40),
        ("language learning course", "Online Course", 75),
        ("notebook and pens purchase", "Stationery", 12),
        ("educational workshop ticket", "Workshop", 30),
        ("library membership fee", "Academic Fee", 20)
    ],

    "Entertainment": [
        ("cinema movie ticket", "Movies", 15),
        ("monthly music streaming subscription", "Subscription", 11),
        ("video streaming subscription", "Subscription", 14),
        ("concert admission ticket", "Events", 85),
        ("video game purchase", "Gaming", 42),
        ("bowling alley visit", "Recreation", 28),
        ("museum entry ticket", "Events", 18),
        ("online game subscription", "Gaming", 10),
        ("theme park admission", "Recreation", 65),
        ("theater performance ticket", "Events", 38)
    ],

    "Shopping": [
        ("new pair of running shoes", "Clothing", 78),
        ("winter jacket purchase", "Clothing", 95),
        ("mobile phone accessories", "Electronics", 25),
        ("online clothing order", "Clothing", 54),
        ("backpack purchase", "Accessories", 39),
        ("wireless headphones purchase", "Electronics", 88),
        ("home decor shopping", "Home Goods", 32),
        ("watch purchase", "Accessories", 120),
        ("kitchen appliance purchase", "Electronics", 145),
        ("gift shop purchase", "Gifts", 27)
    ],

    "Personal": [
        ("haircut at barber shop", "Personal Care", 20),
        ("salon haircut appointment", "Personal Care", 35),
        ("skin care products purchase", "Personal Care", 29),
        ("laundry and dry cleaning", "Personal Services", 18),
        ("personal grooming supplies", "Personal Care", 16),
        ("spa treatment appointment", "Personal Care", 75),
        ("cosmetics purchase", "Personal Care", 31),
        ("clothing alteration service", "Personal Services", 22),
        ("personal care toiletries", "Personal Care", 14),
        ("massage therapy session", "Personal Care", 65)
    ],

    "Savings/Investments": [
        ("monthly savings deposit", "Savings", 200),
        ("retirement account contribution", "Retirement", 150),
        ("emergency fund deposit", "Savings", 100),
        ("index fund investment", "Investment", 250),
        ("mutual fund contribution", "Investment", 175),
        ("fixed deposit contribution", "Savings", 300),
        ("stock portfolio investment", "Investment", 220),
        ("individual retirement savings", "Retirement", 125),
        ("monthly investment plan payment", "Investment", 180),
        ("long term savings transfer", "Savings", 90)
    ],

    "Debt Payments": [
        ("monthly credit card payment", "Credit Card", 180),
        ("personal loan installment", "Loan", 240),
        ("student loan repayment", "Student Loan", 160),
        ("car loan monthly installment", "Auto Loan", 310),
        ("credit card balance repayment", "Credit Card", 125),
        ("mortgage loan installment", "Mortgage", 850),
        ("education loan payment", "Student Loan", 145),
        ("bank loan repayment", "Loan", 200),
        ("monthly debt installment", "Loan", 95),
        ("vehicle finance payment", "Auto Loan", 275)
    ],

    "Miscellaneous": [
        ("postage and shipping fee", "Other", 12),
        ("charity donation payment", "Donation", 40),
        ("passport application fee", "Fees", 65),
        ("document photocopy charges", "Fees", 5),
        ("pet vaccination appointment", "Pet Care", 48),
        ("pet grooming service", "Pet Care", 32),
        ("legal document processing fee", "Fees", 75),
        ("community donation contribution", "Donation", 25),
        ("luggage storage service", "Other", 14),
        ("miscellaneous household service", "Other", 28)
    ]
}


def main():

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    required_columns = [
        "date", "category", "subcategory",
        "description", "amount", "income"
    ]

    if not all(col in df.columns for col in required_columns):
        raise ValueError("Dataset columns do not match expected structure.")

    # Create backup only once
    if not BACKUP_PATH.exists():
        shutil.copy2(DATA_PATH, BACKUP_PATH)

    existing = set(
        zip(
            df["description"].fillna("").astype(str).str.strip().str.lower(),
            df["category"].fillna("").astype(str).str.strip()
        )
    )

    new_rows = []

    for category, examples in NEW_EXAMPLES.items():

        for description, subcategory, amount in examples:

            key = (description.lower(), category)

            if key not in existing:

                new_rows.append({
                    "date": "2024-11-15",
                    "category": category,
                    "subcategory": subcategory,
                    "description": description,
                    "amount": amount,
                    "income": 0
                })

                existing.add(key)

    if not new_rows:
        print("No new examples to add.")
        return

    new_df = pd.DataFrame(new_rows)

    expanded_df = pd.concat(
        [df, new_df],
        ignore_index=True
    )

    expanded_df.to_csv(DATA_PATH, index=False)

    print("\nDataset expansion completed!")
    print("Original records:", len(df))
    print("Added records:", len(new_df))
    print("Total records:", len(expanded_df))

    print("\nUpdated categories:")
    print(expanded_df["category"].value_counts())

    print("\nBackup:", BACKUP_PATH)


if __name__ == "__main__":
    main()
