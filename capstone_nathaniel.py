import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

# Load the data 

df = pd.read_csv("data/capstone_accounting.csv")

print("Raw shape:", df.shape)
print(df.head())

print("\nColumn types:")
df.info()

print("\nMissing values by column:")
print(df.isna().sum())

print("\nSummary of numeric columns:")
print(df.describe())

print("\nExact duplicate rows:", df.duplicated().sum())

print("\nExpense category counts:")
print(df["Expense Category"].value_counts(dropna=False))

# Clean

# Use column names listed in the assignment so they're consistent throughout the project
df.columns = df.columns.str.strip().str.lower().str.replace(r"\s+", "_", regex=True) # AI HELPED FIX ERROR

print("\nStandardized column names:")
print(df.columns.tolist())

# Remove repeated copies of the same invoice so they count only once
rows_before = len(df)
df = df.drop_duplicates()

print("\nDuplicate rows removed:", rows_before - len(df))
print("Rows remaining:", len(df))

# Fix the Spacing and Capitalization, then correct the two typeos found in the data. 

df["expense_category"] = df["expense_category"].str.strip().str.title().replace({"Office Suplies": "Office Supplies", "Sofware": "Software",})

print("\nCleaned expense category counts:")
print(df["expense_category"].value_counts())

# Remove currency formatting and keep negative amounts because they show credit memos
df["amount"] = pd.to_numeric(
    df["amount"].str.replace("$", "", regex=False).str.replace(",","", regex=False),errors="coerce",)

print("\nMissing amounts after conversion:", df["amount"].isna().sum())
print("Credit memos:", (df["amount"] < 0).sum()) # AI HELPED FIX ERROR

# Accept both date formats in the ledger and mark invalid dates as missing

df["invoice_date"] = pd.to_datetime(
    df["invoice_date"],
    format="mixed",
    errors="coerce",
)

print("\nMissing or invalid dates:", df["invoice_date"].isna().sum())

# Treat 999 as missing because it would distort payment statistics.
invalid_payment_time = df["days_to_pay"].eq(9999)
df["days_to_pay"] = df["days_to_pay"].mask(invalid_payment_time)

print("\nInvalid payment times replaced:", invalid_payment_time.sum())
print("Missing payment times after cleaning:", df["days_to_pay"].isna().sum())
print("Maximum days to pay after cleaning", df["days_to_pay"].max())

# Keep invoices with missing departments in the ledger without assigning them to a real department

df["department"] = df["department"].fillna("Unknown")

print("\nInvoices with unknown department:", df["department"].eq("Unknown").sum())
print("Cleaned row count:", len(df))

# 3. Derived Columns

# Extract the number of days allowed so it can be compared with days_to_pay
df["term_days"] = pd.to_numeric(
    df["payment_terms"].str.extract(r"(\d+)", expand=False), errors="coerce",
)

print("\nPayment terms and allowed days:")
print(df[["payment_terms", "term_days"]].drop_duplicates())
print("Unrecongized payment terms:", df["term_days"].isna().sum())

# Leave late status unknown when payment time or payment terms are missing.
missing_payment_data = df["days_to_pay"].isna() | df["term_days"].isna()
df["is_late"] = df["days_to_pay"].gt(df["term_days"]).astype("boolean")
df["is_late"] = df["is_late"].mask(missing_payment_data)

print("\nLate payment status:")
print(df["is_late"].value_counts(dropna=False))

# Keep the year and month together so spending can be grouped in date order.
df["invoice_month"] = df["invoice_date"].dt.to_period("M")

print("\nInvoice months:")
print(df["invoice_month"].value_counts(dropna=False).sort_index())

# 4. SUMMARY

print("\nCleaned dataset shape:", df.shape)

print("\nMissing values after cleaning:")
print(df.isna().sum())

print("\nCleaned numeric summary:")
print(df[["amount", "days_to_pay", "term_days"]].describe().round(2))

# 5. Business Question 1
# Which vendors and payment terms get paid late most often?

# Exclude invoices whose payment status couldn't be determined
known_status = df.dropna(subset=["is_late"])

late_by_vendor_terms = (
    known_status.groupby(["vendor", "payment_terms"])["is_late"].agg(invoices_with_known_status="count", late_invoices="sum")

)

late_by_vendor_terms["late_rate_pct"] = (
    late_by_vendor_terms["late_invoices"] / late_by_vendor_terms["invoices_with_known_status"] * 100
)

print("\nLate payments by vendor and payment terms:")
print(late_by_vendor_terms.round(1).to_string())

late_by_terms = (
    known_status.groupby("term_days")["is_late"].agg(invoices_with_known_status="count", late_invoices="sum")
)

late_by_terms["late_rate_pct"] = (
    late_by_terms["late_invoices"] / late_by_terms["invoices_with_known_status"] * 100
)

print("\nLate payments by payment term:")
print(late_by_terms.round(1).to_string())

# Chart for Question 1

charts_dir = Path("charts")
charts_dir.mkdir(exist_ok=True)

chart_data = late_by_vendor_terms.reset_index().sort_values("late_rate_pct")
vendor_labels = chart_data["vendor"] + " (" + chart_data["payment_terms"] + ")"

fig, ax = plt.subplots(figsize=(10,7))
ax.barh(vendor_labels, chart_data["late_rate_pct"], color="steelblue")
ax.set_title("Late Payment Rate by Vendor and Payment Terms")
ax.set_xlabel("Invoices paid late (percent of invoices with known status)")
ax.set_xlim(0,100)

fig.tight_layout()
fig.savefig(charts_dir / "q1_late_payment_rate.png", dpi = 150)
plt.close(fig)

# Business Question 2
# Which departments spend the most, and what do they spend it on?

spending_by_department = df.pivot_table(
    index="department",
    columns="expense_category",
    values="amount",
    aggfunc="sum",
    fill_value=0,
)

spending_by_department["Total"] = spending_by_department.sum(axis=1)
spending_by_department = spending_by_department.sort_values(
    "Total", ascending=False
)

print("\nNet spending by department and expense category:")
print(spending_by_department.round(2).to_string())

# Chart for Question 2

department_chart = (
    spending_by_department.sort_values("Total").drop(columns="Total").div(1_000_000)
)

fig, ax = plt.subplots(figsize=(11,6))
department_chart.plot(kind="barh", stacked=True, ax=ax, colormap="tab10")

ax.set_title("Net Spending by Department and Expense Category")
ax.set_xlabel("Net Spending ($ millions)")
ax.set_ylabel("Department")
ax.legend(title="Expense category", loc="upper left", bbox_to_anchor=(1.02,1))

fig.tight_layout()
fig.savefig(charts_dir / "q2_department_spending_png", dpi = 150)
plt.close(fig)

# Business Question 3
# Does spending jump at the start or end of the year?

# Invoices without a valid date can't be assigned to a month
monthly_spending = (
    df.dropna(subset=["invoice_month"]).groupby("invoice_month")["amount"].sum().sort_index()
)

print("\nMonthly net spending")
print(monthly_spending.map("${:,.2f}".format).to_string())


# Chart for Question 3

fig, ax = plt.subplots(figsize=(10,5))

ax.plot(
    monthly_spending.index.strftime("%b"),
    monthly_spending / 1000000,
    marker="o",
    color="steelblue",
)

ax.set_title("Monthly Net Spending in 2025")
ax.set_xlabel("Invoice Month")
ax.set_ylabel("Net Spending ($ millions)")
ax.grid(axis="y", alpha=0.3)

fig.tight_layout
fig.savefig(charts_dir / "q3_monthly_spending_png", dpi=150)
plt.close(fig)

# 8. Save the Cleaned Data

df.to_csv("data/clean_data.csv", index=False)
print("\nSaved data/clean_data.csv")