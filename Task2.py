import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
# LOAD DATASET
df = pd.read_csv("Unemployment in India.csv")

# DATA CLEANING
# Remove extra spaces from column names
df.columns = df.columns.str.strip()

# Rename columns
df.rename(columns={
    "Estimated Unemployment Rate (%)": "Unemployment_Rate",
    "Estimated Employed": "Employed",
    "Estimated Labour Participation Rate (%)": "Labour_Participation_Rate"
}, inplace=True)

# Convert Date column
df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)

# Create Year and Month columns
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Month_Name"] = df["Date"].dt.month_name()

# Remove missing values
df.dropna(inplace=True)


# BASIC INFORMATION
print("=" * 50)
print("DATASET INFORMATION")
print("=" * 50)

print("\nShape:", df.shape)

print("\nColumns:")
print(df.columns)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())


# OVERALL UNEMPLOYMENT RATE
avg_unemployment = df["Unemployment_Rate"].mean()

print("\nAverage Unemployment Rate:",
      round(avg_unemployment, 2), "%")


# VISUALIZATION SETTINGS


sns.set_style("whitegrid")


# 1. UNEMPLOYMENT TREND OVER TIME
plt.figure(figsize=(12, 6))

monthly_trend = (
    df.groupby("Date")["Unemployment_Rate"]
    .mean()
)

plt.plot(
    monthly_trend.index,
    monthly_trend.values,
    marker="o"
)

plt.title("Average Unemployment Rate Over Time")
plt.xlabel("Date")
plt.ylabel("Unemployment Rate (%)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# 2. COVID-19 IMPACT ANALYSIS


pre_covid = df[df["Date"] < "2020-03-01"]
covid_period = df[df["Date"] >= "2020-03-01"]

pre_rate = pre_covid["Unemployment_Rate"].mean()
covid_rate = covid_period["Unemployment_Rate"].mean()

print("\nPre-COVID Average Unemployment:",
      round(pre_rate, 2), "%")

print("COVID Period Average Unemployment:",
      round(covid_rate, 2), "%")

comparison = pd.DataFrame({
    "Period": ["Pre-COVID", "COVID"],
    "Rate": [pre_rate, covid_rate]
})

plt.figure(figsize=(7, 5))

sns.barplot(
    data=comparison,
    x="Period",
    y="Rate"
)

plt.title("Impact of COVID-19 on Unemployment")
plt.ylabel("Average Unemployment Rate (%)")
plt.show()

# 3. TOP 10 STATES WITH HIGHEST
# UNEMPLOYMENT


state_unemployment = (
    df.groupby("Region")["Unemployment_Rate"]
    .mean()
    .sort_values(ascending=False)
)

print("\nTop 10 States by Unemployment Rate")
print(state_unemployment.head(10))

plt.figure(figsize=(12, 6))

state_unemployment.head(10).plot(
    kind="bar"
)

plt.title("Top 10 States with Highest Unemployment")
plt.xlabel("State")
plt.ylabel("Unemployment Rate (%)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# 4. LOWEST UNEMPLOYMENT STATES


plt.figure(figsize=(12, 6))

state_unemployment.tail(10).plot(
    kind="bar",
    color="green"
)

plt.title("States with Lowest Unemployment")
plt.xlabel("State")
plt.ylabel("Unemployment Rate (%)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# 5. MONTHLY / SEASONAL TREND


monthly_avg = (
    df.groupby("Month_Name")["Unemployment_Rate"]
    .mean()
)

month_order = [
    "January","February","March","April",
    "May","June","July","August",
    "September","October","November","December"
]

monthly_avg = monthly_avg.reindex(month_order)

plt.figure(figsize=(12, 6))

sns.lineplot(
    x=monthly_avg.index,
    y=monthly_avg.values,
    marker="o"
)

plt.title("Monthly Unemployment Trend")
plt.xlabel("Month")
plt.ylabel("Average Unemployment Rate (%)")
plt.xticks(rotation=45)
plt.show()


# 6. URBAN VS RURAL ANALYSIS


area_avg = (
    df.groupby("Area")["Unemployment_Rate"]
    .mean()
)

print("\nUrban vs Rural Unemployment")
print(area_avg)

plt.figure(figsize=(6, 5))

sns.barplot(
    x=area_avg.index,
    y=area_avg.values
)

plt.title("Urban vs Rural Unemployment")
plt.ylabel("Average Unemployment Rate (%)")
plt.show()


# 7. EMPLOYMENT VS UNEMPLOYMENT


plt.figure(figsize=(8, 6))

sns.scatterplot(
    data=df,
    x="Employed",
    y="Unemployment_Rate",
    hue="Area"
)

plt.title("Employment vs Unemployment")
plt.show()


# 8. CORRELATION HEATMAP


plt.figure(figsize=(8, 6))

corr = df[
    [
        "Unemployment_Rate",
        "Employed",
        "Labour_Participation_Rate"
    ]
].corr()

sns.heatmap(
    corr,
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Matrix")
plt.show()


# 9. YEAR-WISE ANALYSIS

yearly_avg = (
    df.groupby("Year")["Unemployment_Rate"]
    .mean()
)

plt.figure(figsize=(8, 5))

yearly_avg.plot(
    kind="bar"
)

plt.title("Year-wise Average Unemployment")
plt.ylabel("Rate (%)")
plt.show()


# INSIGHTS

highest_state = state_unemployment.idxmax()
highest_rate = state_unemployment.max()

lowest_state = state_unemployment.idxmin()
lowest_rate = state_unemployment.min()

print("\n" + "=" * 50)
print("PROJECT INSIGHTS")
print("=" * 50)

print(f"\nAverage Unemployment Rate: {avg_unemployment:.2f}%")

print(f"\nHighest Unemployment State:")
print(f"{highest_state} ({highest_rate:.2f}%)")

print(f"\nLowest Unemployment State:")
print(f"{lowest_state} ({lowest_rate:.2f}%)")

print(f"\nPre-COVID Average: {pre_rate:.2f}%")
print(f"COVID Average: {covid_rate:.2f}%")

if covid_rate > pre_rate:
    print("\nCOVID-19 caused a significant rise in unemployment.")
else:
    print("\nCOVID-19 had limited impact on unemployment.")

print("\nPolicy Suggestions:")
print("1. Increase employment generation programs.")
print("2. Support MSMEs and local businesses.")
print("3. Improve skill-development initiatives.")
print("4. Strengthen social security measures.")
print("5. Create targeted employment schemes for highly affected states.")

print("\nAnalysis Completed Successfully!")