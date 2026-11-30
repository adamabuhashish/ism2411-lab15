# ISM2411 Lab 15 — Aggregate & Chart — Capstone Warm-up
# Name: Adam Abuhashish
# Run from this folder:  python3 aggregate.py

import pandas as pd
import matplotlib
matplotlib.use("Agg")              # save charts to files without opening windows
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import StrMethodFormatter

DOLLARS = StrMethodFormatter("${x:,.0f}")   # shows 200000 as $200,000

df = pd.read_csv("data/clean_sales.csv")
df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
print(f"Loaded {len(df)} orders")

# =================================================================
# Q1: Revenue by region
# Business question: Which region brings in the most revenue?
# =================================================================
q1 = df.groupby("region")["revenue"].sum().reset_index()
q1 = q1.sort_values("revenue", ascending=False)
print("\nQ1 - Revenue by region")
print(q1.to_string(index=False))

plt.figure(figsize=(8, 5))
plt.bar(q1["region"], q1["revenue"], color=["#2a6f97", "#468faf", "#61a5c2", "#89c2d9"])
plt.title("Total Revenue by Region (2025)")
plt.xlabel("Region")
plt.ylabel("Total Revenue ($)")
plt.gca().yaxis.set_major_formatter(DOLLARS)
plt.tight_layout()
plt.savefig("charts/q1_revenue_by_region.png", dpi=150)
plt.close()

top = q1.iloc[0]
print(f"Finding: {top['region']} is the top region with ${top['revenue']:,.2f} in revenue.")
# Finding: South is the top region with $577,070.57 in revenue.

# =================================================================
# Q2: Monthly revenue trend
# Business question: Which months are strongest, and is there a seasonal pattern?
# =================================================================
df["month"] = df["order_date"].dt.month
q2 = df.groupby("month")["revenue"].sum().reset_index()
print("\nQ2 - Revenue by month")
print(q2.to_string(index=False))

plt.figure(figsize=(9, 5))
plt.plot(q2["month"], q2["revenue"], marker="o", color="#2a6f97")
plt.title("Monthly Revenue Trend (2025)")
plt.xlabel("Month")
plt.ylabel("Total Revenue ($)")
plt.gca().yaxis.set_major_formatter(DOLLARS)
plt.xticks(range(1, 13), ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("charts/q2_monthly_trend.png", dpi=150)
plt.close()

peak = q2.loc[q2["revenue"].idxmax()]
avg_month = q2["revenue"].mean()
pct_above = (peak["revenue"] - avg_month) / avg_month * 100
print(f"Finding: Month {int(peak['month'])} is the peak at ${peak['revenue']:,.2f}, "
      f"{pct_above:.1f}% above the monthly average of ${avg_month:,.2f}.")
# Finding: December is the peak month at $195,214.59, which is 30.3% above
# the monthly average of $149,816.28 (a clear holiday-season spike).

# =================================================================
# Q3: Order size distribution
# Business question: What does a typical order look like?
# =================================================================
median_order = df["revenue"].median()
mean_order = df["revenue"].mean()
print("\nQ3 - Order size")
print(f"Median order: ${median_order:,.2f}")
print(f"Mean order:   ${mean_order:,.2f}")

plt.figure(figsize=(8, 5))
plt.hist(df["revenue"], bins=20, color="#468faf", edgecolor="white")
plt.axvline(median_order, color="orange", linestyle="--", label=f"Median ${median_order:,.0f}")
plt.axvline(mean_order, color="red", linestyle="--", label=f"Mean ${mean_order:,.0f}")
plt.title("Distribution of Order Size")
plt.xlabel("Order Revenue ($)")
plt.gca().xaxis.set_major_formatter(DOLLARS)
plt.ylabel("Number of Orders")
plt.legend()
plt.tight_layout()
plt.savefig("charts/q3_order_distribution.png", dpi=150)
plt.close()
# Finding: The distribution is right-skewed (a few very large orders pull the
# mean far above the median), so an analyst should report the MEDIAN as the
# "typical" order and use the mean only for total-revenue math.
# Note: 85 orders have negative revenue (likely returns/refunds), which is
# why the x-axis starts below $0.

# =================================================================
# Q4 (custom): Revenue by product category
# Business question: Which product categories should a manager prioritize
# for inventory and marketing spend?
# Chart choice: a horizontal bar chart, sorted, because we are comparing one
# number across 8 categories, and horizontal bars keep the long category
# names readable and make the ranking obvious at a glance.
# =================================================================
q4 = df.groupby("product_category")["revenue"].sum().sort_values()
share = q4 / q4.sum() * 100
print("\nQ4 - Revenue by product category")
print(q4.to_string())

plt.figure(figsize=(9, 5))
bars = plt.barh(q4.index, q4.values, color="#61a5c2")
bars[-1].set_color("#2a6f97")      # highlight the top category
for i, (val, pct) in enumerate(zip(q4.values, share.values)):
    plt.text(val, i, f"  {pct:.0f}%", va="center")
plt.title("Which Product Categories Drive Revenue? (2025)")
plt.xlabel("Total Revenue ($)")
plt.gca().xaxis.set_major_formatter(DOLLARS)
plt.xlim(0, q4.max() * 1.1)        # room for the % labels
plt.ylabel("Product Category")
plt.tight_layout()
plt.savefig("charts/q4_custom.png", dpi=150)
plt.close()
print(f"Finding: {q4.index[-1]} leads with ${q4.iloc[-1]:,.2f} "
      f"({share.iloc[-1]:.1f}% of all revenue).")
# Finding: Electronics leads with $588,741.47 (32.3% of all revenue), and
# Electronics + Furniture together bring in more than half of total revenue.

# =================================================================
# Exercise 5: Seaborn version of Q1
# =================================================================
plt.figure(figsize=(8, 5))
sns.barplot(data=q1, x="region", y="revenue", hue="region", palette="Blues_r", legend=False)
plt.title("Total Revenue by Region (2025) - Seaborn")
plt.xlabel("Region")
plt.ylabel("Total Revenue ($)")
plt.gca().yaxis.set_major_formatter(DOLLARS)
plt.tight_layout()
plt.savefig("charts/q1_revenue_by_region_seaborn.png", dpi=150)
plt.close()
# Difference: Seaborn reads straight from the DataFrame by column name
# (x="region", y="revenue") and picks a matching color palette on its own,
# so it takes less code than listing colors by hand in matplotlib and looks
# more polished by default.

# =================================================================
# Exercise 6: Multiple aggregations
# =================================================================
q6 = df.groupby("region").agg(
    total_revenue=("revenue", "sum"),
    order_count=("revenue", "count"),
)
q6["avg_order_value"] = q6["total_revenue"] / q6["order_count"]
print("\nExercise 6 - Revenue and orders by region")
print(q6.round(2))
print(f"Most orders: {q6['order_count'].idxmax()}")
print(f"Highest average order value: {q6['avg_order_value'].idxmax()}")
# Answer: South has the most orders (1,465). North has the highest average
# order value ($423.57), so North customers buy less often but spend more per order.

# =================================================================
# SELF-ASSESSMENT
# =================================================================
# 1) Could a stranger state the key finding in 10 seconds?
#    Mostly yes. Q1 and Q4 are sorted bar charts, so the leader is obvious, and
#    Q2's markers make the December spike easy to spot. Q3 is the hardest to read
#    in 10 seconds, so I added mean and median lines with a legend; a title that
#    states the takeaway ("Most orders are small") would make it even faster.
#
# 2) Findings as numbers with context:
#    Q1: South drove $577,070.57 in revenue, which is 28.9% above the average
#        region ($447,633.02).
#    Q2: December drove $195,214.59 in revenue, which is 30.3% above the average
#        month ($149,816.28).
#    Q3: The median order is $143.00, while the mean is $388.70 (172% higher),
#        because a small number of large orders pull the mean up.
#    (Note: 108 orders have no region, so region totals add to slightly less
#    than the $1,824,966.44 overall total.)
#
# 3) What felt difficult or unclear?
#    Getting the dates to work was the trickiest part: some order_date values
#    are blank, so I had to parse with errors="coerce" before using .dt.month.
#    Choosing the right chart for my own question (Q4) also took thought. For the
#    capstone I want to plan my business questions first, then pick charts.
