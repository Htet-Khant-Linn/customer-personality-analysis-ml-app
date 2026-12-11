import pickle
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


data_path = "data/marketing_campaign.csv"
model_path = "model/customer_model.pkl"

st.title("Customer Personality Analysis")

st.subheader("About the Dataset")
st.markdown(
    "The Customer Personality Analysis dataset contains customer profiles, "
    "spending habits, purchase history, and responses to marketing campaigns. "
    "[View the dataset on Kaggle]"
    "(https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis)"
)

st.subheader("About the Project")
st.markdown(
    "This project uses K-Means clustering to group customers by income, "
    "days since their last purchase, total spending, and purchase counts across "
    "web, catalog, and store channels. The app lets you explore the two groups "
    "and predict whether a new customer fits the higher- or lower-spending segment."
)

with open(model_path, "rb") as file:
    saved = pickle.load(file)

model = saved["model"]
features = saved["features"]
cluster_names = saved["cluster_names"]

df = pd.read_csv(data_path, sep="\t")
spending_columns = [
    "MntWines", "MntFruits", "MntMeatProducts",
    "MntFishProducts", "MntSweetProducts", "MntGoldProds",
]

df["TotalSpending"] = df[spending_columns].sum(axis=1, min_count=len(spending_columns))
df = df.drop_duplicates().dropna(subset=features)
customers = df.loc[df["Income"] < 200000, features].copy()
customers["Cluster"] = model.predict(customers[features])

# Sidebar controls for exploring the saved clusters.

with st.sidebar:
    logo_path = "parami.jpg"
    st.image(str(logo_path))

    st.subheader("Student Information")
    st.markdown(
        "**Student Name:** "
        "[Htet Khant Linn](https://htet-khant-linn.github.io/my-portfolio/)"
    )
    st.markdown("**Student ID:** PIUS20230064")
    st.markdown("**Course:** CS 300 - Introduction to Machine Learning")
    st.markdown("**Project:** Customer Personality Analysis App")
    st.markdown("**Model:** K-Means Clustering (`k=2`) with StandardScaler and PCA")
    st.markdown("[View Project on GitHub](https://github.com/Htet-Khant-Linn/customer-personality-analysis-ml-app)")

    st.divider()

    st.subheader("Dashboard Controls")
    x_feature = st.selectbox("X-axis feature", features, index=0)
    y_feature = st.selectbox("Y-axis feature", features, index=2)
    cluster_choice = st.selectbox(
        "Cluster shown in table",
        sorted(cluster_names),
        format_func=cluster_names.get,
    )

table, chart = st.columns(2)
with table:
    st.subheader("Cluster data table")
    show_all = st.checkbox("Show all customers")
    visible = customers if show_all else customers[customers["Cluster"] == cluster_choice]
    st.dataframe(visible.assign(Cluster=visible["Cluster"].map(cluster_names)))

with chart:
    st.subheader("Cluster visualization")
    fig, ax = plt.subplots()
    for cluster, group in customers.groupby("Cluster"):
        ax.scatter(group[x_feature], group[y_feature], s=10, alpha=0.5,
                   label=cluster_names[cluster])
        # Mark the mean of the displayed features for each cluster.
        ax.scatter(group[x_feature].mean(), group[y_feature].mean(),
                   marker="X", s=100, color="black",
                   label="Cluster mean" if cluster == min(cluster_names) else None)
    ax.set_xlabel(x_feature)
    ax.set_ylabel(y_feature)
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)

st.header("Predict a new customer's segment")


def customer_input(label, feature, number_type=int):
    values = customers[feature]

    return st.number_input(
        label,
        min_value=number_type(values.min()),
        max_value=number_type(values.max()),
        value=number_type(values.median()),
    )


with st.form("customer_form"):
    customer_details, purchase_history = st.columns(2)

    with customer_details:
        income = customer_input("Income", "Income", float)
        recency = customer_input("Days since last purchase", "Recency")
        total_spending = customer_input("Total spending", "TotalSpending", float)

    with purchase_history:
        web_purchases = customer_input("Web purchases", "NumWebPurchases")
        catalog_purchases = customer_input("Catalog purchases", "NumCatalogPurchases")
        store_purchases = customer_input("Store purchases", "NumStorePurchases")

    submitted = st.form_submit_button("Predict segment")


if submitted:
    # Use the same feature names and order as in training.
    customer = pd.DataFrame([{
        "Income": income,
        "Recency": recency,
        "TotalSpending": total_spending,
        "NumWebPurchases": web_purchases,
        "NumCatalogPurchases": catalog_purchases,
        "NumStorePurchases": store_purchases,
    }], columns=saved["features"])

    cluster = saved["model"].predict(customer)[0]
    segment = cluster_names[cluster]
    st.success(f"Predicted segment: {segment}")