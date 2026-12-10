
import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
import numpy as np
from pathlib import Path

# Resolve files relative to this app.py, not the Colab notebook folder.
BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
RETAIL_DATA_PATH = ARTIFACTS_DIR / "retail_data.joblib"
FAISS_INDEX_PATH = ARTIFACTS_DIR / "retail_knowledge.index"
KNOWLEDGE_CHUNKS_PATH = ARTIFACTS_DIR / "knowledge_chunks.json"

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="RetailMind AI",
    page_icon="🛍️",
    layout="wide"
)

# --------------------------------------------------
# 2. LOAD SAVED ARTIFACTS
# --------------------------------------------------

@st.cache_data
def load_retail_data():
    return joblib.load(RETAIL_DATA_PATH)

try:
    bundle = load_retail_data()

    business_kpis = bundle["business_kpis"]
    product_analysis = bundle["product_analysis"]
    monthly_summary = bundle["monthly_summary"]
    country_summary = bundle["country_summary"]
    rfm = bundle["rfm"]
    returns_data = bundle["returns_data"]

except Exception as error:
    st.error(f"Unable to load retail data: {error}")
    st.stop()


# --------------------------------------------------
# 3. HELPER FUNCTIONS
# --------------------------------------------------

def format_number(value):
    return f"{value:,.0f}"

def format_currency(value):
    return f"£{value:,.2f}"


# --------------------------------------------------
# 4. APPLICATION HEADER
# --------------------------------------------------


# PHASE 6.1 - INTERACTIVE FILTERS

st.sidebar.header("Dashboard Filters")

# Select active dashboard data
if st.session_state.get("active_upload_sales") is not None:
    dashboard_sales = st.session_state["active_upload_sales"].copy()
    st.sidebar.caption(
        "Active dataset: " +
        st.session_state.get("active_upload_filename", "Uploaded file")
    )
else:
    dashboard_sales = None
    st.sidebar.caption("Active dataset: Historical Online Retail II")

if dashboard_sales is not None and not dashboard_sales.empty:
    # Date range
    min_date = dashboard_sales["InvoiceDate"].min().date()
    max_date = dashboard_sales["InvoiceDate"].max().date()

    selected_dates = st.sidebar.date_input(
        "Select date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )

    if isinstance(selected_dates, (tuple, list)) and len(selected_dates) == 2:
        start_date, end_date = selected_dates

        dashboard_sales = dashboard_sales[
            dashboard_sales["InvoiceDate"].dt.date.between(
                start_date, end_date
            )
        ]

    # Country filter
    countries_available = sorted(
        dashboard_sales["Country"].dropna().astype(str).unique().tolist()
    )

    selected_countries = st.sidebar.multiselect(
        "Select countries",
        countries_available,
        default=countries_available,
        key="dashboard_country_filter"
    )

    dashboard_sales = dashboard_sales[
        dashboard_sales["Country"].astype(str).isin(selected_countries)
    ]

    # Product search
    product_search = st.sidebar.text_input(
        "Search product",
        placeholder="Enter product name or code..."
    )

    if product_search:
        product_mask = (
            dashboard_sales["Description"].astype(str).str.contains(
                product_search, case=False, na=False
            )
            | dashboard_sales["StockCode"].astype(str).str.contains(
                product_search, case=False, na=False
            )
        )
        dashboard_sales = dashboard_sales[product_mask]

    # Filtered KPIs
    filtered_revenue = (
        dashboard_sales["Quantity"] * dashboard_sales["Price"]
    ).sum()

    k1, k2, k3, k4 = st.columns(4)

    k1.metric("Filtered Revenue", f"£{filtered_revenue:,.2f}")
    k2.metric("Filtered Orders", f"{dashboard_sales['Invoice'].nunique():,}")
    k3.metric("Filtered Units", f"{dashboard_sales['Quantity'].sum():,.0f}")
    k4.metric(
        "Filtered Customers",
        f"{dashboard_sales['Customer ID'].nunique():,}"
    )

    st.subheader("Filtered Product Performance")

    filtered_products = (
        dashboard_sales.groupby("Description")
        .agg(
            Revenue=("Revenue", "sum"),
            Units=("Quantity", "sum")
        )
        .reset_index()
        .sort_values("Revenue", ascending=False)
        .head(10)
    )

    if not filtered_products.empty:
        fig = px.bar(
            filtered_products,
            x="Description",
            y="Revenue",
            title="Top 10 Products — Selected Filters",
            hover_data=["Units"]
        )
        fig.update_layout(xaxis_tickangle=-35)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No product records match the selected filters.")

    st.subheader("Filtered Monthly Revenue")

    monthly_filtered = dashboard_sales.copy()
    monthly_filtered["Month"] = (
        monthly_filtered["InvoiceDate"].dt.to_period("M").astype(str)
    )

    monthly_filtered = (
        monthly_filtered.groupby("Month")["Revenue"]
        .sum()
        .reset_index()
    )

    if not monthly_filtered.empty:
        fig = px.line(
            monthly_filtered,
            x="Month",
            y="Revenue",
            markers=True,
            title="Monthly Revenue — Selected Filters"
        )
        st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "These interactive charts and KPIs use the uploaded dataset. "
        "The original historical dashboard remains available below."
    )
else:
    st.info(
        "Upload a compatible transaction-level retail dataset to activate "
        "the interactive date, country, and product filters."
    )


st.title("🛍️ RetailMind AI")
st.subheader("AI-Powered Retail Intelligence Platform")

st.write(
    "Explore retail performance, understand customer behavior, "
    "and discover business insights through interactive analytics."
)

st.info(
    "Dataset coverage: December 2009 – December 9, 2011. "
    "This is historical data, not live retail information."
)

st.divider()


# --------------------------------------------------
# 5. BUSINESS KPI DASHBOARD
# --------------------------------------------------

st.header("📊 Business Performance Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Total Revenue",
        format_currency(business_kpis["Total Revenue"])
    )

with col2:
    st.metric(
        "Total Orders",
        format_number(business_kpis["Total Orders"])
    )

with col3:
    st.metric(
        "Unique Customers",
        format_number(business_kpis["Unique Customers"])
    )

with col4:
    st.metric(
        "Unique Products",
        format_number(business_kpis["Unique Products"])
    )

col5, col6, col7, col8 = st.columns(4)

with col5:
    st.metric(
        "Units Sold",
        format_number(business_kpis["Total Units Sold"])
    )

with col6:
    st.metric(
        "Average Order Value",
        format_currency(business_kpis["Average Order Value"])
    )

with col7:
    st.metric(
        "Revenue Per Customer",
        format_currency(
            business_kpis["Average Revenue Per Customer"]
        )
    )

with col8:
    st.metric(
        "Return Unit Rate",
        f'{business_kpis["Return Unit Rate (%)"]:.2f}%'
    )

st.divider()


# --------------------------------------------------
# 6. MONTHLY REVENUE ANALYSIS
# --------------------------------------------------

st.header("📈 Monthly Sales Analysis")

monthly = monthly_summary.copy()

monthly = monthly.sort_values(["Year", "Month"])

fig_monthly = px.line(
    monthly,
    x="Period",
    y="Total_Revenue",
    markers=True,
    title="Monthly Revenue Trend",
    labels={
        "Period": "Month",
        "Total_Revenue": "Revenue (£)"
    }
)

fig_monthly.update_layout(
    hovermode="x unified",
    xaxis_title="Month",
    yaxis_title="Revenue (£)"
)

st.plotly_chart(fig_monthly, use_container_width=True)


# --------------------------------------------------
# 7. PRODUCT PERFORMANCE
# --------------------------------------------------

st.header("🏆 Product Performance")

# Exclude service-related codes from merchandise chart
merchandise = product_analysis[
    ~product_analysis["StockCode"].astype(str).isin(["M", "DOT"])
].copy()

top_products = merchandise.nlargest(10, "Total_Revenue")

fig_products = px.bar(
    top_products.sort_values("Total_Revenue"),
    x="Total_Revenue",
    y="Product_Name",
    orientation="h",
    title="Top 10 Merchandise Products by Revenue",
    labels={
        "Total_Revenue": "Revenue (£)",
        "Product_Name": "Product"
    }
)

st.plotly_chart(fig_products, use_container_width=True)

st.caption(
    "Manual charges and postage codes are excluded from this "
    "merchandise chart."
)

st.divider()


# --------------------------------------------------
# 8. COUNTRY PERFORMANCE
# --------------------------------------------------

st.header("🌍 Country-wise Sales Performance")

top_countries = country_summary.nlargest(10, "Total_Revenue")

fig_country = px.bar(
    top_countries.sort_values("Total_Revenue"),
    x="Total_Revenue",
    y="Country",
    orientation="h",
    title="Top 10 Countries by Revenue",
    labels={
        "Total_Revenue": "Revenue (£)",
        "Country": "Country"
    }
)

st.plotly_chart(fig_country, use_container_width=True)


# --------------------------------------------------
# 9. CUSTOMER SEGMENTATION
# --------------------------------------------------

st.header("👥 Customer Segmentation (RFM)")

segment_summary = (
    rfm.groupby("Customer_Segment")
    .size()
    .reset_index(name="Customer_Count")
    .sort_values("Customer_Count", ascending=False)
)

fig_segments = px.pie(
    segment_summary,
    names="Customer_Segment",
    values="Customer_Count",
    hole=0.45,
    title="Customer Distribution by RFM Segment"
)

st.plotly_chart(fig_segments, use_container_width=True)

st.dataframe(
    segment_summary,
    use_container_width=True,
    hide_index=True
)


# --------------------------------------------------
# 10. RETURNS ANALYSIS
# --------------------------------------------------

st.header("↩️ Product Returns Analysis")

returns = returns_data.copy()

returns["Returned_Units"] = returns["Quantity"].abs()

top_returns = (
    returns.groupby("Description")["Returned_Units"]
    .sum()
    .reset_index()
    .sort_values("Returned_Units", ascending=False)
    .head(10)
)

fig_returns = px.bar(
    top_returns.sort_values("Returned_Units"),
    x="Returned_Units",
    y="Description",
    orientation="h",
    title="Top 10 Products by Returned Units",
    labels={
        "Returned_Units": "Returned Units",
        "Description": "Product"
    }
)

st.plotly_chart(fig_returns, use_container_width=True)


# --------------------------------------------------
# 11. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "RetailMind AI | Retail analytics powered by Python, "
    "Pandas and Plotly."
)

# --------------------------------------------------
# 12. RAG KNOWLEDGE ASSISTANT
# --------------------------------------------------

import os
import json
import faiss
from sentence_transformers import SentenceTransformer
from google import genai


# Load RAG resources
@st.cache_resource
def load_rag_resources():

    index = faiss.read_index(str(FAISS_INDEX_PATH))

    with open(
        KNOWLEDGE_CHUNKS_PATH,
        "r",
        encoding="utf-8"
    ) as file:
        chunks = json.load(file)

    embedding_model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    return index, chunks, embedding_model


# Initialize Gemini client
@st.cache_resource
def get_gemini_client():

    try:
        api_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is not configured."
        )

    return genai.Client(api_key=api_key)


# Retrieve relevant documents
def retrieve_documents(question, top_k=3):

    index, chunks, embedding_model = load_rag_resources()

    query_embedding = embedding_model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    scores, indices = index.search(
        query_embedding,
        top_k
    )

    retrieved = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        retrieved.append({
            "source": chunks[idx]["source"],
            "text": chunks[idx]["text"],
            "score": float(score)
        })

    return retrieved


# Generate grounded answer
def generate_rag_answer(question, retrieved_docs):

    client = get_gemini_client()

    context = "\n\n".join(
        [
            f"Source: {doc['source']}\n{doc['text']}"
            for doc in retrieved_docs
        ]
    )

    prompt = f"""
You are RetailMind AI, a retail knowledge assistant.

Answer the user's question using the provided
retrieved knowledge.

RULES:
1. Use the supplied context as your knowledge source.
2. Do not invent facts or statistics.
3. If the context does not contain the answer,
   clearly say that the available documents do not
   provide enough information.
4. Give clear, practical explanations.
5. Do not claim that recommendations are guaranteed.

RETRIEVED CONTEXT:
{context}

USER QUESTION:
{question}

Provide a helpful answer.
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text


# --------------------------------------------------


# --------------------------------------------------
# 13. UNIFIED AI INTELLIGENCE ENGINE
# --------------------------------------------------

import re

# Business analysis tools using saved artifacts

def get_business_kpis():
    return business_kpis


def get_top_products(limit=5):
    result = product_analysis.sort_values(
        "Total_Revenue", ascending=False
    ).head(limit)

    return result[
        ["StockCode", "Product_Name", "Units_Sold",
         "Total_Revenue", "Transaction_Count"]
    ].to_dict(orient="records")


def get_monthly_revenue():
    result = monthly_summary.sort_values(
        ["Year", "Month"]
    )

    return result[
        ["Period", "Total_Orders", "Units_Sold", "Total_Revenue"]
    ].to_dict(orient="records")


def get_country_performance(limit=10):
    result = country_summary.sort_values(
        "Total_Revenue", ascending=False
    ).head(limit)

    return result.to_dict(orient="records")


def get_customer_segments():
    result = (
        rfm.groupby("Customer_Segment")
        .agg(
            Customer_Count=("Customer ID", "count"),
            Average_Spending=("Monetary", "mean"),
            Total_Spending=("Monetary", "sum")
        )
        .reset_index()
        .sort_values("Customer_Count", ascending=False)
    )

    return result.to_dict(orient="records")


def get_return_analysis(limit=10):
    temp = returns_data.copy()
    temp["Returned_Units"] = temp["Quantity"].abs()

    result = (
        temp.groupby("Description")["Returned_Units"]
        .sum()
        .reset_index()
        .sort_values("Returned_Units", ascending=False)
        .head(limit)
    )

    return result.to_dict(orient="records")


# Whitelisted analytics tools
DATA_TOOLS = {
    "business_kpis": get_business_kpis,
    "top_products": get_top_products,
    "monthly_revenue": get_monthly_revenue,
    "country_performance": get_country_performance,
    "customer_segments": get_customer_segments,
    "return_analysis": get_return_analysis
}


# Gemini decides which engine should handle the question

# PHASE 5.2 - ACTIVE DATASET TOOL OVERRIDES

# Preserve original functions for the historical dataset
_original_kpis = get_business_kpis
_original_products = get_top_products
_original_monthly = get_monthly_revenue
_original_countries = get_country_performance
_original_segments = get_customer_segments
_original_returns = get_return_analysis


def _uploaded_sales():
    return st.session_state.get("active_upload_sales")


def get_business_kpis():
    sales = _uploaded_sales()

    if sales is None:
        return _original_kpis()

    revenue = sales["Quantity"] * sales["Price"]
    orders = sales["Invoice"].nunique()

    return {
        "Total Revenue": round(float(revenue.sum()), 2),
        "Total Orders": int(orders),
        "Unique Customers": int(sales["Customer ID"].nunique()),
        "Unique Products": int(sales["StockCode"].nunique()),
        "Total Units Sold": int(sales["Quantity"].sum()),
        "Average Order Value": round(float(revenue.sum() / orders), 2)
            if orders else 0,
        "Return Transactions": int(
            len(st.session_state.get("active_upload_returns", []))
        ),
        "Dataset": st.session_state.get(
            "active_upload_filename", "Uploaded dataset"
        )
    }


def get_top_products(limit=5):
    sales = _uploaded_sales()

    if sales is None:
        return _original_products(limit=limit)

    result = (
        sales.groupby("StockCode")
        .agg(
            Product_Name=("Description", "first"),
            Units_Sold=("Quantity", "sum"),
            Total_Revenue=("Revenue", "sum"),
            Transaction_Count=("Invoice", "nunique")
        )
        .reset_index()
    )

    result = result[
        ~result["StockCode"].astype(str).isin(["M", "DOT"])
    ]

    return result.sort_values(
        "Total_Revenue", ascending=False
    ).head(limit)


def get_monthly_revenue():
    sales = _uploaded_sales()

    if sales is None:
        return _original_monthly()

    result = sales.copy()
    result["Month"] = result["InvoiceDate"].dt.to_period("M").astype(str)

    return (
        result.groupby("Month")
        .agg(
            Total_Revenue=("Revenue", "sum"),
            Units_Sold=("Quantity", "sum"),
            Total_Orders=("Invoice", "nunique")
        )
        .reset_index()
    )


def get_country_performance(limit=10):
    sales = _uploaded_sales()

    if sales is None:
        return _original_countries(limit=limit)

    result = (
        sales.groupby("Country")
        .agg(
            Total_Revenue=("Revenue", "sum"),
            Units_Sold=("Quantity", "sum"),
            Total_Orders=("Invoice", "nunique")
        )
        .reset_index()
        .sort_values("Total_Revenue", ascending=False)
    )

    return result.head(limit)


def get_customer_segments():
    sales = _uploaded_sales()

    if sales is None:
        return _original_segments()

    customer_data = sales.dropna(subset=["Customer ID"]).copy()

    if customer_data.empty:
        return pd.DataFrame({
            "Message": ["Customer ID data is unavailable."]
        })

    reference_date = customer_data["InvoiceDate"].max() + pd.Timedelta(days=1)

    rfm = (
        customer_data.groupby("Customer ID")
        .agg(
            Recency=("InvoiceDate",
                     lambda x: (reference_date - x.max()).days),
            Frequency=("Invoice", "nunique"),
            Monetary=("Revenue", "sum")
        )
        .reset_index()
    )

    # Rank-based scoring avoids qcut failures on small or tied datasets.
    rfm["R_Score"] = (
        5 - np.ceil(rfm["Recency"].rank(method="first", pct=True) * 4)
    ).clip(1, 4).astype(int)

    rfm["F_Score"] = (
        np.ceil(rfm["Frequency"].rank(method="first", pct=True) * 4)
    ).clip(1, 4).astype(int)

    rfm["M_Score"] = (
        np.ceil(rfm["Monetary"].rank(method="first", pct=True) * 4)
    ).clip(1, 4).astype(int)

    rfm["RFM_Total"] = (
        rfm["R_Score"] + rfm["F_Score"] + rfm["M_Score"]
    )

    rfm["Customer_Segment"] = np.select(
        [
            rfm["RFM_Total"] >= 10,
            rfm["RFM_Total"] >= 8,
            rfm["RFM_Total"] >= 6,
            rfm["RFM_Total"] >= 4
        ],
        [
            "Champions",
            "Loyal Customers",
            "Potential Loyalists",
            "At Risk"
        ],
        default="Lost Customers"
    )

    return (
        rfm.groupby("Customer_Segment")
        .agg(
            Customer_Count=("Customer ID", "count"),
            Average_Spending=("Monetary", "mean"),
            Total_Spending=("Monetary", "sum")
        )
        .reset_index()
        .sort_values("Customer_Count", ascending=False)
    )


def get_return_analysis(limit=10):
    sales = _uploaded_sales()

    if sales is None:
        return _original_returns(limit=limit)

    returns = st.session_state.get("active_upload_returns")

    if returns is None or returns.empty:
        return pd.DataFrame({
            "Message": ["No return transactions found."]
        })

    result = (
        returns.groupby("StockCode")
        .agg(
            Product_Name=("Description", "first"),
            Returned_Units=("Quantity", lambda x: abs(x.sum())),
            Return_Transactions=("Invoice", "nunique")
        )
        .reset_index()
        .sort_values("Returned_Units", ascending=False)
    )

    return result.head(limit)


# Refresh the tool registry so the router uses the new functions
DATA_TOOLS.update({
    "business_kpis": get_business_kpis,
    "top_products": get_top_products,
    "monthly_revenue": get_monthly_revenue,
    "country_performance": get_country_performance,
    "customer_segments": get_customer_segments,
    "return_analysis": get_return_analysis
})


def route_unified_question(question):

    client = get_gemini_client()

    routing_prompt = f"""
You are the question router for RetailMind AI.

Choose exactly one mode:

1. data:
Use this when the question asks for numerical analysis,
calculations, rankings, summaries or facts from the
uploaded historical retail dataset.

Available data tools:
- business_kpis: Overall business performance metrics.
- top_products: Products ranked by revenue.
- monthly_revenue: Monthly sales and revenue trends.
- country_performance: Country-wise sales performance.
- customer_segments: RFM customer segment statistics.
- return_analysis: Products with the highest returned units.

2. knowledge:
Use this when the question asks for retail concepts,
strategies, explanations, best practices or operational advice.

Return ONLY valid JSON in this format:
{{
  "mode": "data",
  "tool": "top_products",
  "arguments": {{"limit": 5}}
}}

For knowledge questions, return:
{{
  "mode": "knowledge",
  "tool": null,
  "arguments": {{}}
}}

Rules:
- Select only a listed tool.
- Do not invent tool names.
- Use a limit between 1 and 20.
- If the question is ambiguous and needs no dataset
  calculation, select knowledge.

User question: {question}
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=routing_prompt
    )

    raw = response.text.strip()

    # Extract JSON even if the model adds code fences
    match = re.search(r"\{.*\}", raw, re.DOTALL)

    if not match:
        raise ValueError("Gemini returned an invalid routing response.")

    decision = json.loads(match.group())

    mode = decision.get("mode")
    tool_name = decision.get("tool")
    arguments = decision.get("arguments") or {}

    if mode == "data":
        if tool_name not in DATA_TOOLS:
            raise ValueError("Gemini selected an unavailable data tool.")

        if tool_name in {
            "top_products",
            "country_performance",
            "return_analysis"
        }:
            limit = arguments.get("limit", 5)

            try:
                limit = int(limit)
            except (TypeError, ValueError):
                limit = 5

            arguments = {
                "limit": max(1, min(limit, 20))
            }
        else:
            arguments = {}

    elif mode == "knowledge":
        tool_name = None
        arguments = {}

    else:
        raise ValueError("Unknown question-routing mode.")

    return mode, tool_name, arguments


# Generate an answer from actual Python analytics results
def generate_data_answer(question, tool_name, result):

    client = get_gemini_client()

    if isinstance(result, pd.DataFrame):
        result = result.to_dict(orient="records")
    elif isinstance(result, pd.Series):
        result = result.to_dict()

    context = json.dumps(result, indent=2, default=str)

    prompt = f"""
You are RetailMind AI, a retail business intelligence assistant.

Answer the user's question using ONLY the supplied
Python analytics results.

Rules:
1. Do not invent numbers or business facts.
2. Preserve the units and currency.
3. Distinguish historical observations from predictions.
4. Do not claim profit, margins or inventory levels:
   those are not available in this dataset.
5. Explain important findings clearly.
6. If the results do not answer the question, say so.

Selected analytics tool: {tool_name}

Python results:
{context}

User question:
{question}

Provide a clear, useful business answer.
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text


# --------------------------------------------------
# 14. UNIFIED CHAT INTERFACE
# --------------------------------------------------

st.divider()

st.header("🤖 RetailMind AI Assistant")

st.write(
    "Ask business questions or get guidance about retail "
    "operations. RetailMind automatically selects the "
    "appropriate intelligence engine."
)

if "unified_messages" not in st.session_state:
    st.session_state.unified_messages = []


# Display conversation history
for message in st.session_state.unified_messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message.get("mode"):
            st.caption(
                f"Engine: {message['mode'].replace('_', ' ').title()}"
            )

        if message.get("source"):
            with st.expander("View knowledge sources"):
                for source in message["source"]:
                    st.write(f"📄 {source}")


# Accept a new question
question = st.chat_input(
    "Ask about sales, products, customers or retail strategies..."
)

if question:

    st.session_state.unified_messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        try:
            with st.spinner("RetailMind is analyzing your question..."):

                mode, tool_name, arguments = route_unified_question(
                    question
                )

                sources = []

                if mode == "data":

                    # Execute the selected Python analytics tool
                    result = DATA_TOOLS[tool_name](**arguments)

                    answer = generate_data_answer(
                        question,
                        tool_name,
                        result
                    )

                    engine_label = f"Python Analytics — {tool_name}"

                else:

                    # Retrieve relevant RAG documents
                    retrieved_docs = retrieve_documents(
                        question,
                        top_k=3
                    )

                    if not retrieved_docs:
                        answer = (
                            "I couldn't find relevant information "
                            "in the available retail knowledge base."
                        )
                    else:
                        answer = generate_rag_answer(
                            question,
                            retrieved_docs
                        )

                    sources = list(dict.fromkeys(
                        doc["source"] for doc in retrieved_docs
                    ))

                    engine_label = "RAG Knowledge Engine"

            st.markdown(answer)
            st.caption(f"Engine used: {engine_label}")

            if sources:
                with st.expander("View knowledge sources"):
                    for source in sources:
                        st.write(f"📄 {source}")

            st.session_state.unified_messages.append({
                "role": "assistant",
                "content": answer,
                "mode": engine_label,
                "source": sources
            })

        except Exception as error:
            st.error(f"RetailMind AI error: {error}")





# PHASE 5.1 - DATA UPLOAD

st.divider()
st.header("Upload Your Retail Dataset")
st.caption("Upload a CSV or Excel file to inspect and prepare your own retail data.")

uploaded_file = st.file_uploader(
    "Choose a retail dataset",
    type=["csv", "xlsx"],
    key="retail_dataset_uploader"
)

if uploaded_file is not None:

    try:
        # Read uploaded file
        if uploaded_file.name.lower().endswith(".csv"):
            uploaded_df = pd.read_csv(uploaded_file, encoding="utf-8-sig")
        else:
            uploaded_df = pd.read_excel(uploaded_file)

        # Clean column names
        uploaded_df.columns = [
            str(col).strip() for col in uploaded_df.columns
        ]

        # Match column names without case sensitivity
        column_lookup = {
            str(col).strip().lower(): col
            for col in uploaded_df.columns
        }

        required_columns = [
            "invoice",
            "stockcode",
            "quantity",
            "invoicedate",
            "price"
        ]

        missing_columns = [
            col for col in required_columns
            if col not in column_lookup
        ]

        if missing_columns:
            st.error(
                "This file is missing required columns: "
                + ", ".join(missing_columns)
            )
            st.info(
                "Required columns: Invoice, StockCode, Quantity, "
                "InvoiceDate, Price."
            )

        else:
            # Standardize required and optional column names
            rename_map = {
                column_lookup[col]: col
                for col in required_columns
            }

            optional_columns = [
                "description", "customer id", "country"
            ]

            for col in optional_columns:
                if col in column_lookup:
                    rename_map[column_lookup[col]] = {
                        "description": "Description",
                        "customer id": "Customer ID",
                        "country": "Country"
                    }[col]

            uploaded_df = uploaded_df.rename(columns=rename_map)

            # Add optional columns if absent
            for col in ["Description", "Customer ID", "Country"]:
                if col not in uploaded_df.columns:
                    uploaded_df[col] = pd.NA

            # Convert data types
            uploaded_df["Invoice"] = uploaded_df["Invoice"].astype(str)
            uploaded_df["Quantity"] = pd.to_numeric(
                uploaded_df["Quantity"], errors="coerce"
            )
            uploaded_df["Price"] = pd.to_numeric(
                uploaded_df["Price"], errors="coerce"
            )
            uploaded_df["InvoiceDate"] = pd.to_datetime(
                uploaded_df["InvoiceDate"], errors="coerce"
            )

            # Remove rows that cannot be analyzed
            uploaded_df = uploaded_df.dropna(
                subset=["Invoice", "StockCode", "Quantity",
                        "InvoiceDate", "Price"]
            ).copy()

            # Identify transaction types
            uploaded_df["Is_Cancelled"] = (
                uploaded_df["Invoice"].str.upper().str.startswith("C")
            )

            uploaded_df["Is_Return"] = (
                (uploaded_df["Quantity"] < 0)
                & (~uploaded_df["Is_Cancelled"])
            )

            uploaded_df["Revenue"] = (
                uploaded_df["Quantity"] * uploaded_df["Price"]
            )

            # Separate valid sales from returns and cancellations
            sales_df = uploaded_df[
                (~uploaded_df["Is_Cancelled"])
                & (~uploaded_df["Is_Return"])
                & (uploaded_df["Quantity"] > 0)
                & (uploaded_df["Price"] > 0)
            ].copy()

            returns_df = uploaded_df[
                uploaded_df["Is_Return"]
            ].copy()

            cancelled_df = uploaded_df[
                uploaded_df["Is_Cancelled"]
            ].copy()

            # Save uploaded data in Streamlit session state
            st.session_state["active_upload_data"] = uploaded_df
            st.session_state["active_upload_sales"] = sales_df
            st.session_state["active_upload_returns"] = returns_df
            st.session_state["active_upload_cancelled"] = cancelled_df
            st.session_state["active_upload_filename"] = uploaded_file.name

            st.success("Dataset uploaded and prepared successfully!")

            # Dataset summary
            st.subheader("Dataset Overview")

            c1, c2, c3, c4 = st.columns(4)

            c1.metric("Total Records", f"{len(uploaded_df):,}")
            c2.metric("Valid Sales", f"{len(sales_df):,}")
            c3.metric("Returns", f"{len(returns_df):,}")
            c4.metric("Cancelled", f"{len(cancelled_df):,}")

            st.subheader("Data Preview")
            st.dataframe(uploaded_df.head(10), use_container_width=True)

            st.caption(
                f"File: {uploaded_file.name} | "
                f"Columns: {len(uploaded_df.columns)}"
            )

            if sales_df.empty:
                st.warning(
                    "No valid sales transactions were found. "
                    "Check the Quantity, Price, and Invoice columns."
                )

    except Exception as e:
        st.error(f"Unable to process this file: {e}")

else:
    st.info(
        "No file uploaded. Your existing historical dashboard "
        "and analytics remain available."
    )




# PHASE 7 - DOWNLOADABLE REPORTS

import io
from datetime import date

st.divider()
st.header("Download Business Report")
st.caption(
    "Export your retail analytics into a multi-sheet Excel workbook."
)


def build_retailmind_excel_report():

    uploaded_sales = st.session_state.get("active_upload_sales")

    if uploaded_sales is not None:
        sales = uploaded_sales.copy()

        sales["Revenue"] = sales["Quantity"] * sales["Price"]

        kpis = get_business_kpis()

        products = (
            sales.groupby("StockCode")
            .agg(
                Product_Name=("Description", "first"),
                Units_Sold=("Quantity", "sum"),
                Total_Revenue=("Revenue", "sum"),
                Transaction_Count=("Invoice", "nunique")
            )
            .reset_index()
            .sort_values("Total_Revenue", ascending=False)
        )

        sales["Month"] = sales["InvoiceDate"].dt.to_period("M").astype(str)

        monthly = (
            sales.groupby("Month")
            .agg(
                Total_Revenue=("Revenue", "sum"),
                Units_Sold=("Quantity", "sum"),
                Total_Orders=("Invoice", "nunique")
            )
            .reset_index()
        )

        countries = (
            sales.groupby("Country")
            .agg(
                Total_Revenue=("Revenue", "sum"),
                Units_Sold=("Quantity", "sum"),
                Total_Orders=("Invoice", "nunique")
            )
            .reset_index()
            .sort_values("Total_Revenue", ascending=False)
        )

        segments = get_customer_segments()
        returns = st.session_state.get(
            "active_upload_returns", pd.DataFrame()
        )

        dataset_name = st.session_state.get(
            "active_upload_filename", "Uploaded dataset"
        )

    else:
        bundle = joblib.load(RETAIL_DATA_PATH)

        kpis = bundle["business_kpis"]
        products = bundle["product_analysis"]
        monthly = bundle["monthly_summary"]
        countries = bundle["country_summary"]
        returns = bundle["returns_data"]

        rfm = bundle["rfm"]
        segments = (
            rfm.groupby("Customer_Segment")
            .agg(
                Customer_Count=("Customer ID", "count"),
                Average_Spending=("Monetary", "mean"),
                Total_Spending=("Monetary", "sum")
            )
            .reset_index()
        )

        dataset_name = "Online Retail II historical dataset"

    if isinstance(kpis, dict):
        kpi_df = pd.DataFrame(
            list(kpis.items()),
            columns=["Metric", "Value"]
        )
    elif isinstance(kpis, pd.DataFrame):
        kpi_df = kpis.copy()
    else:
        kpi_df = pd.DataFrame({"Value": [str(kpis)]})

    report_buffer = io.BytesIO()

    with pd.ExcelWriter(report_buffer, engine="openpyxl") as writer:

        pd.DataFrame({
            "Report Information": [
                "RetailMind AI Business Report",
                f"Dataset: {dataset_name}",
                f"Generated on: {date.today().isoformat()}",
                "Figures are historical observations, not forecasts."
            ]
        }).to_excel(
            writer, sheet_name="Report Info", index=False
        )

        kpi_df.to_excel(
            writer, sheet_name="Business KPIs", index=False
        )

        products.to_excel(
            writer, sheet_name="Product Performance", index=False
        )

        monthly.to_excel(
            writer, sheet_name="Monthly Sales", index=False
        )

        countries.to_excel(
            writer, sheet_name="Country Performance", index=False
        )

        segments.to_excel(
            writer, sheet_name="Customer Segments", index=False
        )

        returns.to_excel(
            writer, sheet_name="Returns", index=False
        )

    report_buffer.seek(0)
    return report_buffer.getvalue()


if st.button("Generate Excel Business Report", type="primary"):

    try:
        excel_report = build_retailmind_excel_report()

        st.download_button(
            label="Download RetailMind AI Report (.xlsx)",
            data=excel_report,
            file_name=f"RetailMind_Business_Report_{date.today().isoformat()}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

        st.success("Your Excel business report is ready!")

    except Exception as e:
        st.error(f"Could not generate the report: {e}")