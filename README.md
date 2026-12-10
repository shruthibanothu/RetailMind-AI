# RetailMind AI 🛍️
### LLM-Powered Retail Intelligence & Decision Support Platform

RetailMind AI is an intelligent retail analytics and decision-support platform that combines traditional data analytics, Large Language Models (LLMs), and Retrieval-Augmented Generation (RAG) to help retailers understand business performance and make data-driven decisions.

The platform transforms retail transaction data into meaningful business insights through interactive dashboards, automated analytics, and a conversational AI assistant.

---

## 🎯 Problem Statement

Retail businesses generate large amounts of transaction data, but extracting meaningful insights from this data often requires technical knowledge and time-consuming manual analysis.

RetailMind AI addresses this challenge by providing a unified platform where users can:
- Monitor key retail business performance indicators.
- Identify top-performing products and countries.
- Understand customer purchasing patterns.
- Analyze sales trends and product returns.
- Ask business-related questions using natural language.
- Receive recommendations based on retail knowledge and available business data.

## ✨ Key Features

### 1. Interactive Retail Dashboard
- Revenue and order performance KPIs.
- Customer and product statistics.
- Monthly revenue trends.
- Top-performing product analysis.
- Country-wise sales performance.
- Customer segmentation visualization.
- Product return analysis.

### 2. AI-Powered Conversational Assistant
Interact with retail business data using natural language.

Examples:
- Which customer segment has the most customers?
- Show me the five products with the highest revenue.
- Which countries contribute the most sales?
- How can a retailer improve customer retention?

The assistant routes questions to the appropriate analytics or knowledge-retrieval component.

### 3. Retrieval-Augmented Generation (RAG)
- Retrieves relevant information from a collection of retail knowledge documents.
- Uses Sentence Transformers to generate text embeddings.
- Uses FAISS for efficient similarity-based document retrieval.
- Provides relevant retail guidance through the Gemini API.

### 4. Dynamic Retail Data Analysis
- Supports uploading compatible retail transaction datasets in CSV and Excel formats.
- Validates required columns.
- Processes sales, returns, and cancellations.
- Updates supported analytics using uploaded data.

**Required transaction columns:**
`Invoice`, `StockCode`, `Quantity`, `InvoiceDate`, `Price`

Optional columns include `Description`, `Customer ID`, and `Country`.

### 5. Interactive Filters
- Filter data by date range.
- Select countries.
- Search for products.
- Explore filtered business KPIs and visualizations.

### 6. Excel Report Generation
Generate downloadable Excel reports containing:
- Business KPIs
- Product performance
- Monthly sales
- Country performance
- Customer segments
- Returns analysis

---

## 🏗️ System Architecture

```text
                 USER
                   |
                   v
          STREAMLIT INTERFACE
                   |
          +--------+--------+
          |                 |
          v                 v
    RETAIL ANALYTICS     AI ASSISTANT
          |                 |
          v           QUESTION ROUTER
    PANDAS / NUMPY          |
          |          +------+------+
          v          |             |
    BUSINESS KPIs     v             v
    SALES ANALYSIS  DATA TOOLS   RAG ENGINE
    CUSTOMER RFM       |             |
    RETURNS            |        FAISS INDEX
                       |             |
                       |        RETAIL KNOWLEDGE
                       |             |
                       +------+------+
                              |
                              v
                        GEMINI API
                              |
                              v
                       AI-GENERATED
                         RESPONSE
```

---

## 🧰 Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| User Interface | Streamlit |
| Data Processing | Pandas, NumPy |
| Data Visualization | Plotly |
| Large Language Model | Google Gemini API |
| Embedding Model | Sentence Transformers |
| Vector Search | FAISS |
| Report Generation
