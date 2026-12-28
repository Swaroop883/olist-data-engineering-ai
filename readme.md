# Olist Data Engineering & AI Analytics Platform

An end-to-end data engineering and AI analytics platform built on the **Brazilian E-Commerce Public Dataset by Olist**. It combines a cloud-based ELT pipeline, a dimensional data warehouse, OLAP analytics, and a conversational AI copilot for exploring business metrics and customer feedback.

## Architecture

<p align="center">
  <img src="architecture.png" alt="End-to-end Olist platform architecture showing user input and routing, Airflow and dbt pipelines, AWS S3, MotherDuck, ChromaDB, Groq services, and dashboard outputs" width="100%" />
</p>

The architecture connects the data engineering pipeline with two complementary analytics paths: structured SQL analytics over the warehouse and semantic retrieval over enriched customer reviews. A query router directs user questions to the appropriate path, while the unified interface presents grounded answers, query results, and visualizations.

## Dataset

The platform uses the **Brazilian E-Commerce Public Dataset by Olist**, covering orders placed between 2016 and 2018. The dataset is provided as nine relational CSV tables and includes:

- **99,441** orders
- **112,650** order items
- **99,224** customer reviews
- Customer, seller, product, payment, delivery, geolocation, and category information

These related tables are integrated into a warehouse model to support analysis across sales, customers, products, sellers, payments, delivery performance, and customer sentiment.

## Overview

The platform brings together three parts of an analytics workflow:

- **Data engineering:** ingest raw Olist data, orchestrate processing, and transform it into tested analytical models.
- **Business intelligence:** explore warehouse data through dimensional models, OLAP operations, and interactive dashboards.
- **Conversational AI:** ask natural-language questions about business metrics and customer reviews through a connected AI copilot.

The copilot supports structured questions, review-focused questions, and hybrid questions that require both quantitative results and customer feedback.

## How the System Works

### 1. Data ingestion and orchestration

- The nine Olist CSV tables are stored in an **AWS S3** raw-data zone.
- **Apache Airflow** orchestrates the scheduled pipeline defined in `airflow/dags/olist_pipeline.py`.
- Raw data is loaded into **MotherDuck / DuckDB** for downstream transformation and analysis.

### 2. Warehouse transformation

**dbt Core** transforms the raw tables through three layers:

| Layer | Purpose |
| --- | --- |
| **Staging** | Standardizes source columns, data types, and raw records. |
| **Core** | Builds reusable business-level models across orders, items, payments, reviews, and related entities. |
| **Marts / Gold** | Publishes analytics-ready fact tables, dimensions, and business marts. |

The warehouse includes nine staging models, six core models, nine analytical marts, and a dimensional model with four fact tables and seven dimensions. dbt tests and custom SQL assertions help validate data quality.

### 3. AI review enrichment and retrieval

- **Groq** enriches customer reviews with generated attributes such as sentiment, topic, summary, and issue category.
- A multilingual **Sentence Transformers** model generates embeddings for enriched review content.
- **ChromaDB** stores the vectors and associated review metadata.
- The opinion-aware RAG pipeline expands the user's query, retrieves relevant review chunks, reranks the evidence, and generates an answer grounded in the retrieved reviews.

### 4. Connected AI copilot

The query router selects the workflow based on the user's question:

- **Opinion-aware RAG:** retrieves relevant customer reviews from ChromaDB and returns evidence-based insights.
- **Agentic Text-to-SQL:** generates SQL for the MotherDuck warehouse, validates it with SQLGlot, and executes permitted read-only queries.
- **Hybrid Q&A:** combines SQL results and review evidence when a question needs both business metrics and customer context.

The Text-to-SQL path applies safeguards including SELECT-only validation, table allowlisting, and query limits before execution. Results can be returned as tables and interactive visualizations.

### 5. Dashboard and output

The **Streamlit** interface brings together the BI dashboard, OLAP Cube controls, natural-language copilot, RAG review assistant, and Text-to-SQL experience. A standalone web interface is also available through the lightweight server in `web_ui/`.

## Main Capabilities

- Scheduled data ingestion and ELT orchestration with Apache Airflow.
- Layered dbt transformations with staging, core, marts, and data-quality tests.
- Dimensional warehouse modelling with four fact tables and seven dimensions.
- OLAP analysis using `GROUP BY CUBE` and `GROUPING_ID`, supporting slice, dice, roll-up, and drill-down operations.
- LLM-assisted customer-review enrichment and multilingual semantic search.
- Multi-stage, opinion-aware RAG with retrieved review evidence.
- Guarded agentic Text-to-SQL with SQLGlot validation and automated query correction.
- Hybrid SQL + RAG question answering.
- Interactive BI dashboards, tables, and Plotly visualizations.
- Evaluation suites for OLAP performance, RAG quality, and Text-to-SQL accuracy and safety.

## Tech Stack

| Layer | Technologies |
| --- | --- |
| **Ingestion & orchestration** | AWS S3, Boto3, Apache Airflow |
| **Warehouse & query engine** | MotherDuck, DuckDB |
| **Transformation & testing** | dbt Core, dbt-duckdb, SQL assertions |
| **AI & LLM services** | Groq Cloud API |
| **Embeddings & vector search** | Sentence Transformers, ChromaDB |
| **SQL validation** | SQLGlot |
| **Application & interface** | Python, Streamlit, lightweight HTTP server |
| **Analytics & visualization** | Pandas, Plotly |

## Getting Started

### 1. Clone and install

```bash
git clone [https://github.com/Swaroop883/olist-data-engineering-ai.git](https://github.com/Swaroop883/olist-data-engineering-ai.git)
cd olist-data-engineering-ai

python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Configure environment variables

Create a `.env` file in the project root:

```ini
MOTHERDUCK_TOKEN=your_motherduck_token
GROQ_API_KEY=your_groq_api_key

AWS_ACCESS_KEY_ID=your_aws_access_key
AWS_SECRET_ACCESS_KEY=your_aws_secret_key
AWS_DEFAULT_REGION=your_aws_region
OLIST_S3_BUCKET=your_s3_bucket

# Optional: local directory containing the nine Olist CSV files
OLIST_DATASET_DIR=/path/to/olist/csv/files
```

Optional model and pipeline settings can also be configured:

```ini
GROQ_ENRICH_MODEL=your_enrichment_model
GROQ_RAG_MODEL=your_rag_model
TEXT_TO_SQL_MODEL=your_text_to_sql_model
AIRFLOW_ENRICH_BATCH_SIZE=your_batch_size
```

Keep `.env` out of version control. Never commit API keys, access keys, or tokens.

### 3. Launch the platform

Start the unified Streamlit application:

```bash
streamlit run app.py
```

The application will be available at `http://localhost:8501` by default.

To start the standalone LAN server instead:

```bash
bash run_lan_server.sh
```

## Repository Layout

```text
.
├── ai/                 # AI copilot, RAG, Text-to-SQL, enrichment and BI modules
├── airflow/dags/       # Scheduled Airflow pipeline
├── analysis/           # OLAP, RAG and Text-to-SQL evaluation suites
├── dbt/                # Staging, core, marts, dimensions, facts and tests
├── docs/               # Final project report and documentation
├── ingestion/          # Olist CSV ingestion to AWS S3
├── motherduck/         # Raw data loading and warehouse verification
├── tests/              # End-to-end tests
├── web_ui/             # Standalone web interface and HTTP server
├── app.py              # Main Streamlit application
├── architecture.png    # System architecture diagram
├── requirements.txt    # Python dependencies
└── run_lan_server.sh   # LAN launch script
```

## Verified Benchmarks

The project includes evaluation suites for the OLAP warehouse, opinion-aware RAG, and agentic Text-to-SQL workflows.

| Subsystem | Benchmark | Reported results |
| --- | --- | --- |
| **OLAP Warehouse** | TPC-H / SSB (`Q1.1–Q4.1`) | 19.97 ms geomean latency · 394.0 QPS peak (`Q1.1`) · 0.0% fan-trap error · 100.0% aggregation accuracy |
| **Opinion-Aware RAG** | RAGAS (5-query evaluation) | 0.9045 mean composite score · 1.00 faithfulness · 1.00 context recall@K · 0.873 context precision@K · 0.8667 MRR |
| **Agentic Text-to-SQL** | BIRD-SQL, Spider and 6 adversarial attacks | 100.0% execution accuracy · 1.00 Spider AST F1 · 1.1597 mean VES (1.89× peak speedup) · 100.0% adversarial block rate |

Benchmark results are evaluation snapshots and may vary with the execution environment, model configuration, and dataset state. The evaluation scripts are available in `analysis/` and `ai/`.
