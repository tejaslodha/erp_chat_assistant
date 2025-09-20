import os
import re
import sys
import argparse
import sqlite3
from pathlib import Path
from typing import List, Tuple, Optional

import pandas as pd
import matplotlib.pyplot as plt
from dotenv import load_dotenv

# Gemini SDK
try:
    import google.generativeai as genai
except Exception as e:  # pragma: no cover
    genai = None
    _GENAI_IMPORT_ERROR = e
else:
    _GENAI_IMPORT_ERROR = None


# ---------- Paths and constants ----------
BASE = Path(__file__).resolve().parents[1]
DB_PATH = BASE / "db" / "erp_demo.db"
DEFAULT_CHART_PATH = BASE / "chart.png"
DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")

TABLE_NAME = "sales_orders"


# ---------- Utilities ----------
def ensure_api_key() -> str:
    load_dotenv()
    # Accept either GOOGLE_API_KEY (preferred) or GEMINI_API_KEY
    api_key = (
        os.getenv("GOOGLE_API_KEY")
        or os.getenv("GEMINI_API_KEY")
        or ""
    )
    api_key = api_key.strip().strip('"\'')
    if not api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY is not set. Put your key in a .env file like:\nGOOGLE_API_KEY=your_key_here"
        )
    return api_key


def init_gemini(model_name: str = DEFAULT_MODEL):
    if genai is None:
        raise RuntimeError(
            f"google-generative-ai is not installed or failed to import: {_GENAI_IMPORT_ERROR}"
        )
    api_key = ensure_api_key()
    genai.configure(api_key=api_key)
    return genai.GenerativeModel(model_name=model_name)


def get_table_columns(db_path: Path, table: str) -> List[str]:
    if not db_path.exists():
        raise FileNotFoundError(f"SQLite DB not found at {db_path}")
    with sqlite3.connect(db_path) as conn:
        cur = conn.cursor()
        cur.execute(f'PRAGMA table_info("{table}")')
        info = cur.fetchall()
        if not info:
            raise RuntimeError(f"Table not found or empty schema: {table}")
        # PRAGMA table_info returns rows: cid, name, type, notnull, dflt_value, pk
        cols = [row[1] for row in info]
    return cols


def strip_code_fences(text: str) -> str:
    """Remove ```sql ...``` or ``` ...``` fences if present."""
    if text is None:
        return ""
    text = text.strip()
    # Remove triple-fenced blocks
    triple_fence = re.compile(r"^```[\w-]*\s*([\s\S]*?)\s*```$", re.MULTILINE)
    m = triple_fence.match(text)
    if m:
        return m.group(1).strip()
    # Remove inline fences if any
    return text.strip("`").strip()


def is_select_only(sql: str) -> bool:
    """Very lightweight check to ensure only a single SELECT statement is present."""
    s = sql.strip().strip(";").lower()
    if not s.startswith("select"):
        return False
    # Disallow obvious DDL/DML keywords for safety
    forbidden = [" insert ", " update ", " delete ", " drop ", " alter ", " create ", " attach ", " detach "]
    return not any(k in f" {s} " for k in forbidden)


def ensure_limit(sql: str, default_limit: int = 100) -> str:
    """Append a LIMIT if none present. Keeps trailing semicolon consistent."""
    s = sql.strip()
    if re.search(r"\blimit\s+\d+\b", s, flags=re.IGNORECASE):
        return s
    # If ends with semicolon, inject before it
    if s.endswith(";"):
        s = s[:-1]
    return f"{s} LIMIT {default_limit};"


def fetch_preview(df: pd.DataFrame, n: int = 5) -> str:
    if df.empty:
        return "(no rows)"
    # Keep manageable width for console
    with pd.option_context("display.max_columns", 20, "display.width", 120):
        return df.head(n).to_string(index=False)


def pick_plot_columns(df: pd.DataFrame) -> Optional[Tuple[str, str, str]]:
    """
    Heuristics:
    - If exactly 2 columns and one numeric: (x=categorical/date, y=numeric, kind='bar' or 'line')
    - Else: pick first non-numeric as x and first numeric as y.
    - If x looks like a date column, use kind='line', else 'bar'.
    Returns (x, y, kind) or None if not plottable.
    """
    if df.empty or df.shape[1] < 2:
        return None

    # Identify numeric columns
    numerics = df.select_dtypes(include=["number"]).columns.tolist()
    if not numerics:
        # Try to coerce second column to numeric (common pattern: aggregated value returned as object)
        for c in df.columns:
            try:
                coerced = pd.to_numeric(df[c])
                # If this conversion doesn't create all-NaN, accept it
                if not coerced.isna().all():
                    df[c] = coerced
            except Exception:
                pass
        numerics = df.select_dtypes(include=["number"]).columns.tolist()

    if len(df.columns) == 2 and len(numerics) == 1:
        y = numerics[0]
        x = [c for c in df.columns if c != y][0]
    else:
        # Choose first categorical (non-numeric) as x and first numeric as y
        x = None
        for c in df.columns:
            if c not in numerics:
                x = c
                break
        y = numerics[0] if numerics else None
        if x is None or y is None:
            return None

    # Decide kind based on date-like x
    kind = "bar"
    try:
        # Try lightweight datetime inference on x column if string-like
        if df[x].dtype == object or "date" in x.lower():
            xd = pd.to_datetime(df[x], errors="coerce", infer_datetime_format=True)
            if xd.notna().sum() > max(2, len(df) // 3):
                kind = "line"
                df[x] = xd
    except Exception:
        pass

    return (x, y, kind)


# ---------- Local fallback NL→SQL (rule-based) ----------
_METRIC_KEYWORDS = {
    "sales": "Sales",
    "revenue": "Sales",
    "profit": "Profit",
    "quantity": "Quantity",
    "discount": "Discount",
}

_GROUP_KEYWORDS = {
    "sub category": "Sub Category",
    "subcategory": "Sub Category",
    "category": "Category",
    "region": "Region",
    "state": "State",
    "city": "City",
    "segment": "Segment",
    "product name": "Product Name",
    "product": "Product Name",
    "customer": "Customer Name",
}


def _rb_quote(col: str) -> str:
    return f'"{col}"'


def _rb_parse_top_n(text: str):
    t = text.lower()
    order = None
    n = None
    m = re.search(r"(top|highest)\s+(\d+)", t)
    if m:
        order = "DESC"
        n = int(m.group(2))
    m = re.search(r"(bottom|lowest)\s+(\d+)", t)
    if m:
        order = "ASC"
        n = int(m.group(2))
    return order, n


def _rb_detect_metric(text: str) -> str:
    t = text.lower()
    for k, col in _METRIC_KEYWORDS.items():
        if k in t:
            return col
    return "Sales"


def _rb_detect_group(text: str):
    t = text.lower()
    for k, col in sorted(_GROUP_KEYWORDS.items(), key=lambda x: -len(x[0])):
        if k in t:
            return col
    return None


def local_build_sql(question: str) -> str:
    metric = _rb_detect_metric(question)
    group = _rb_detect_group(question)
    order, n = _rb_parse_top_n(question)
    agg = f"SUM({_rb_quote(metric)}) AS value"
    if group:
        sql = (
            f"SELECT {_rb_quote(group)} AS group_key, {agg} FROM {TABLE_NAME}"
            f" GROUP BY {_rb_quote(group)}"
            f" ORDER BY value {order or 'DESC'}"
            f"{f' LIMIT {n}' if n else ''}"
        )
    else:
        sql = f"SELECT {agg} FROM {TABLE_NAME}"
    return ensure_limit(sql)


# ---------- Agents ----------
def query_agent(question: str, db_path: Path = DB_PATH, table: str = TABLE_NAME) -> str:
    """
    English → SQL using Gemini, targeted to this exact SQLite schema (introspected).
    Always returns a single SELECT statement, with properly quoted identifiers.
    """
    cols = get_table_columns(db_path, table)
    quoted_cols = [f'"{c}"' for c in cols]
    schema_hint = ", ".join(quoted_cols)

    # Few-shot examples tailored to SQLite + quoted identifiers
    examples = """
Q: top 5 categories by sales
SQL:
SELECT "Category", SUM("Sales") AS "Total Sales"
FROM "sales_orders"
GROUP BY "Category"
ORDER BY "Total Sales" DESC
LIMIT 5;

Q: which region has the lowest profit
SQL:
SELECT "Region", SUM("Profit") AS "Total Profit"
FROM "sales_orders"
GROUP BY "Region"
ORDER BY "Total Profit" ASC
LIMIT 1;

Q: average sales by customer
SQL:
SELECT "Customer Name", AVG("Sales") AS "Average Sales"
FROM "sales_orders"
GROUP BY "Customer Name"
ORDER BY "Average Sales" DESC
LIMIT 50;

Q: top 10 products by discount
SQL:
SELECT "Product Name", AVG("Discount") AS "Average Discount"
FROM "sales_orders"
GROUP BY "Product Name"
ORDER BY "Average Discount" DESC
LIMIT 10;
""".strip()

    # Note about dates: Superstore often stores dates as text like MM/DD/YYYY
    # For year extraction, this is a safe SQLite approach:
    # CAST(SUBSTR("Order Date", -4) AS INTEGER) AS "Year"
    prompt = f"""
You are an expert SQL agent. Convert the natural language question into a SINGLE SQLite SELECT query for the table "{table}".
Rules:
- Use SQLite dialect.
- Only one SELECT statement. No CTEs if not needed, no DDL/DML (no INSERT/UPDATE/DELETE/CREATE).
- ALWAYS double-quote every identifier (table and column names), e.g., "Customer Name".
- Table name is "{table}" with columns: {schema_hint}.
- If the request implies an aggregation (sum, average, count), use GROUP BY on the appropriate dimension(s).
- For "top N" or "bottom N" style queries, ORDER BY the metric and use LIMIT N.
- Prefer aliases for computed metrics (e.g., AS "Total Sales", AS "Average Sales").
- If ordering by a metric, include an ORDER BY with DESC for "top" and ASC for "lowest".
- If dates are involved, note that "Order Date" and "Ship Date" may be stored as text (e.g., MM/DD/YYYY). For year grouping, you can use CAST(SUBSTR("Order Date", -4) AS INTEGER) AS "Year".

Output ONLY the SQL. Do not include explanations.

{examples}

User question: {question}
SQL:
""".strip()

    model = init_gemini()
    resp = model.generate_content(prompt)
    text = getattr(resp, "text", "") or ""
    sql = strip_code_fences(text)

    # Basic guards
    if not is_select_only(sql):
        raise ValueError(
            f"Model did not return a single SELECT statement.\nRaw output:\n{text}"
        )

    # Ensure a LIMIT to keep results manageable
    sql = ensure_limit(sql, default_limit=100)
    return sql


def data_agent(sql: str, db_path: Path = DB_PATH) -> Tuple[List[str], List[tuple]]:
    """Execute SQL on SQLite and return (columns, first rows)."""
    with sqlite3.connect(db_path) as conn:
        cur = conn.cursor()
        cur.execute(sql)
        # Fetch up to 100 rows for preview and plotting
        rows = cur.fetchmany(100)
        cols = [d[0] for d in cur.description]
    return cols, rows


def analysis_agent(question: str, cols: List[str], rows: List[tuple], model_name: Optional[str] = None) -> str:
    """Summarize the result in 2-3 sentences using Gemini. Falls back to a simple local summary if Gemini is unavailable."""
    df = pd.DataFrame(rows, columns=cols)
    preview = fetch_preview(df, n=5)

    prompt = f"""
You are a data analyst. Based on the user's question and the first few rows of the SQL result, write a concise 2-3 sentence summary with insights.
- Mention key patterns (e.g., top/bottom items, notable averages or totals).
- If data is only a sample (first few rows), note that the insight is based on a preview.
- Keep it factual and avoid speculation.

Question:
{question}

Result (preview):
{preview}
""".strip()
    try:
        model = init_gemini(model_name=(model_name or DEFAULT_MODEL))
        resp = model.generate_content(prompt)
        return (getattr(resp, "text", "") or "").strip()
    except Exception:
        # Local lightweight fallback
        if df.empty or not cols:
            return "No rows returned; unable to compute insights."
        numerics = df.select_dtypes(include=["number"]).columns.tolist()
        if numerics:
            y = numerics[0]
            x_candidates = [c for c in df.columns if c != y]
            x = x_candidates[0] if x_candidates else y
            top = df.sort_values(y, ascending=False).head(3)
            total = df[y].sum()
            return (
                f"Local summary (LLM unavailable): Preview shows top values of '{y}' by '{x}'. "
                f"Top entries: {top[[x, y]].to_dict(orient='records')}. Total {y}: {total:.2f}."
            )
        else:
            return "Local summary (LLM unavailable): Result has no numeric columns to summarize."


def visualization_agent(
    cols: List[str],
    rows: List[tuple],
    chart_file: Path = DEFAULT_CHART_PATH,
) -> Optional[str]:
    """
    Save a bar or line chart to chart.png where possible.
    Returns the path as a string, or None if a chart couldn't be generated.
    """
    if not rows or not cols:
        return None

    df = pd.DataFrame(rows, columns=cols).copy()

    # If too many categories, keep top 20 by first numeric column (if present)
    plot_choice = pick_plot_columns(df)
    if plot_choice is None:
        return None

    x, y, kind = plot_choice

    # Handle many categories
    if kind == "bar" and y in df.columns:
        try:
            # Aggregate in case of duplicates in x
            grouped = df.groupby(x, dropna=False, as_index=False)[y].sum()
            # Keep top 20 by value
            grouped = grouped.sort_values(y, ascending=False).head(20)
            df_plot = grouped
        except Exception:
            df_plot = df
    else:
        df_plot = df

    try:
        plt.figure(figsize=(9, 5))
        if kind == "line":
            df_plot = df_plot.sort_values(x)
            plt.plot(df_plot[x], df_plot[y], marker="o")
        else:
            # For bar charts, rotate labels if too long
            plt.bar(df_plot[x].astype(str), df_plot[y])
            plt.xticks(rotation=45, ha="right")

        plt.xlabel(str(x))
        plt.ylabel(str(y))
        plt.title(f"{y} by {x}" if kind == "bar" else f"{y} over {x}")
        plt.tight_layout()
        chart_file = Path(chart_file)
        plt.savefig(chart_file, dpi=150)
        plt.close()
        return str(chart_file)
    except Exception:
        plt.close()
        return None


# ---------- Orchestration (Main flow) ----------
def main():
    parser = argparse.ArgumentParser(
        description="ERP Multi-Agent Copilot: NL → SQL → Data → Insights → Chart"
    )
    parser.add_argument(
        "-q", "--question", help="Run a single question in non-interactive mode"
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Gemini model to use (default from GEMINI_MODEL or {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--chart",
        default=str(DEFAULT_CHART_PATH),
        help=f"Path to save chart (default: {DEFAULT_CHART_PATH})",
    )
    args = parser.parse_args()

    print("ERP Multi-Agent Copilot")
    print("Ask a question about sales data (type 'exit' to quit).")
    print("Examples:")
    print('- top 5 categories by sales')
    print('- which region has the lowest profit')
    print('- average sales by customer')
    print('- top 10 products by discount')

    # Quick existence check
    if not DB_PATH.exists():
        print(f"Database not found: {DB_PATH}")
        print("Please run your DB loader first to create the SQLite file.")
        return

    # Allow model override via CLI
    def _query_agent_with_model(q: str) -> str:
        # temporarily override init_gemini default by passing model name through
        nonlocal_init = init_gemini
        def init_with_override(model_name: str = args.model):
            return nonlocal_init(model_name=model_name)
        # Monkey-patch locally via closure
        model = init_with_override()
        # Reuse the existing prompt construction but with custom model
        # We will call the same logic as query_agent, but swap model inside
        cols = get_table_columns(DB_PATH, TABLE_NAME)
        quoted_cols = [f'"{c}"' for c in cols]
        schema_hint = ", ".join(quoted_cols)

        examples = """
Q: top 5 categories by sales
SQL:
SELECT "Category", SUM("Sales") AS "Total Sales"
FROM "sales_orders"
GROUP BY "Category"
ORDER BY "Total Sales" DESC
LIMIT 5;

Q: which region has the lowest profit
SQL:
SELECT "Region", SUM("Profit") AS "Total Profit"
FROM "sales_orders"
GROUP BY "Region"
ORDER BY "Total Profit" ASC
LIMIT 1;

Q: average sales by customer
SQL:
SELECT "Customer Name", AVG("Sales") AS "Average Sales"
FROM "sales_orders"
GROUP BY "Customer Name"
ORDER BY "Average Sales" DESC
LIMIT 50;

Q: top 10 products by discount
SQL:
SELECT "Product Name", AVG("Discount") AS "Average Discount"
FROM "sales_orders"
GROUP BY "Product Name"
ORDER BY "Average Discount" DESC
LIMIT 10;
""".strip()

        prompt = f"""
You are an expert SQL agent. Convert the natural language question into a SINGLE SQLite SELECT query for the table "{TABLE_NAME}".
Rules:
- Use SQLite dialect.
- Only one SELECT statement. No CTEs if not needed, no DDL/DML (no INSERT/UPDATE/DELETE/CREATE).
- ALWAYS double-quote every identifier (table and column names), e.g., "Customer Name".
- Table name is "{TABLE_NAME}" with columns: {schema_hint}.
- If the request implies an aggregation (sum, average, count), use GROUP BY on the appropriate dimension(s).
- For "top N" or "bottom N" style queries, ORDER BY the metric and use LIMIT N.
- Prefer aliases for computed metrics (e.g., AS "Total Sales", AS "Average Sales").
- If ordering by a metric, include an ORDER BY with DESC for "top" and ASC for "lowest".
- If dates are involved, note that "Order Date" and "Ship Date" may be stored as text (e.g., MM/DD/YYYY). For year grouping, you can use CAST(SUBSTR("Order Date", -4) AS INTEGER) AS "Year".

Output ONLY the SQL. Do not include explanations.

{examples}

User question: {q}
SQL:
""".strip()

        try:
            model = init_with_override()
            resp = model.generate_content(prompt)
            text = getattr(resp, "text", "") or ""
            sql = strip_code_fences(text)
            if not is_select_only(sql):
                raise ValueError(
                    f"Model did not return a single SELECT statement.\nRaw output:\n{text}"
                )
            return ensure_limit(sql, default_limit=100)
        except Exception as e:
            print(f"Gemini unavailable or failed ({e}). Falling back to local SQL builder.")
            return local_build_sql(q)

    def run_once(question: str):
        print("\nGenerating SQL query...")
        sql = _query_agent_with_model(question)
        print("SQL Query:")
        print(sql)

        print("\nQuerying database...")
        cols, rows = data_agent(sql)
        df = pd.DataFrame(rows, columns=cols)
        print("First 5 rows:")
        print(fetch_preview(df, n=5))

        print("\nGenerating analysis...")
        insight = analysis_agent(question, cols, rows, model_name=args.model)
        print("Insight:")
        print(insight)

        print("\nGenerating chart...")
        chart_path = visualization_agent(cols, rows, chart_file=Path(args.chart))
        if chart_path:
            print(f"Chart saved as: {chart_path}")
        else:
            print("No chart generated for this result shape.")

    # Non-interactive single run if question provided
    if args.question:
        try:
            run_once(args.question)
        except Exception as e:
            print(f"Error: {e}")
        return

    # If stdin is not a TTY (e.g., running via `conda run`), avoid EOF and instruct usage
    if not sys.stdin.isatty():
        print("\nDetected non-interactive environment. Use the --question flag, e.g.:")
        print("  python src/multi_agent_erp.py --question \"top 5 categories by sales\"")
        return

    while True:
        try:
            question = input("\nYour question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        try:
            run_once(question)
        except Exception as e:
            print(f"Error: {e}")

        print("-" * 60)


if __name__ == "__main__":
    main()