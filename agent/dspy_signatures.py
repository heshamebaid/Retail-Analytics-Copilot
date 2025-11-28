"""DSPy signatures and optimization for the retail analytics copilot.

This module defines DSPy signatures for routing, planning, NL→SQL generation,
and answer synthesis. It also provides optimization utilities for improving
NL→SQL generation performance.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence

import dspy


class RouterSignature(dspy.Signature):
    """Route question to rag/sql/hybrid branch. Output only: rag, sql, or hybrid.
    
    STRICT FORMAT RULES:
    - Output exactly one word: rag, sql, or hybrid
    - No explanations
    - No markdown
    - No additional text
    
    ROUTING RULES:
    - RAG (rag): Questions about policies, definitions, documentation, text-based info
      Examples: "What is the return policy?", "According to the product policy", "What does AOV mean?"
    - SQL (sql): Questions requiring database queries with NO document references
      Examples: "Top 3 products by revenue", "Total revenue in 1997", "List all orders"
    - HYBRID (hybrid): Questions requiring BOTH documents AND database queries
      Examples: "Revenue for Beverages during Summer Beverages 1997" (needs calendar + SQL),
                "Which category had highest quantity during Summer Beverages 1997" (needs calendar + SQL),
                "Total revenue from Beverages category during Summer Beverages 1997" (needs calendar + SQL)
    
    KEYWORDS FOR ROUTING:
    - RAG: "policy", "definition", "according to", "what is", "what does", "documentation"
    - SQL: "top N", "total", "list", "count", "sum", "average", "by revenue", "by quantity" (without document references)
    - HYBRID: "during [campaign name]", "as defined in", "per the KPI", "from [category] during [campaign]"
    """

    question = dspy.InputField(desc="User question needing an answer.")
    schema = dspy.InputField(
        desc="Short description of docs availability, SQL tables, and tools."
    )
    route = dspy.OutputField(desc="Output exactly one word: rag, sql, or hybrid. No explanations.")


class PlannerSignature(dspy.Signature):
    """Extract constraints like dates, KPIs, and entities. Output valid JSON only.
    
    STRICT FORMAT RULES:
    - Output MUST be valid JSON object
    - Keys: dates, categories, KPIs, entities
    - No markdown
    - No backticks
    - No explanations after JSON
    - Example: {"dates": "1997-06-01 to 1997-08-31", "categories": ["Beverages"], "KPIs": ["revenue"]}
    """

    question = dspy.InputField()
    docs = dspy.InputField(desc="Doc snippets retrieved so far.")
    format_hint = dspy.InputField()
    constraints = dspy.OutputField(
        desc="Valid JSON object with keys for dates, categories, KPIs. No markdown, no explanations."
    )


class NL2SQLSignature(dspy.Signature):
    """Generate a SQLite query. Output must be valid JSON with 'sql' field containing the query.
    
    STRICT FORMAT RULES:
    - Output MUST be valid JSON: {"sql": "SELECT ... FROM ..."}
    - SQL must be pure SQLite syntax (no YEAR() function - use strftime instead)
    - No backticks
    - No ```sql code blocks
    - No markdown
    - No additional text after JSON
    - No explanations
    - SQL must end with semicolon
    
    CRITICAL SQL RULES:
    - ALWAYS include discount: UnitPrice * Quantity * (1 - Discount) for revenue calculations
    - Use strftime('%Y', date) NOT YEAR(date) for year extraction
    - Join through "Order Details" table: Orders -> "Order Details" -> Products -> Categories
    - Use BETWEEN for date ranges: OrderDate BETWEEN '1997-12-01' AND '1997-12-31'
    
    AOV (Average Order Value) RULES:
    - Formula: SUM(revenue) / COUNT(DISTINCT OrderID)
    - NEVER group by CategoryName for marketing periods (Winter Classics, Summer Beverages)
    - Marketing periods are DATE RANGES only, NOT categories
    - NEVER join Categories table for AOV queries on marketing periods
    - NEVER filter by CategoryName = 'Winter Classics' or 'Summer Beverages' (these are NOT categories)
    - Use BETWEEN for date ranges: o.OrderDate BETWEEN '1997-12-01' AND '1997-12-31'
    - Do NOT use strftime('%Y', o.OrderDate) = '1997' for marketing periods (use BETWEEN instead)
    - Example AOV: {"sql": "SELECT ROUND(SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)) / COUNT(DISTINCT o.OrderID), 2) FROM \"Order Details\" od JOIN Orders o ON od.OrderID = o.OrderID WHERE o.OrderDate BETWEEN '1997-12-01' AND '1997-12-31';"}
    
    GROSS MARGIN RULES:
    - Formula: (Revenue - Cost) where Cost = 0.7 * Revenue, so Margin = Revenue * 0.3
    - Simplified formula: (UnitPrice * Quantity * (1-Discount)) * 0.3
    - Use 0.3 directly (NOT 0.7, NOT COALESCE, NOT CostOfGoodsPerItem, NOT any non-existent columns)
    - NEVER join Categories table for margin queries (only join Orders, Order Details, Customers)
    - NEVER join Products table for margin queries (not needed)
    - NO category filters (WHERE CategoryName IS NOT NULL is wrong)
    - NO references to non-existent columns like TotalRevenue, CostOfGoodsPerItem, CategorySales
    - Use regular JOIN, NOT LEFT JOIN for margin queries
    - Example margin: {"sql": "SELECT c.CompanyName AS customer, ROUND(SUM((od.UnitPrice * od.Quantity * (1 - od.Discount)) * 0.3), 2) AS margin FROM \"Order Details\" od JOIN Orders o ON od.OrderID = o.OrderID JOIN Customers c ON o.CustomerID = c.CustomerID WHERE strftime('%Y', o.OrderDate) = '1997' GROUP BY c.CustomerID ORDER BY margin DESC LIMIT 1;"}
    
    CATEGORY QUANTITY RULES:
    - For marketing periods (Summer Beverages, Winter Classics), use BETWEEN for date ranges
    - Use o.OrderDate BETWEEN '1997-06-01' AND '1997-08-31' NOT strftime('%Y', o.OrderDate) = '1997'
    - NEVER use subqueries or non-existent functions like CategorySales()
    - Example: {"sql": "SELECT c.CategoryName AS category, SUM(od.Quantity) AS quantity FROM \"Order Details\" od JOIN Orders o ON od.OrderID = o.OrderID JOIN Products p ON od.ProductID = p.ProductID JOIN Categories c ON p.CategoryID = c.CategoryID WHERE o.OrderDate BETWEEN '1997-06-01' AND '1997-08-31' GROUP BY c.CategoryName ORDER BY quantity DESC LIMIT 1;"}
    """

    question = dspy.InputField(desc="Natural language question about the database.")
    constraints = dspy.InputField(desc="Extracted constraints like dates, categories, KPIs.")
    schema = dspy.InputField(desc="SQLite schema summary with table and column names.")
    format_hint = dspy.InputField(desc="Expected output format (int, float, list, etc.).")
    sql = dspy.OutputField(desc="MUST output valid JSON: {\"sql\": \"SELECT ... FROM ...\"}. Only the SQL query, no markdown, no explanations, no extra text. ALWAYS include discount: *(1-Discount) for revenue. For marketing periods (Summer Beverages, Winter Classics), use BETWEEN for date ranges, NOT strftime. For margin queries, use 0.7 directly (NOT COALESCE), and NEVER join Categories table. NEVER use subqueries or non-existent functions.")


class SynthesizerSignature(dspy.Signature):
    """Produce final answer with citations.
    
    STRICT FORMAT RULES:
    - final_answer MUST match format_hint exactly (int, float, dict, list, etc.)
    - For float: output number, not string like "float(123.45)"
    - For dict: output valid JSON object
    - For list: output valid JSON array
    - No markdown
    - No backticks
    - No additional text
    - explanation should be <=2 sentences
    """

    question = dspy.InputField()
    format_hint = dspy.InputField()
    constraints = dspy.InputField()
    sql_rows = dspy.InputField()
    docs = dspy.InputField()
    citations = dspy.InputField()
    final_answer = dspy.OutputField(desc="Typed answer respecting format_hint.")
    explanation = dspy.OutputField(desc="<=2 sentence rationale.")


def make_router_program(lm: Optional[dspy.Module] = None) -> dspy.Module:
    """Create router program using Predict for reliable single-word output."""
    return dspy.Predict(RouterSignature, lm=lm)


def make_planner_program(lm: Optional[dspy.Module] = None) -> dspy.Module:
    """Create planner program using Predict for reliable JSON output."""
    return dspy.Predict(PlannerSignature, lm=lm)


def make_nl2sql_program(lm: Optional[dspy.Module] = None) -> dspy.Module:
    """Create NL→SQL program using Predict for reliable JSON output."""
    return dspy.Predict(NL2SQLSignature, lm=lm)


def make_synthesizer_program(lm: Optional[dspy.Module] = None) -> dspy.Module:
    """Create synthesizer program using Predict for reliable structured output."""
    return dspy.Predict(SynthesizerSignature, lm=lm)


def evaluate_program(
    program: dspy.Module,
    dataset: Sequence[dspy.Example],
    validator: Callable[[dspy.Module, dspy.Example], bool],
) -> float:
    """Evaluate a DSPy program on a dataset using a custom validator.
    
    Args:
        program: DSPy module to evaluate.
        dataset: Sequence of examples.
        validator: Function that returns True if program output is valid.
    
    Returns:
        Success rate (0.0 to 1.0).
    """
    if not dataset:
        return 0.0
    success = 0
    for example in dataset:
        try:
            success += 1 if validator(program, example) else 0
        except Exception:
            continue
    return success / len(dataset)


def optimize_nl2sql(
    program: dspy.Module,
    trainset: Sequence[dspy.Example],
    metric: Callable[[dspy.Example, dspy.Prediction], float],
    num_trials: int = 2,
) -> dspy.Module:
    """Optimize NL→SQL program using BootstrapFewShot for small datasets.
    
    For datasets < 50 examples, uses BootstrapFewShot directly to avoid
    MIPROv2's instruction generation step which frequently fails with Phi-3.5.
    For larger datasets, attempts MIPROv2 with BootstrapFewShot fallback.
    
    Args:
        program: Base NL→SQL DSPy module.
        trainset: Training examples.
        metric: Evaluation metric function.
        num_trials: Number of optimization trials (for MIPROv2).
    
    Returns:
        Optimized DSPy module.
    """
    trainset_list = list(trainset)
    
    if len(trainset_list) < 50:
        optimizer = dspy.BootstrapFewShot(
            metric=metric,
            max_bootstrapped_demos=min(1, len(trainset_list)),
            max_labeled_demos=min(2, len(trainset_list)),
        )
        return optimizer.compile(program, trainset=trainset_list)
    
    try:
        optimizer = dspy.MIPROv2(metric=metric, auto=None, num_candidates=num_trials)
        return optimizer.compile(
            student=program,
            trainset=trainset_list,
            valset=trainset_list,
            num_trials=num_trials,
            minibatch=False,
        )
    except Exception:
        optimizer = dspy.BootstrapFewShot(
            metric=metric,
            max_bootstrapped_demos=min(4, len(trainset_list)),
        )
        return optimizer.compile(program, trainset=trainset_list)


def load_nl2sql_training_data(data_path: str | Path) -> List[dspy.Example]:
    """Load NL→SQL training dataset from JSONL file.
    
    Expected format per line: {"question": "...", "sql": "...", "constraints": "...", "format_hint": "..."}
    If constraints/format_hint are missing, they are inferred heuristically from the question and SQL.
    
    Args:
        data_path: Path to JSONL file containing training examples.
    
    Returns:
        List of DSPy Example objects ready for optimization.
    """
    path = Path(data_path)
    if not path.exists():
        return []
    
    examples = []
    schema_summary = "Orders, \"Order Details\", Products, Categories, Customers"
    
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        data = json.loads(line)
        question = data.get("question", "")
        sql = data.get("sql", "").strip()
        
        if not question or not sql:
            continue
        
        constraints = data.get("constraints", "")
        if not constraints:
            constraints = "Northwind database query"
            if "1997" in question:
                constraints += ", year=1997"
            if "June" in question or "06" in question:
                constraints += ", month=June"
            if "December" in question or "12" in question:
                constraints += ", month=December"
        
        format_hint = data.get("format_hint", "")
        if not format_hint:
            format_hint = "float" if "SUM" in sql or "AVG" in sql else "list"
            if "LIMIT 1" in sql:
                format_hint = "object"
            if "COUNT" in sql:
                format_hint = "int"
        
        example = dspy.Example(
            question=question,
            constraints=constraints,
            format_hint=format_hint,
            schema=schema_summary,
            sql=sql,
        ).with_inputs("question", "constraints", "format_hint", "schema")
        
        examples.append(example)
    
    return examples


NL2SQL_FEWSHOT: List[dspy.Example] = [
    dspy.Example(
        question="What is the total revenue for Beverages in June 1997?",
        constraints="Orders between 1997-06-01 and 1997-06-30, category=Beverages",
        format_hint="float",
        schema="Orders, \"Order Details\", Products, Categories",
        sql="""
        SELECT SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)) AS revenue
        FROM "Order Details" od
        JOIN Orders o ON o.OrderID = od.OrderID
        JOIN Products p ON p.ProductID = od.ProductID
        JOIN Categories c ON c.CategoryID = p.CategoryID
        WHERE c.CategoryName = 'Beverages'
          AND o.OrderDate BETWEEN '1997-06-01' AND '1997-06-30';
        """,
    ).with_inputs("question", "constraints", "format_hint", "schema"),
    dspy.Example(
        question="Top 3 products by revenue all time",
        constraints="Order Details revenue metric",
        format_hint="list[{product, revenue}]",
        schema="\"Order Details\", Products",
        sql="""
        SELECT p.ProductName AS product,
               SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)) AS revenue
        FROM "Order Details" od
        JOIN Products p ON p.ProductID = od.ProductID
        GROUP BY p.ProductName
        ORDER BY revenue DESC
        LIMIT 3;
        """,
    ).with_inputs("question", "constraints", "format_hint", "schema"),
]
