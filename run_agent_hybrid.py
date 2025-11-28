"""Retail Analytics Copilot - Main CLI entrypoint.

This module provides the command-line interface for running the hybrid RAG-SQL agent.
It handles DSPy optimization, graph initialization, and batch processing of questions.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import click
import dspy
from rich.console import Console
from rich.table import Table
import warnings

warnings.filterwarnings("ignore", message="Field name .* shadows an attribute")
warnings.filterwarnings("ignore", message=".*Adapter.*failed to parse")

from agent.dspy_signatures import (
    load_nl2sql_training_data,
    make_nl2sql_program,
    make_planner_program,
    make_router_program,
    make_synthesizer_program,
    optimize_nl2sql,
)
from agent.graph_hybrid import RetailGraph
from agent.rag.retrieval import DocumentRetriever
from agent.tools.sqlite_tool import SQLiteTool

console = Console()


class RetailRunner:
    """Main runner class for the retail analytics copilot agent.
    
    Handles initialization of DSPy modules, optimization, and graph execution.
    """
    def __init__(
        self,
        docs_path: str,
        db_path: str,
        model: str = "phi3.5:3.8b-mini-instruct-q4_K_M",
        max_repairs: int = 2,
        skip_optimization: bool = False,
    ) -> None:
        """Initialize the retail analytics copilot.
        
        Args:
            docs_path: Path to directory containing markdown documentation files.
            db_path: Path to SQLite database file (Northwind).
            model: Ollama model identifier for local LLM inference.
            max_repairs: Maximum number of repair attempts (default: 2).
            skip_optimization: If True, skip DSPy optimization and use base program.
        """
        self.docs_path = Path(docs_path)
        self.db_path = Path(db_path)

        if not self.docs_path.exists():
            raise FileNotFoundError(f"Docs directory missing: {self.docs_path}")
        if not self.db_path.exists():
            raise FileNotFoundError(f"SQLite DB missing: {self.db_path}")

        lm = dspy.LM(
            f"ollama/{model}",
            temperature=0,
            max_tokens=500,
            launch_kwargs={"response_format": {"type": "json_object"}},
        )
        dspy.configure(lm=lm)

        self.retriever = DocumentRetriever(self.docs_path)
        self.sqlite_tool = SQLiteTool(self.db_path)

        self.router_module = make_router_program()
        self.planner_module = make_planner_program()
        self.synth_module = make_synthesizer_program()

        base_nl2sql = make_nl2sql_program()

        train_data_path = Path(__file__).parent / "data" / "nl2sql_examples.jsonl"
        train_dataset = load_nl2sql_training_data(train_data_path)
        
        if not train_dataset:
            console.print(f"[yellow]Warning: No training data found at {train_data_path}, using empty dataset[/yellow]")

        def metric(example: dspy.Example, prediction: dspy.Prediction, trace=None) -> float:
            """Execution success metric: returns 1.0 if SQL executes without error, 0.0 otherwise."""
            sql = (getattr(prediction, "sql", "") or "").strip()
            if not sql:
                return 0.0
            result = self.sqlite_tool.run_sql(sql)
            return 1.0 if result.error is None else 0.0

        opt_dataset = train_dataset[:min(15, len(train_dataset))] if train_dataset else []
        
        if skip_optimization:
            console.print("[yellow]Skipping optimization (flag set), using base program[/yellow]")
            before = self._score_program(base_nl2sql, opt_dataset) if opt_dataset else 0.0
            self.optimizer_report = {"nl2sql_before": before, "nl2sql_after": before, "optimization_skipped": True}
            nl2sql_program = base_nl2sql
        elif not opt_dataset:
            console.print("[yellow]No training data, using base program[/yellow]")
            self.optimizer_report = {"nl2sql_before": 0.0, "nl2sql_after": 0.0, "no_training_data": True}
            nl2sql_program = base_nl2sql
        else:
            console.print(f"[cyan]Optimizing NL→SQL with {len(opt_dataset)} examples (required for assignment)[/cyan]")
            before = self._score_program(base_nl2sql, opt_dataset)
            
            max_attempts = 3
            optimized_nl2sql = None
            for attempt in range(max_attempts):
                try:
                    optimized_nl2sql = optimize_nl2sql(base_nl2sql, opt_dataset, metric)
                    after = self._score_program(optimized_nl2sql, opt_dataset)
                    self.optimizer_report = {"nl2sql_before": before, "nl2sql_after": after}
                    nl2sql_program = optimized_nl2sql
                    console.print(f"[green]Optimization succeeded! Before: {before:.2f}, After: {after:.2f}[/green]")
                    break
                except Exception as e:
                    if attempt < max_attempts - 1:
                        console.print(f"[yellow]Optimization attempt {attempt + 1} failed, retrying with fewer examples...[/yellow]")
                        opt_dataset = opt_dataset[:max(2, len(opt_dataset) - 2)]
                    else:
                        console.print(f"[red]Optimization failed after {max_attempts} attempts. Using base program.[/red]")
                        console.print(f"[yellow]Error: {str(e)[:200]}[/yellow]")
                        self.optimizer_report = {"nl2sql_before": before, "nl2sql_after": before, "optimization_failed": True, "error": str(e)[:200]}
                        nl2sql_program = base_nl2sql
            
            if optimized_nl2sql is None:
                nl2sql_program = base_nl2sql

        self.graph_runner = (
            RetailGraph(
                retriever=self.retriever,
                sqlite_tool=self.sqlite_tool,
                router_program=self.router_module,
                planner_program=self.planner_module,
                nl2sql_program=nl2sql_program,
                synthesizer_program=self.synth_module,
                max_repairs=max_repairs,
            )
            .compile()
        )

    def run_question(self, question: str, format_hint: str, sql: Optional[str] = None) -> Dict[str, Any]:
        """Execute a single question through the agent graph.
        
        Args:
            question: Natural language question to answer.
            format_hint: Expected output format (e.g., "int", "float", "list[{...}]").
            sql: Optional pre-provided SQL query (from eval file). If None or empty, 
                 forces RAG-only route. If provided, forces SQL/hybrid route.
        
        Returns:
            Final agent state containing answer, SQL, citations, and trace.
        """
        state = {
            "question": question,
            "format_hint": format_hint,
            "trace": [],
            "citations": [],
            "sql_rows": [],
        }
        
        if sql is None or sql == "":
            state["route"] = "rag"
            state["sql"] = ""
        elif sql:
            state["route"] = "sql"
            state["sql"] = sql
        
        final_state = self.graph_runner.invoke(state)
        return final_state

    def _score_program(self, program: dspy.Module, dataset: List[dspy.Example]) -> float:
        """Calculate execution success rate for a DSPy program on a dataset.
        
        Args:
            program: DSPy module to evaluate.
            dataset: List of training examples.
        
        Returns:
            Success rate (0.0 to 1.0) - fraction of examples that generate valid SQL.
        """
        if not dataset:
            return 0.0
        
        success = 0.0
        evaluated = 0.0
        
        for example in dataset:
            try:
                prediction = program(
                    question=example.question,
                    constraints=example.constraints,
                    format_hint=example.format_hint,
                    schema=example.schema,
                )
                sql = (getattr(prediction, "sql", "") or "").strip()
                if not sql:
                    evaluated += 1.0
                    continue
                result = self.sqlite_tool.run_sql(sql)
                evaluated += 1.0
                success += 1.0 if result.error is None else 0.0
            except Exception:
                evaluated += 1.0
                continue
        
        return success / evaluated if evaluated > 0 else 0.0

    def log_optimizer_report(self) -> None:
        """Display DSPy optimization metrics in a formatted table."""
        table = Table(title="DSPy Optimization (NL→SQL)", show_lines=False)
        table.add_column("Metric")
        table.add_column("Score", justify="right")
        for key, value in self.optimizer_report.items():
            if isinstance(value, (int, float)):
                table.add_row(key, f"{value:.2f}")
            else:
                table.add_row(key, str(value))
        console.print(table)


def load_batch(path: Path) -> List[Dict[str, Any]]:
    """Load evaluation questions from JSONL file.
    
    Args:
        path: Path to JSONL file containing questions.
    
    Returns:
        List of question dictionaries with id, question, format_hint, and optional sql fields.
    """
    items: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        items.append(json.loads(line))
    return items


def format_output(question: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
    """Format final output according to assignment contract.
    
    Args:
        question: Original question dict with id, question, format_hint, sql fields.
        state: Final agent state after graph execution.
    
    Returns:
        Formatted output dict with id, final_answer, sql, confidence, explanation, citations.
    """
    sql_text = state.get("sql", "").strip()
    if not sql_text and (state.get("sql_rows") or state.get("sql_error")):
        sql_text = state.get("sql", "")
    
    citations = state.get("citations", [])
    if not citations:
        retrieved_docs = state.get("retrieved_docs", [])
        if retrieved_docs:
            citations = [doc.get("chunk_id", "") for doc in retrieved_docs if doc.get("chunk_id")]
        sql_tables = state.get("sql_tables", [])
        if sql_tables:
            citations.extend(sql_tables)
        citations = sorted(set(citations))
    
    route = state.get("route", "hybrid")
    sql_from_eval = question.get("sql")
    is_rag_only = (
        route == "rag" and not sql_text and not state.get("sql_rows")
    ) or (
        sql_from_eval is None and route == "rag"
    )
    
    confidence = 0.0
    retrieved_docs = state.get("retrieved_docs", [])
    
    if retrieved_docs:
        avg_retrieval_score = sum(doc.get("score", 0.0) for doc in retrieved_docs) / len(retrieved_docs)
        if is_rag_only:
            confidence += avg_retrieval_score * 0.6
        else:
            confidence += avg_retrieval_score * 0.3
    
    if not is_rag_only:
        sql_error = state.get("sql_error")
        if not sql_error and sql_text:
            confidence += 0.4
        sql_rows = state.get("sql_rows", [])
        if sql_rows:
            confidence += 0.3
    else:
        if retrieved_docs and state.get("final_answer") is not None:
            confidence += 0.4
    
    repair_attempts = state.get("repair_attempts", 0)
    if repair_attempts > 0:
        confidence *= (1.0 - (repair_attempts * 0.2))
    
    confidence = max(0.0, min(1.0, confidence))
    
    if confidence == 0.0:
        confidence = 0.5 if (retrieved_docs or sql_text) else 0.3
    
    return {
        "id": question["id"],
        "final_answer": state.get("final_answer"),
        "sql": sql_text,
        "confidence": round(confidence, 2),
        "explanation": (state.get("explanation", "") or state.get("raw_answer", ""))[:200],
        "citations": citations,
    }


@click.command()
@click.option("--batch", "batch_path", type=click.Path(exists=True), required=True, help="Path to JSONL file with evaluation questions")
@click.option("--out", "out_path", type=click.Path(), required=True, help="Path to output JSONL file")
@click.option("--docs", default="docs", show_default=True, help="Path to documentation directory")
@click.option("--db", default="data/northwind.sqlite", show_default=True, help="Path to SQLite database")
@click.option("--model", default="phi3.5:3.8b-mini-instruct-q4_K_M", show_default=True, help="Ollama model identifier")
@click.option("--skip-optimization", is_flag=True, default=False, help="Skip DSPy optimization")
def main(batch_path: str, out_path: str, docs: str, db: str, model: str, skip_optimization: bool) -> None:
    """Main CLI entrypoint for batch processing evaluation questions."""
    runner = RetailRunner(docs_path=docs, db_path=db, model=model, skip_optimization=skip_optimization)
    runner.log_optimizer_report()
    questions = load_batch(Path(batch_path))

    outputs: List[str] = []
    for item in questions:
        sql_from_file = item.get("sql")
        state = runner.run_question(item["question"], item.get("format_hint", ""), sql=sql_from_file)
        record = format_output(item, state)
        outputs.append(json.dumps(record))
        console.log(f"Answered {item['id']} -> confidence {record['confidence']}")

    Path(out_path).write_text("\n".join(outputs) + "\n", encoding="utf-8")
    console.print(f"Wrote {len(outputs)} answers to {out_path}")


if __name__ == "__main__":
    main()
