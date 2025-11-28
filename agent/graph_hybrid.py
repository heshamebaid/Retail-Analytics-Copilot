"""LangGraph implementation of the hybrid RAG-SQL retail analytics agent.

This module defines the state machine that orchestrates routing, retrieval,
SQL generation, execution, and answer synthesis with repair loops.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple, TypedDict

import dspy
from langgraph.graph import END, StateGraph

from agent.dspy_signatures import (
    make_nl2sql_program,
    make_planner_program,
    make_router_program,
    make_synthesizer_program,
)
from agent.rag.retrieval import DocumentRetriever
from agent.tools.sqlite_tool import SQLiteTool


class AgentState(TypedDict, total=False):
    """Typed state dictionary for the agent graph.
    
    All fields are optional to allow incremental state updates.
    """
    question: str
    format_hint: str
    route: str
    retrieved_docs: List[Dict[str, Any]]
    constraints: str
    sql: str
    sql_rows: List[Dict[str, Any]]
    sql_error: Optional[str]
    sql_tables: List[str]
    repair_attempts: int
    last_failure: Optional[str]
    citations: List[str]
    final_answer: Any
    raw_answer: str
    explanation: str
    trace: List[Dict[str, Any]]
    validated: bool
    validation_error: Optional[str]
    repair_target: Optional[str]


class RetailGraph:
    """LangGraph state machine for hybrid RAG-SQL retail analytics agent.
    
    Orchestrates routing, retrieval, SQL generation, execution, and synthesis
    with repair loops for error recovery.
    """

    def __init__(
        self,
        retriever: DocumentRetriever,
        sqlite_tool: SQLiteTool,
        router_program: Optional[dspy.Module] = None,
        planner_program: Optional[dspy.Module] = None,
        nl2sql_program: Optional[dspy.Module] = None,
        synthesizer_program: Optional[dspy.Module] = None,
        max_repairs: int = 2,
        retriever_k: int = 4,
    ) -> None:
        """Initialize the retail analytics graph.
        
        Args:
            retriever: Document retriever for RAG.
            sqlite_tool: SQLite database tool.
            router_program: Optional DSPy router module.
            planner_program: Optional DSPy planner module.
            nl2sql_program: Optional DSPy NL→SQL module.
            synthesizer_program: Optional DSPy synthesizer module.
            max_repairs: Maximum repair attempts (default: 2).
            retriever_k: Number of documents to retrieve (default: 4).
        """
        self.retriever = retriever
        self.sqlite_tool = sqlite_tool
        self.router = router_program or make_router_program()
        self.planner = planner_program or make_planner_program()
        self.nl2sql = nl2sql_program or make_nl2sql_program()
        self.synthesizer = synthesizer_program or make_synthesizer_program()
        self.max_repairs = max_repairs
        self.retriever_k = retriever_k
        self.schema_summary = sqlite_tool.describe_schema()
        self.graph = self._build_graph()

    def _append_trace(self, state: AgentState, entry: Dict[str, Any]) -> None:
        """Append an entry to the execution trace."""
        trace = state.get("trace", [])
        trace.append(entry)
        state["trace"] = trace

    def router_node(self, state: AgentState) -> AgentState:
        """Route question to RAG, SQL, or hybrid path.
        
        Respects pre-set routes from eval files. Falls back to hybrid on errors.
        """
        existing_route = state.get("route")
        existing_sql = state.get("sql", "").strip()
        
        if existing_sql and existing_route != "rag":
            self._append_trace(state, {"node": "router", "route": "hybrid", "source": "eval_file_sql"})
            return {"route": "hybrid", "sql": existing_sql, "trace": state["trace"]}
        
        if existing_route == "rag" and not existing_sql:
            self._append_trace(state, {"node": "router", "route": "rag", "source": "eval_file"})
            return {"route": "rag", "sql": "", "trace": state["trace"]}
        
        try:
            result = self.router(
                question=state["question"], schema=self.schema_summary[:800]
            )
            route = result.route.strip().lower() if result and result.route else "hybrid"
        except Exception as e:
            route = "hybrid"
            self._append_trace(state, {"node": "router", "error": str(e)[:100], "fallback": "hybrid"})
        
        if route not in {"rag", "sql", "hybrid"}:
            route = "hybrid"
        
        self._append_trace(state, {"node": "router", "route": route})
        return {"route": route, "trace": state["trace"]}

    def retriever_node(self, state: AgentState) -> AgentState:
        """Retrieve relevant document chunks for the question."""
        docs = self.retriever.as_state(state["question"], k=self.retriever_k)
        if not docs:
            self._append_trace(state, {"node": "retriever", "k": self.retriever_k, "docs_found": 0})
        else:
            self._append_trace(state, {"node": "retriever", "k": self.retriever_k, "docs_found": len(docs)})
        return {"retrieved_docs": docs, "trace": state["trace"]}

    def planner_node(self, state: AgentState) -> AgentState:
        """Extract constraints (dates, categories, KPIs) from question and docs."""
        doc_snippets = "\n".join(
            f"[{doc['chunk_id']}] {doc['content']}" for doc in state.get("retrieved_docs", [])
        )
        try:
            result = self.planner(
                question=state["question"],
                docs=doc_snippets[:600],
                format_hint=state.get("format_hint", ""),
            )
            constraints = result.constraints if result else ""
        except Exception as e:
            constraints = ""
            self._append_trace(state, {"node": "planner", "error": str(e)[:100], "fallback": "empty"})
        self._append_trace(state, {"node": "planner", "constraints": constraints})
        return {"constraints": constraints, "trace": state["trace"]}

    def nl2sql_node(self, state: AgentState) -> AgentState:
        """Generate SQL query from natural language question.
        
        Includes previous SQL error hints if this is a repair attempt.
        """
        error_hint = state.get("sql_error", "")
        prompt_constraints = state.get("constraints", "")
        if error_hint:
            prompt_constraints += f"\nPrevious SQL error: {error_hint}"
        
        try:
            result = self.nl2sql(
                question=state["question"],
                constraints=prompt_constraints[:400],
                format_hint=state.get("format_hint", ""),
                schema=self.schema_summary[:600],
            )
            raw_sql = (result.sql or "").strip()
            sql = self._clean_sql(raw_sql)
            if not sql and raw_sql:
                sql_match = re.search(r'(SELECT|INSERT|UPDATE|DELETE|WITH).*?;', raw_sql, re.IGNORECASE | re.DOTALL)
                sql = sql_match.group(0) if sql_match else raw_sql[:500]
        except Exception as e:
            error_str = str(e)
            sql_match = re.search(r'(SELECT|INSERT|UPDATE|DELETE|WITH).*?;', error_str, re.IGNORECASE | re.DOTALL)
            sql = self._clean_sql(sql_match.group(0)) if sql_match else ""
            self._append_trace(state, {"node": "nl2sql", "error": str(e)[:100], "fallback": "extracted" if sql else "empty"})
        
        if sql:
            sql = self._clean_sql(sql)
        
        self._append_trace(state, {"node": "nl2sql", "sql": sql[:200] if sql else ""})
        return {"sql": sql, "trace": state["trace"], "last_failure": None}

    def executor_node(self, state: AgentState) -> AgentState:
        """Execute SQL query and return results or error."""
        sql = state.get("sql", "").strip()
        if not sql:
            return {"sql_rows": [], "sql_error": "Empty SQL", "last_failure": "sql_error", "trace": state["trace"]}
        
        cleaned_sql = self._clean_sql(sql)
        if not cleaned_sql:
            return {"sql_rows": [], "sql_error": "Invalid SQL after cleaning", "last_failure": "sql_error", "trace": state["trace"]}
        
        result = self.sqlite_tool.run_sql(cleaned_sql)
        sql_rows = [dict(zip(result.columns, row)) for row in result.rows]
        sql_tables = self._extract_tables(cleaned_sql)
        
        error_msg = result.error
        if error_msg and "syntax error" in error_msg.lower():
            if not cleaned_sql.endswith(';'):
                error_msg = f"{error_msg} (SQL may be truncated)"
        
        self._append_trace(
            state,
            {
                "node": "executor",
                "sql": cleaned_sql[:200],
                "error": error_msg,
                "rowcount": len(sql_rows),
                "cleaned": cleaned_sql != sql,
            },
        )
        return {
            "sql": cleaned_sql,
            "sql_rows": sql_rows,
            "sql_error": error_msg,
            "sql_tables": sql_tables,
            "last_failure": "sql_error" if error_msg else None,
            "trace": state["trace"],
        }

    def synthesizer_node(self, state: AgentState) -> AgentState:
        """Synthesize final answer from retrieved docs and SQL results.
        
        Collects citations, attempts LLM synthesis, and falls back to direct
        extraction from SQL rows or documents if synthesis fails.
        """
        citations = []
        for doc in state.get("retrieved_docs", []):
            chunk_id = doc.get("chunk_id") or doc.get("chunk_id", "")
            if chunk_id:
                citations.append(chunk_id)
        
        sql_tables = state.get("sql_tables", [])
        if sql_tables:
            citations.extend(sql_tables)
        
        sql = state.get("sql", "")
        if sql:
            extracted_tables = self._extract_tables(sql)
            citations.extend(extracted_tables)
        
        state["citations"] = sorted(set(citations))
        
        doc_text = "\n".join(
            f"[{doc['chunk_id']}] {doc['content']}" for doc in state.get("retrieved_docs", [])
        )
        sql_rows = state.get("sql_rows", [])

        raw_answer = ""
        explanation = ""
        synthesizer_failed = False
        
        try:
            result = self.synthesizer(
                question=state["question"],
                format_hint=state.get("format_hint", ""),
                constraints=state.get("constraints", "")[:200],  # ~50 tokens
                sql_rows=json.dumps(sql_rows)[:400],  # ~100 tokens (limit rows)
                docs=doc_text[:400],  # ~100 tokens
                citations=", ".join(state["citations"])[:200],  # ~50 tokens
            )
            raw_answer = (result.final_answer or "").strip()
            explanation = (result.explanation or "").strip()
        except Exception as e:
            synthesizer_failed = True
            error_str = str(e)
            explanation = f"Error generating answer: {error_str[:100]}"
            
            if "LM Response:" in error_str or "final_answer" in error_str:
                json_match = re.search(r'\{[^{}]*"final_answer"[^{}]*', error_str, re.DOTALL)
                if json_match:
                    try:
                        partial_json = json_match.group(0)
                        value_match = re.search(r'"final_answer"\s*:\s*(\[?\{?[^,}\]]+)', partial_json)
                        if value_match:
                            value_str = value_match.group(1).strip()
                            if value_str not in ['[', '{', '']:
                                raw_answer = value_str
                    except Exception:
                        pass
            
            if (not raw_answer or raw_answer in ['[', '{', ''] or len(raw_answer) < 3) and sql_rows:
                raw_answer = self._extract_answer_from_sql_rows(
                    sql_rows, 
                    state.get("format_hint", ""),
                    state.get("question", "")
                )
                if raw_answer:
                    explanation = f"Answer extracted from SQL results (synthesizer failed: {error_str[:50]})"
                    self._append_trace(state, {"node": "synthesizer", "error": error_str[:100], "fallback": "sql_rows"})
                else:
                    self._append_trace(state, {"node": "synthesizer", "error": error_str[:100], "fallback": "empty"})
            elif not raw_answer and not sql_rows and state.get("retrieved_docs"):
                format_hint = state.get("format_hint", "")
                if format_hint.startswith("int"):
                    for doc in state.get("retrieved_docs", []):
                        content = doc.get("content", "")
                        number_match = re.search(r'\b(\d+)\s*(?:days?|day)', content, re.IGNORECASE)
                        if number_match:
                            raw_answer = number_match.group(1)
                            explanation = f"Answer extracted from document: {doc.get('chunk_id', 'unknown')}"
                            self._append_trace(state, {"node": "synthesizer", "error": error_str[:100], "fallback": "rag_docs"})
                            break
                elif format_hint.startswith("float"):
                    for doc in state.get("retrieved_docs", []):
                        content = doc.get("content", "")
                        float_match = re.search(r'\b(\d+\.\d+)\b', content)
                        if float_match:
                            raw_answer = float_match.group(1)
                            explanation = f"Answer extracted from document: {doc.get('chunk_id', 'unknown')}"
                            self._append_trace(state, {"node": "synthesizer", "error": error_str[:100], "fallback": "rag_docs"})
                            break
                if not raw_answer:
                    self._append_trace(state, {"node": "synthesizer", "error": error_str[:100], "fallback": "empty"})
            else:
                self._append_trace(state, {"node": "synthesizer", "error": error_str[:100], "fallback": "extracted" if raw_answer else "empty"})
        
        parsed_answer, error = self._coerce_answer(state.get("format_hint", ""), raw_answer)
        
        if error and raw_answer and (raw_answer.startswith('[') or raw_answer.startswith('{')):
            try:
                parsed_json = json.loads(raw_answer)
                parsed_answer = parsed_json
                error = None
            except json.JSONDecodeError:
                if raw_answer in ['[', '{', ''] or len(raw_answer) < 3:
                    parsed_answer = None
                    raw_answer = ""
        
        self._append_trace(
            state,
            {"node": "synthesizer", "raw_answer": raw_answer[:100], "parsed_answer": str(parsed_answer)[:100] if parsed_answer else None, "error": error},
        )
        
        if (parsed_answer is None or error) and not raw_answer and sql_rows:
            raw_answer = self._extract_answer_from_sql_rows(
                sql_rows,
                state.get("format_hint", ""),
                state.get("question", "")
            )
            if raw_answer:
                try:
                    parsed_answer = json.loads(raw_answer)
                    error = None
                    explanation = f"Answer extracted from SQL results (synthesizer and coercion failed)"
                except json.JSONDecodeError:
                    parsed_answer, error = self._coerce_answer(state.get("format_hint", ""), raw_answer)
        
        if (parsed_answer is None or error) and not raw_answer and not sql_rows and state.get("retrieved_docs"):
            format_hint = state.get("format_hint", "")
            if format_hint.startswith("float"):
                for doc in state.get("retrieved_docs", []):
                    content = doc.get("content", "")
                    float_match = re.search(r'\b(\d+\.\d+)\b', content)
                    if float_match:
                        raw_answer = float_match.group(1)
                        parsed_answer, error = self._coerce_answer(format_hint, raw_answer)
                        if error is None:
                            explanation = f"Answer extracted from document (SQL failed): {doc.get('chunk_id', 'unknown')}"
                        break
        
        return {
            "final_answer": parsed_answer if error is None else (raw_answer if raw_answer else None),
            "raw_answer": raw_answer,
            "explanation": explanation,
            "validation_error": error,
            "citations": state.get("citations", []),
            "sql": state.get("sql", ""),
            "sql_rows": state.get("sql_rows", []),
            "sql_tables": state.get("sql_tables", []),
            "trace": state["trace"],
        }

    def validator_node(self, state: AgentState) -> AgentState:
        """Validate final answer format and set validation status."""
        error = state.get("validation_error")
        citations = state.get("citations", [])
        
        if error:
            state["last_failure"] = "format"
            state["validated"] = False
        else:
            state["validated"] = True
        
        self._append_trace(
            state,
            {"node": "validator", "validated": state["validated"], "error": error, "citations_count": len(citations)},
        )
        return {
            "validated": state["validated"], 
            "trace": state["trace"], 
            "validation_error": error,
            "citations": state.get("citations", []),
            "sql": state.get("sql", ""),
            "sql_rows": state.get("sql_rows", []),
            "sql_tables": state.get("sql_tables", []),
        }

    def repair_node(self, state: AgentState) -> AgentState:
        """Determine repair target based on failure type and attempt count."""
        attempts = state.get("repair_attempts", 0) + 1
        state["repair_attempts"] = attempts
        target = "stop"
        
        if attempts > self.max_repairs:
            target = "stop"
        else:
            if state.get("last_failure") == "sql_error":
                target = "to_sql"
            elif state.get("last_failure") == "format":
                target = "to_synth"
        
        self._append_trace(
            state,
            {"node": "repair", "attempt": attempts, "target": target, "failure": state.get("last_failure")},
        )
        return {"repair_attempts": attempts, "repair_target": target, "trace": state["trace"]}

    def _extract_tables(self, sql: str) -> List[str]:
        """Extract table names from SQL query."""
        tokens = re.findall(r"(?:FROM|JOIN)\s+([\w\"`\[\]]+)", sql, flags=re.IGNORECASE)
        tables = {token.strip('\"`[]') for token in tokens if token}
        return sorted(tables)
    
    def _clean_sql(self, sql: str) -> str:
        """Clean and validate SQL query.
        
        Removes markdown code blocks, truncation artifacts, and extracts
        valid SQL from malformed model output.
        """
        if not sql or not sql.strip():
            return ""
        
        sql = sql.strip()
        
        sql = re.sub(r'^```sql\s*', '', sql, flags=re.IGNORECASE)
        sql = re.sub(r'^```\s*', '', sql)
        sql = re.sub(r'\s*```\s*$', '', sql)
        
        sql_keywords = r'(SELECT|INSERT|UPDATE|DELETE|WITH)'
        match = re.search(sql_keywords, sql, re.IGNORECASE)
        if match:
            sql = sql[match.start():]
        
        semicolon_pos = sql.find(';')
        if semicolon_pos > 0:
            after_semicolon = sql[semicolon_pos + 1:].strip()
            if after_semicolon and not after_semicolon.startswith(('SELECT', 'INSERT', 'UPDATE', 'DELETE', 'WITH', '--')):
                if re.match(r'^\s*\[|^\s*[A-Z]', after_semicolon):
                    sql = sql[:semicolon_pos + 1]
        
        stop_patterns = [
            r'\s*\[Query\]:',
            r'\s*Note:',
            r'\s*Explanation:',
            r'\s*The query',
            r'\s*This query',
        ]
        for pattern in stop_patterns:
            match = re.search(pattern, sql, re.IGNORECASE)
            if match:
                sql = sql[:match.start()]
        
        sql = sql.strip()
        if sql and not sql.endswith(';'):
            if re.search(r'\b(FROM|WHERE|GROUP BY|ORDER BY|LIMIT)\b', sql, re.IGNORECASE):
                sql += ';'
        
        if not re.match(r'^\s*(SELECT|INSERT|UPDATE|DELETE|WITH|PRAGMA)', sql, re.IGNORECASE):
            return ""
        
        return sql.strip()

    def _extract_answer_from_sql_rows(
        self, sql_rows: List[Dict[str, Any]], format_hint: str, question: str
    ) -> str:
        """Extract answer directly from SQL rows when synthesizer fails.
        
        Handles int, float, list, and dict format hints by mapping SQL columns
        to expected field names and converting to JSON.
        
        Returns:
            JSON string representation of the answer.
        """
        if not sql_rows:
            return ""
        
        try:
            # Handle different format hints
            if format_hint.startswith("int"):
                # Extract first numeric value
                for row in sql_rows:
                    for key, value in row.items():
                        if isinstance(value, (int, float)):
                            return str(int(value))
                return ""
            
            if format_hint.startswith("float"):
                # Extract first numeric value
                for row in sql_rows:
                    for key, value in row.items():
                        if isinstance(value, (int, float)):
                            return str(round(float(value), 2))
                return ""
            
            if format_hint.startswith("list"):
                # Extract list of objects - parse format hint to get field names
                # Format: "list[{product:str, revenue:float}]"
                field_pattern = r'list\[\{([^}]+)\}\]'
                field_match = re.search(field_pattern, format_hint)
                field_mapping = {}
                if field_match:
                    # Parse field definitions: "product:str, revenue:float"
                    fields_str = field_match.group(1)
                    for field_def in fields_str.split(','):
                        field_def = field_def.strip()
                        if ':' in field_def:
                            field_name, field_type = field_def.split(':', 1)
                            field_name = field_name.strip()
                            field_type = field_type.strip()
                            field_mapping[field_name] = field_type
                
                result_list = []
                for row in sql_rows:
                    clean_row = {}
                    # Map SQL columns to expected field names
                    for k, v in row.items():
                        key_lower = k.lower()
                        # Try to match to expected fields
                        if "product" in key_lower or "productname" in key_lower:
                            clean_row["product"] = str(v)
                        elif "revenue" in key_lower:
                            clean_row["revenue"] = round(float(v), 2) if isinstance(v, (int, float)) else float(v)
                        elif "customer" in key_lower or "companyname" in key_lower:
                            clean_row["customer"] = str(v)
                        elif "margin" in key_lower:
                            clean_row["margin"] = round(float(v), 2) if isinstance(v, (int, float)) else float(v)
                        elif "category" in key_lower or "categoryname" in key_lower:
                            clean_row["category"] = str(v)
                        elif "quantity" in key_lower or "qty" in key_lower:
                            clean_row["quantity"] = int(v) if isinstance(v, (int, float)) else v
                        else:
                            # Fallback: use original key (cleaned)
                            clean_key = k.lower().replace("_", "").replace(" ", "")
                            if isinstance(v, (int, float)):
                                clean_row[clean_key] = round(float(v), 2) if isinstance(v, float) else int(v)
                            else:
                                clean_row[clean_key] = str(v)
                    result_list.append(clean_row)
                return json.dumps(result_list)
            
            if format_hint.startswith("{") and ":" in format_hint:
                # Extract dict/object (single row expected)
                if sql_rows:
                    row = sql_rows[0]
                    result_dict = {}
                    # Try to map common field names
                    for k, v in row.items():
                        key_lower = k.lower()
                        # Map to common field names
                        if "category" in key_lower or "categoryname" in key_lower:
                            result_dict["category"] = str(v)
                        elif "quantity" in key_lower or "qty" in key_lower:
                            result_dict["quantity"] = int(v) if isinstance(v, (int, float)) else v
                        elif "revenue" in key_lower:
                            result_dict["revenue"] = round(float(v), 2) if isinstance(v, (int, float)) else v
                        elif "customer" in key_lower or "companyname" in key_lower:
                            result_dict["customer"] = str(v)
                        elif "margin" in key_lower:
                            result_dict["margin"] = round(float(v), 2) if isinstance(v, (int, float)) else v
                        elif "product" in key_lower or "productname" in key_lower:
                            result_dict["product"] = str(v)
                        else:
                            # Use original key (cleaned)
                            clean_key = k.lower().replace("_", "").replace(" ", "")
                            if isinstance(v, (int, float)):
                                result_dict[clean_key] = round(float(v), 2) if isinstance(v, float) else int(v)
                            else:
                                result_dict[clean_key] = str(v)
                    return json.dumps(result_dict)
                return ""
            
            # Default: return first row as JSON
            if sql_rows:
                return json.dumps(sql_rows[0])
            return ""
        except Exception as e:
            # Can't use _append_trace here without state, just return empty
            return ""
    
    def _coerce_answer(self, format_hint: str, text: str) -> Tuple[Optional[Any], Optional[str]]:
        """Coerce text to match format_hint.
        
        Handles int, float, dict, list formats with pattern matching for
        common model output formats like "float(123.45)" or "int(14)".
        
        Returns:
            Tuple of (parsed_value, error_message). error_message is None on success.
        """
        if not text or not text.strip():
            return None, "Empty text"
        
        text = text.strip()
        
        # Try JSON first (for dict/list outputs)
        try:
            parsed = json.loads(text)
            return parsed, None
        except json.JSONDecodeError:
            pass
        
        # Handle int format
        if format_hint.startswith("int"):
            # Extract integer from text (e.g., "int(14)" -> 14, "14" -> 14)
            int_match = re.search(r'\d+', text)
            if int_match:
                try:
                    return int(int_match.group(0)), None
                except ValueError:
                    pass
            try:
                return int(text), None
            except ValueError:
                return None, f"Cannot coerce int: {text[:50]}"
        
        # Handle float format
        if format_hint.startswith("float"):
            # Extract float from text (e.g., "float(452789.65)" -> 452789.65, "452789.65" -> 452789.65)
            # Match patterns like: float(123.45), (123.45), 123.45, etc.
            float_patterns = [
                r'float\s*\(([\d.]+)\)',  # float(123.45)
                r'\(([\d.]+)\)',           # (123.45)
                r'([\d.]+)',               # 123.45
            ]
            for pattern in float_patterns:
                float_match = re.search(pattern, text)
                if float_match:
                    try:
                        value = float(float_match.group(1))
                        return round(value, 2), None
                    except ValueError:
                        continue
            try:
                return round(float(text), 2), None
            except ValueError:
                return None, f"Cannot coerce float: {text[:50]}"
        
        # Handle dict format (e.g., {category:str, quantity:int})
        if format_hint.startswith("{") and ":" in format_hint:
            # Try to extract dict-like structure from text
            # Look for patterns like: {'category': 'X', 'quantity': 123} or {category: X, quantity: 123}
            dict_match = re.search(r'\{[^}]+\}', text)
            if dict_match:
                try:
                    # Try to parse as JSON dict
                    parsed = json.loads(dict_match.group(0).replace("'", '"'))
                    if isinstance(parsed, dict):
                        return parsed, None
                except (json.JSONDecodeError, ValueError):
                    pass
        
        # Handle list format (e.g., list[{product:str, revenue:float}])
        if format_hint.startswith("list"):
            # Try to extract list-like structure from text
            list_match = re.search(r'\[[^\]]+\]', text)
            if list_match:
                try:
                    parsed = json.loads(list_match.group(0).replace("'", '"'))
                    if isinstance(parsed, list):
                        return parsed, None
                except (json.JSONDecodeError, ValueError):
                    pass
        
        return None, f"Cannot coerce to {format_hint}: {text[:50]}"

    def _build_graph(self) -> StateGraph:
        """Build the LangGraph state machine with all nodes and edges."""
        graph = StateGraph(AgentState)
        graph.add_node("router", self.router_node)
        graph.add_node("retriever", self.retriever_node)
        graph.add_node("planner", self.planner_node)
        graph.add_node("nl2sql", self.nl2sql_node)
        graph.add_node("executor", self.executor_node)
        graph.add_node("synthesizer", self.synthesizer_node)
        graph.add_node("validator", self.validator_node)
        graph.add_node("repair", self.repair_node)

        graph.set_entry_point("router")
        graph.add_edge("router", "retriever")
        graph.add_edge("retriever", "planner")

        def planner_switch(state: AgentState) -> str:
            """Route after planner: skip NL→SQL if SQL is pre-provided."""
            route = state.get("route", "hybrid")
            sql = state.get("sql", "").strip()
            if sql and route in ("sql", "hybrid"):
                return "executor"
            return "rag" if route == "rag" else "sql"

        graph.add_conditional_edges(
            "planner",
            planner_switch,
            {
                "rag": "synthesizer",
                "sql": "nl2sql",
                "executor": "executor",
            },
        )

        def executor_switch(state: AgentState) -> str:
            return "repair" if state.get("sql_error") else "synthesizer"

        graph.add_edge("nl2sql", "executor")
        graph.add_conditional_edges(
            "executor",
            executor_switch,
            {"repair": "repair", "synthesizer": "synthesizer"},
        )

        graph.add_edge("synthesizer", "validator")

        graph.add_conditional_edges(
            "validator",
            lambda state: "end" if state.get("validated") else "repair",
            {"end": END, "repair": "repair"},
        )

        graph.add_conditional_edges(
            "repair",
            lambda state: state.get("repair_target", "stop"),
            {
                "to_sql": "nl2sql",
                "to_synth": "synthesizer",
                "stop": END,
            },
        )

        return graph

    def compile(self):
        """Compile the graph for execution."""
        return self.graph.compile()
