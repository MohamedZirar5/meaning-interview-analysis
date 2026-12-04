"""Context-aware LLM coding of interview answers (local model via Ollama).

Stages, each one writes a JSONL file under outputs/<study>/ and can be resumed:
    1. prepare    transcripts -> Q/A pairs              (qa_pairs.jsonl)
    2. summarize  blind summary of each interview       (summaries.jsonl)
    3. score      0-4 score + status + quote per answer (llm_scores.jsonl)

Run with:  python -m interview_analysis.llm_coding --help
"""
