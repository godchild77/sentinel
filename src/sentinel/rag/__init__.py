"""Phase 5: retrieval (the "R" in RAG) over MITRE ATT&CK.

attack.py     download + parse the ATT&CK catalogue into techniques and text chunks
embedders.py  turn text into vectors: TF-IDF (keywords) or MiniLM (meaning)
index.py      store chunk vectors, search them, combine two searches (hybrid)
queries.py    turn an incident or campaign into a plain-English search query
evaluate.py   measure retrieval quality (hit@k, MRR) on a small gold set and on real incidents
__main__.py   command line:  python -m sentinel.rag {fetch,build,search,evaluate,evaluate-incidents}
"""
