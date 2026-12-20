"""Phase 6: the investigation agent.

report.py   the report the agent must produce, and the checks it must pass
tools.py    the READ-ONLY tools the agent may call (incident, alerts, campaign, related, knowledge)
llm.py      language-model clients: Claude (paid API) and an offline rule-based stand-in (free)
graph.py    the LangGraph workflow: think -> use tools -> submit report -> check -> retry or finish
__main__.py command line: investigate one incident, or evaluate the agent on labelled incidents
"""
