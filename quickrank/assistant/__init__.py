"""Grounded, tool-using shopping assistant on top of QuickRank's search, ranking, inventory and cart.

    tools.py          typed tools over the storefront (search, details, compare, inventory, substitutes,
                      recommendations, cart): the only way the assistant touches products or the cart
    understanding.py  deterministic intent + constraint extraction (budget, people, veg, types, references)
    planner.py        RulePlanner (offline, deterministic) and the Plan schema an LLM planner must also produce
    llm.py            provider-independent LLM client + LLMPlanner with validation, timeout, retry, fallback
    agent.py          conversation state, plan execution, confirmation gate, grounded replies, traces
    grounding.py      checks a reply against the tool results it was built from
    knowledge.py      small curated meal/recipe -> product-type table (general knowledge, labelled as such)

Retrieval and ranking stay in QuickRank's engines: the assistant decides *which* searches and tools to run,
never which products exist or what they cost.
"""
