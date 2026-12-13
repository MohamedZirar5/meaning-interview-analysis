"""Inductive topic exploration with a local LLM.

We don't give the model a list of topics: the topics come out of the interviews.

1. extract  (extract.py)  the model lists the experience units of each answer
2. cluster  (cluster.py)  similar units are grouped; groups that enough participants
                          talk about become topic candidates
   name     (name.py)     the model names each candidate + writes criteria
                          -> topics_draft.yaml, which the team reviews (todo: freeze it)
3. todo: assign the final topics to every answer, with quotes

review.py makes HTML pages to read the results. Commands: python -m interview_analysis.topics
"""
