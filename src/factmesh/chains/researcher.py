# Parallel research and Map-Reduce evidence summarization chain.
# Fans out across extracted claims using .batch() and RunnableParallel to gather
# live web sources, then summarizes and scores each snippet (Map) before combining
# them into a concise evidence brief per claim (Reduce).
