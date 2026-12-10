### Idea:
###### **Start simple** -> evolve with more advanced concepts. **:thread:**
###### **In the process of implementation** -> learn best practices. **:computer:**
###### **Build reliably** -> fast is good, as long as it arrives. **:writing_hand:**	


### History:
###### Simple RAG ->
###### Load text from a file / Chunk it with an overlap / Embed the chunks / Store in a vector db / Embed the query / Retrieve top_k 
###### Linters / Static type-checking / GitHubActions ->
###### Added a Reranker and exploring its effect before/after ->
###### Going for a HybridSearch next ...
###### Started deprecating my initial build with FAISS which used OpenAI API for embeddings, then exported the embeddings to a csv file with pandas, which had to be done only once, then when the csv file already existed, embeddings were loaded straight into the database, then I could embed just the query, retrieve the top_k, rerank and check the result.
###### Moving to Qdrant now with FastEmbed which will open doors for a whole new build.