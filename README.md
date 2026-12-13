### Idea:
###### **Start simple** -> evolve with more advanced concepts. **:thread:**
###### **In the process of implementation** -> learn best practices. **:computer:**
###### **Build reliably** -> fast is good, as long as it arrives. **:writing_hand:**	


### History:
 - Simple RAG -> Load, Chunk, Embed, Store into a vector database. Embed the query, Retrieve top_k. 
 - Added Linters & Static type-checking.
 - Set up a GitHubActions workflow.
 - Added a Reranker and exploring its effect before/after.
 - Going for a HybridSearch next ...
 - Started deprecating my initial build with FAISS which used OpenAI API for embeddings, then exported the embeddings to a csv file with pandas, which had to be done only once, then when the csv file already existed, embeddings were loaded straight into the database, then I could embed just the query, retrieve the top_k, rerank and check the result.
 - Moving to Qdrant now with FastEmbed which will open doors for a whole new build.
 - Implemented HybridSearch using a Fusion method called Reciprocal Rank Fusion(RRF), which combines the results of both Dense and Sparse Retrievals into one ranking.
 - Improved the Search capabilities with a Reranker by using the following approach  called Late Interaction -> docs are embedded with a MultiVector Representation model - ColBERT which generates multiple vectors(matrix) instead of one vector for each document, allowing for more precise comparison between the query and the extracted documents, called a rerank.One trade-off of that approach is that it is memory expensive due to the bigger number of generated vectors for each document.
 - To recap -> Dense and Sparse retrievals both are Fused which is then Reranked with the technique called Late Interaction.
 - Added a dataset - https://huggingface.co/datasets/allenai/scifact, which is a part of a collection called BeIR / Benchmarking Information Retrieval.After doing some EDA on it, I came to the conclusion that it consists of 300 unique questions which are mapped to 339 documents, out of those 339, 283 are unique, which leads to the conclusion that there are questions with multiple answers and there are documents which appear in more than one answer.
 - Got 241 matches with just Dense retrieval out of 300, but I decided to use a limited amount of documents for now.Would call it a decent first try, will improve further by expanding the data, applying different search methods, introducing RAG evaluation metrics and a framework for that.