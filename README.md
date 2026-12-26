## Idea:
##### **Start simple** -> evolve with more advanced concepts. **:thread:**
##### **In the process of implementation** -> learn best practices. **:computer:**
##### **Build reliably** -> fast is good, as long as it arrives. **:writing_hand:**	


## History:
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
 - I updated the vector schema of the collection instead of creating it from scratch, by adding a sparse named vector, which will be used for sparse and hybrid retrievals.
 - Implemented Sparse and Hybrid searches and got the following results -> 

    |  | Dense | Sparse | Hybrid |
    | --- | --- | --- | --- |
    | matches | 241 | 230 | 240 |


- Judging by the scores - Dense is at the top because I have included only documents which are relevant to answers, more to say, there are no documents, which are not mapped to an answer of a query.Hybrid being higher than Sparse means that it works as intended.Increasing the document volume by introducing new examples from the dataset, which are irrelevant to answers will lead to a scenario which is closer to a real world one and will allow for more meaningful tests.
- The full dataset of 5183 documents is now uploaded with both dense and sparse vectors representations.Numbers from the retrievals, which are exact matches, are as follow:

    |  | Dense | Sparse | Hybrid |
    | --- | --- | --- | --- |
    | matches | 168 | 155 | 174 |


- I will be deleting the initial FAISS build and continue with just Qdrant for now, instead of testing two different vector databases on the same dataset I will go with another dataset and expand my setup, plus I need to do a reranking but with a CrossEncoder this time, not doing multiple vectors for so many documents since my hardware is a limiting factor at the moment.
- Added git pre-commit hook, which basically runs commands locally before commiting to github.
- Built an evaluation pipeline measuring retriever quality with Recall@k.Which measures what fraction of the relevant documents that exist for that query appear in the top k results.Reduced the code, increased the meaning with a metric and the result is speaking by itself:

    |  | Dense Retrieval | Sparse Retrieval | Hybrid Search |
    | --- | --- | --- | --- |
    | Recall@10 | 0.839 | 0.792 | 0.860 |
    | Recall@20 | 0.870 | 0.842 | 0.900 |
        

- So, I was thinking about different strategies to implement searches with evaluations ... one of them was to perform a dense and sparse retrievals then fuse the results without querying again inside the hybrid search approach, which sounds efficient, but there is one catch -> that I won't be able to measure the latency, since if a Hybrid Search will be used, it will have to perform both dense and sparse retrievals anyway.
- Second, I was moving in the direction of looping through each query, perform retrievals for each -> do calculations -> save inside something temporary, maybe a dict.After the loop is done, get the mean ... And I did some brain-storming with the AI of how to do that which lead to the arriving at the following:
    - Retrieve -> measure latency -> save the results to a file.
    - Calculate evaluation metrics after loading the results from each retrieval.
Which turns out to be more practical and elegant solution because I can get top_k with different k and introduce a metric after loading the result from a file instead of running a retrieval to measure the result.
- Implemented Recall@k with k <= 20, much faster and cleaner approach.
- Added Precision@k and MRR@k.
- Restructured the project quite a bit: searches, metrics, models and configurations live in a separate modules.
- Compressed the logic 
    - If the results from the retrievals do not exist on a file:
        - perform retrieval 
        - create a dataframe & save it to a file
    - If they exist:
        - create a dataframe from that file 
    - Pass the dataframe for calculations.
    - Iterate over each row -> calculate metrics -> save results
    - Return the mean of the calculations, which describe the evaluation of the retriever.
- Adopted the ***src/*** layout.As the project started growing I encountered importing from a parent folder, which lead me to this convention.Seems there are another benefits as well, which are left for future.
- Introduced project scripts - running scripts with a shortcut is quite a good trick, especially with the src layout.
- Results from evaluations are saved to a JSON file now.
- The dataset is now saved to a JSON file so when the file is present, the dataset gets loaded from there, instead from cache.Loading time went down from 5 to 0.04 seconds.Format stays intact for the moment, which can be a future trouble.
- Introduced JSON format with saving the results from the retrievals as well, it preserves the nesting of 'documents': list[ids](I went with parquet because of nesting),  is faster than parquet files and can be inspected from the editor.
- Now running evaluations without querying the database went down from 6-ish seconds to less than a second.
- Dropped Polars -> started using custom read/write JSON functions, had some issues with the type checker, which led me to the validation of the dataset, since I was using loading the dataset into a polars dataframe with a schema, now it is gone but the whole process got simplified -> read/write to JSON instead of creating a df only to read to external file, then load from that file ... kinda complicated.It will go into validation, which will be separate process.
- Data validation is set.
    -First stage happens with Pydantic where data from external sources enters the system.Create a model to represent a certain schema, check each row ... is it matching the schema?Continue with matches and discard the unvalid data.
    -Second stage is where data has passed the data schema check row by row, but the dataset itself has to be checked for duplicate rows and valid relations.Row that perfectly fits the schema can already exist or a relation might point to a query or document which are missing.
- Things are starting to get into a good shape, data is validated and is moving though the app as intended, functionality produces expected results, structure is solid, maybe needs a bit of rearranging.Next I will be adding a Logger, Error Handling and some tests, yay.
- Added logger, changed structure quite a bit, now the app has an entry point, there is no code execution at module level, only function definitions.Shape is improving and moving in the direction of an evaluation pipeline because at the moment it has some graph element to it, conditionals and change of execution depending on various events.
- Changed the structure following the design principle Separation of Concerns / SoC, which says that a program should be divided into parts, each part handles a task and knows as little as possible about the others.
- Added tests finally.Unit tests check a small piece(unit) like a function or a  class.Integration tests check that pieces work together -> database / external API connection,  different functions - in a pipeline for example.