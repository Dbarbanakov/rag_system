from datasets import load_dataset
from dotenv import load_dotenv

load_dotenv()

corpus = load_dataset("BeIR/scifact", "corpus")["corpus"]
queries = load_dataset("BeIR/scifact", "queries")["queries"]
qrels = load_dataset("BeIR/scifact-qrels")["test"]


print(len(corpus), len(queries), len(qrels))

# print(corpus[0])  # {_id: '4983', title: '...', text: '...'}

# print(queries[0])  # {_id: '0', title: '', text: '...'}

# print(qrels[0])  # {query-id: 1, corpus-id: 31715818, score: 1}


# Question/Answer mapping where each question id is mapped to a list of answers ids,
# if the question has only one answer, it is a list with one element, else
# answers get appended to that list.
#       question: [answer1, answer2]
relations = {}
for rel in qrels:
    query, answer = str(rel["query-id"]), str(rel["corpus-id"])

    if query not in relations:
        relations[query] = list()
    relations[query].append(answer)

# Flatten the values, because we will need them to extract only the used docs for now.
flattened_answers = []
for ans in relations.values():
    flattened_answers += ans


docs = [a for a in corpus if a["_id"] in flattened_answers]
questions = [q for q in queries if q["_id"] in relations]

print(f"Unique questions - {len(questions)}")
print(f"Answers in total - {len(flattened_answers)}")
print(f"Chunks used for answersing - {len(docs)}")
