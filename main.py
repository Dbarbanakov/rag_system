from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI()
model = "gpt-6-luna"


query = "How did Albert Einstein help humanity?"
# query = "Explain the Theory of Relativity?"
# query = "Who is Aryabhata?"
# query = 'What happened on 25th of december 2021?'
# query = "What is the future of the Universe?"
# query = "How did life appear on Earth?"


# response = client.responses.create(
#     model=model, input=input
# )

# print(response.output_text)
