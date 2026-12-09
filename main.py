from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI()
model = "gpt-6-luna"

response = client.responses.create(
    model=model, input="Hi, I am about to do my first git commit!"
)

print(response.output_text)
