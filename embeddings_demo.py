from openai import OpenAI

client = OpenAI()

response = client.embeddings.create(
    model="text-embedding-3-small",
    input="Database connection timeout"
)

vector = response.data[0].embedding

print(len(vector))
print(vector[:5])
