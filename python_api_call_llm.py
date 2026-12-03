## Considering OpenAI API key is configured in ENV

from openai import OpenAI

client = OpenAI()

response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[
        {
            "role": "user",
            "content": "Explain cloud computing in two sentences."
        }
    ]
)

print(response.choices[0].message.content)
