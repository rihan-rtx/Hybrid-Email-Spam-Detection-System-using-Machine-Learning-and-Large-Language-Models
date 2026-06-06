
from openai import OpenAI

def analyze_with_llm(email_text, api_key):
    client = OpenAI(api_key=api_key)

    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[
            {
                "role": "user",
                "content": f'''
                Classify the following email as Spam or Not Spam.

                Also explain why.

                Email:
                {email_text}
                '''
            }
        ]
    )

    return response.choices[0].message.content
