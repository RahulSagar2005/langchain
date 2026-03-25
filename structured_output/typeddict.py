import os
import json
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from typing import TypedDict, Annotated, Optional,Literal,List

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="models/gemini-flash-latest",
    google_api_key=os.getenv("GEMINI_API_KEY")
)

# schema
class Review(TypedDict):
    key_themes: Annotated[List[str], "Key themes discussed in the review"]
    summary: Annotated[str, "A brief summary of the review"]
    sentiment: Annotated[Literal["pos","neg"], "positive, negative, or neutral"]
    pros: Annotated[Optional[List[str]], "Pros mentioned"]
    cons: Annotated[Optional[List[str]], "Cons mentioned"]
    name: Annotated[Optional[str]," Write the name of the reviewer"]

prompt = """
You must respond ONLY in valid JSON with the following schema:

{
  "key_themes": [string],
  "summary": string,
  "sentiment": "positive" | "negative" | "neutral",
  "pros": [string] | null,
  "cons": [string] | null,
  "name: [string] | null

}

Review text:
I recently upgraded to the Samsung Galaxy S24 Ultra, and I must say, it’s an absolute powerhouse! The Snapdragon 8 Gen 3 processor makes everything lightning fast—whether I’m gaming, multitasking, or editing photos. The 5000mAh battery easily lasts a full day even with heavy use, and the 45W fast charging is a lifesaver.

The S-Pen integration is a great touch for note-taking and quick sketches, though I don't use it often. What really blew me away is the 200MP camera—the night mode is stunning, capturing crisp, vibrant images even in low light. Zooming up to 100x actually works well for distant objects, but anything beyond 30x loses quality.

However, the weight and size make it a bit uncomfortable for one-handed use. Also, Samsung’s One UI still comes with bloatware. The $1,300 price tag is also a hard pill to swallow.

Pros:
Insanely powerful processor (great for gaming and productivity)
Stunning 200MP camera with incredible zoom capabilities
Long battery life with fast charging
S-Pen support is unique and useful 

Review by Rahul Sagar
"""

response = model.invoke(prompt)

# Parse JSON
raw = response.content.strip()

# Handle ```json fences if Gemini adds them
if raw.startswith("```"):
    raw = raw[raw.find("{"): raw.rfind("}") + 1]

result: Review = json.loads(raw)


print(result['name'])

