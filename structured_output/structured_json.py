import os
import json
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from typing import Optional, List, Literal
from pydantic import BaseModel, Field

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="models/gemini-flash-latest",
    google_api_key=os.getenv("GEMINI_API_KEY")
)

#json schema
json_schema = {
  "title": "Review",
  "type": "object",
  "properties": {
    "key_themes": {
      "type": "array",
      "items": {
        "type": "string"
      },
      "description": "Write down all the key themes discussed in the review in a list"
    },
    "summary": {
      "type": "string",
      "description": "A brief summary of the review"
    },
    "sentiment": {
      "type": "string",
      "enum": ["pos", "neg"],
      "description": "Return sentiment of the review either negative, positive or neutral"
    },
    "pros": {
      "type": ["array", "null"],
      "items": {
        "type": "string"
      },
      "description": "Write down all the pros inside a list"
    },
    "cons": {
      "type": ["array", "null"],
      "items": {
        "type": "string"
      },
      "description": "Write down all the cons inside a list"
    },
    "name": {
      "type": ["string", "null"],
      "description": "Write the name of the reviewer"
    }
  },
  "required": ["key_themes", "summary", "sentiment"]
}


structured_model = model.with_structured_output(json_schema)

prompt = """
Return ONLY valid JSON. Do not include explanations or markdown.

Schema:
{
  "key_themes": [string],
  "summary": string,
  "sentiment": "pos" | "neg" ,
  "pros": [string] | null,
  "cons": [string] | null,
  "name": string | null
}

Review:
I recently upgraded to the Samsung Galaxy S24 Ultra, and I must say, it’s an absolute powerhouse!
The Snapdragon 8 Gen 3 processor is extremely fast, the battery lasts all day, and the camera
is outstanding. However, the phone is bulky, One UI has bloatware, and the price is very high.

Review by Rahul Sagar
"""

response = model.invoke(prompt)

# --- SAFE JSON PARSING (Gemini) ---
raw = response.content.strip()

if raw.startswith("```"):
    raw = raw[raw.find("{"): raw.rfind("}") + 1]

result = json.loads(raw)


print(result.name)
print(result.sentiment)
