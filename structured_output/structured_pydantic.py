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

# Pydantic schema
class Review(BaseModel):
    key_themes: List[str] = Field(
        description="Key themes discussed in the review"
    )
    summary: str = Field(
        description="A brief summary of the review"
    )
    sentiment: Literal["pos", "neg"] = Field(
        description="Overall sentiment of the review"
    )
    pros: Optional[List[str]] = Field(
        default=None, description="Pros mentioned"
    )
    cons: Optional[List[str]] = Field(
        default=None, description="Cons mentioned"
    )
    name: Optional[str] = Field(
        default=None, description="Name of the reviewer"
    )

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

data = json.loads(raw)

# ✅ Apply Pydantic validation
result = Review.model_validate(data)

print(result.name)
print(result.sentiment)
