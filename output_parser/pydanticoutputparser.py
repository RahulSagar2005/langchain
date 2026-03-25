from dotenv import load_dotenv
load_dotenv()
import os
from langchain_core.prompts import PromptTemplate
from langchain.output_parsers import PydanticOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.exceptions import OutputParserException
from pydantic import BaseModel, Field

# -------------------- GEMINI MODEL --------------------
model = ChatGoogleGenerativeAI(
    model="models/gemini-flash-latest",
    google_api_key=os.getenv("GEMINI_API_KEY")
)

# -------------------- PYDANTIC SCHEMA --------------------
class Person(BaseModel):
    name: str = Field(description="Name of the person")
    age: int = Field(description="Age of the person")
    city: str = Field(description="City the person belongs to")

# -------------------- OUTPUT PARSER --------------------
parser = PydanticOutputParser(pydantic_object=Person)

# -------------------- PROMPT TEMPLATE --------------------
template = PromptTemplate(
    template=(
        "Generate the name, age, and city of a fictional {place} person.\n"
        "Return ONLY valid JSON.\n"
        "{format_instructions}"
    ),
    input_variables=["place"],
    partial_variables={
        "format_instructions": parser.get_format_instructions()
    }
)

# -------------------- INVOKE MODEL --------------------
prompt = template.invoke({"place": "Indian"})
result = model.invoke(prompt)

print("RAW OUTPUT:\n", result.content)

# -------------------- PARSE SAFELY --------------------
try:
    final_result = parser.parse(result.content)
    print("\nPARSED OUTPUT:\n", final_result)
    print("TYPE:", type(final_result))

except OutputParserException as e:
    print("\n❌ Parsing failed")
    print(e)
