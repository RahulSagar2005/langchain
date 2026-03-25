from dotenv import load_dotenv
load_dotenv()
from langchain_core.prompts import PromptTemplate
from langchain.output_parsers import StructuredOutputParser, ResponseSchema
from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace
from langchain_core.exceptions import OutputParserException

# Load model
llm = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    pipeline_kwargs={
        "max_new_tokens": 200,
        "temperature": 0.3
    }
)

model = ChatHuggingFace(llm=llm)

# Schema
schemas = [
    ResponseSchema(name="fact_1", description="Fact 1 about the topic"),
    ResponseSchema(name="fact_2", description="Fact 2 about the topic"),
    ResponseSchema(name="fact_3", description="Fact 3 about the topic"),
]

parser = StructuredOutputParser.from_response_schemas(schemas)

template = PromptTemplate(
    template=(
        "Give 3 facts about the {topic}.\n"
        "Return ONLY valid JSON with ALL required keys.\n"
        "{format_instruction}"
    ),
    input_variables=["topic"],
    partial_variables={
        "format_instruction": parser.get_format_instructions()
    }
)

chain= template | model | parser


try:
    result=chain.invoke({'topic':'black hole'})
    print("\nPARSED OUTPUT:\n", result)
except OutputParserException as e:
    print("\n❌ Parsing failed")
    print(e)



""" IMPORTANT
ADVANTAGE
1 YOU CAN ENFORCE SCHEMA
DISADVANTAGE
2 YOU CAN NOT APPLY DATA VALIDATION
"""
