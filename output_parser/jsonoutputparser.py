from dotenv import load_dotenv
load_dotenv()

from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace
from langchain_core.output_parsers import JsonOutputParser
# Load Hugging Face model via pipeline
llm = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    pipeline_kwargs={
        "max_new_tokens": 300,
        "temperature": 0.5
    }
)

# Wrap pipeline with ChatHuggingFace
model = ChatHuggingFace(llm=llm)
parser=JsonOutputParser()
template=PromptTemplate(
    template='Give me 5 fact about {topic} \n {format_instruction}',
    input_variables=['topic'],
    partial_variables={'format_instruction':parser.get_format_instructions()}
)

""" prompt=template.invoke({})
result=model.invoke(prompt)

final_result=parser.parse(result.content)
print(final_result)
print(type(final_result))

---Note---
we cannot enforce schema on jason parser it internally decided by llm 
"""
chain=template | model| parser
result=chain.invoke({'topic':'black hole'})
print(result)