from dotenv import load_dotenv
load_dotenv()

from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace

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

# 1st prompt → detailed report
template1 = PromptTemplate(
    template="Write a detailed report on {topic}.",
    input_variables=["topic"]
)

# 2nd prompt → summary
template2 = PromptTemplate(
    template="Write a 5-line summary of the following text:\n{text}",
    input_variables=["text"]
)

# Invoke first prompt
prompt1 = template1.invoke({"topic": "black hole"})
result = model.invoke(prompt1)

# Invoke second prompt using output of first
prompt2 = template2.invoke({"text": result.content})
result1 = model.invoke(prompt2)

# Final output
print("SUMMARY:\n")
print(result1.content)
