from langchain_huggingface import HuggingFacePipeline

llm = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    pipeline_kwargs={
        "temperature": 0.3,
        "max_new_tokens": 50,
        "do_sample": True
    }
)

prompt = """<|system|>
You are a helpful assistant.
<|user|>
What is the capital of kerala?
<|assistant|>
"""

result = llm.invoke(prompt)
print(result)
