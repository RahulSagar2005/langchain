from langchain_core.prompts import PromptTemplate
template = PromptTemplate(
    template="""
You are an AI researcher and educator.

Explain the research paper titled "{paper_input}" in a {style_input} manner.
The explanation length should be {length_input}.

Include:
- The main idea of the paper
- Why it was important
- High-level intuition (no hallucinated equations)
- Simple analogies where helpful

If exact technical details are unavailable, explain the concept at a high level
instead of repeating the title.

Do NOT repeat the title alone.
""",
    input_variables=["paper_input", "style_input", "length_input"],validate_template=True
)

template.save('template.json')