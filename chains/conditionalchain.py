import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser 
from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace
from langchain_core.output_parsers import PydanticOutputParser
from langchain.schema.runnable import RunnableParallel, RunnableBranch, RunnableLambda
from pydantic import BaseModel,Field
from typing import Literal
load_dotenv()
model1 = ChatGoogleGenerativeAI(
    model="models/gemini-flash-latest",
    google_api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.5
) 
parser=StrOutputParser()
class Feedback(BaseModel):
    sentiment: Literal['positive','negative']= Field(description='Give the sentiment of the feedback')
parser2=PydanticOutputParser(pydantic_object=Feedback)

prompt1=PromptTemplate(
    template='Classify the sentiment of the following feedback into positive or negative \n {feedback} \n {format_instruction}',
    input_variables=['feedback'],
    partial_variables={'format_instruction':parser2.get_format_instructions()}
)
prompt2=PromptTemplate(
    template='Write an appropriate response to this positive feedback \n {feedback}',
    input_variables=['feedback']
)
prompt3=PromptTemplate(
    template='Write an appropriate response to this negative feedback \n {feedback}',
    input_variables=['feedback']
)
classifier_chain=prompt1|model1|parser2
branch_chain=RunnableBranch(
    (lambda x:x.sentiment=='positive',prompt2|model1|parser),
    (lambda x:x.sentiment=='negative',prompt3|model1|parser),
    RunnableLambda(lambda x: "Could not found sentiment")
)
chain=classifier_chain | branch_chain 
print(chain.invoke({'feedback':'This is a wonderful phone'}))
chain.get_graph().print_ascii()