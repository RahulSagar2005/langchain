import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.schema.runnable import RunnableSequence,RunnableParallel,RunnablePassthrough,RunnableLambda,RunnableBranch
load_dotenv()
model = ChatGoogleGenerativeAI(
    model="models/gemini-flash-latest",
    google_api_key=os.getenv("GEMINI_API_KEY")
) 
prompt1=PromptTemplate(
    template='Write a detailed report on {topic}',
    input_variables=['topic']
)
prompt2=PromptTemplate(
    template='Summarise the following text \n{text}',
    input_variables=['text']
)
parser=StrOutputParser() 
report_gen_chain=prompt1|model|parser
# runnable branch format 

""""
branch_chain=RunnableBranch(
    (condition,runnable),
    default
)
"""
branch_chain=RunnableBranch(
    (lambda x:len(x.split())>2200,prompt2|model|parser),
    RunnablePassthrough()
)
final_chain=report_gen_chain|branch_chain

print(final_chain.invoke({'topic':'Russia vs Ukraine'}))