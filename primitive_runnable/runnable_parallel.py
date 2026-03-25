import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.schema.runnable import RunnableSequence,RunnableParallel 
load_dotenv()
model = ChatGoogleGenerativeAI(
    model="models/gemini-flash-latest",
    google_api_key=os.getenv("GEMINI_API_KEY")
)
prompt1=PromptTemplate(
    template='Generate a tweet about {topic}',
    input_variables=['topic']
)

prompt2=PromptTemplate(
    template='Generate a Linkden post about {topic}',
    input_variables=['topic']
)

parser=StrOutputParser()

parallel_chain=RunnableParallel({
    'tweet':RunnableSequence(prompt1,model,parser),
    'linkedin':RunnableSequence(prompt2,model,parser)
})

result=parallel_chain.invoke({'topic':'AI'})
print(result['tweet'])
print(result['linkedin'])