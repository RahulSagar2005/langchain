from langchain_community.document_loaders import WebBaseLoader 
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
load_dotenv()
prompt=PromptTemplate(
    template='Answer the following question-\n {question} from the following {text}',
    input_variables=['question','text']
)
parser=StrOutputParser()
model = ChatGoogleGenerativeAI(
    model="models/gemini-flash-latest",
    google_api_key=os.getenv("GEMINI_API_KEY")
)  

url="https://www.flipkart.com/apple-macbook-air-m2-16-gb-256-gb-ssd-macos-sequoia-mc7x4hn-a/p/itmdc5308fa78421?pid=COMH64PY76CJKBYU&lid=LSTCOMH64PY76CJKBYUOL7TOK&marketplace=FLIPKART&q=macbook+aur&store=6bo%2Fb5g&spotlightTagId=default_BestsellerId_6bo%2Fb5g&srno=s_1_1&otracker=search&otracker1=search&fm=Search&iid=6620a325-0e1a-4221-82d5-e5b2dae21bd2.COMH64PY76CJKBYU.SEARCH&ppt=sp&ppn=sp&ssid=c5u2h7qu1c0000001769953172978&qH=d570f2acf40c8525"
loader=WebBaseLoader(url)
# you can pass as the list of url 
docs=loader.load()

chain=prompt|model|parser
result=chain.invoke({'question':" what is the product we are talking about?",'text':docs[0].page_content})
print(result)

