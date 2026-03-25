from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

# Chat prompt template
chat_template = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful customer support agent"),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{query}")
])

# Load chat history from file
chat_history = []

with open("chatbot\chat_history.txt") as f:
    chat_history.extend(f.readlines())

print(chat_history)

prompt=chat_template.invoke({'chat_history':chat_history,'query':'Where is my refund'})
print(prompt)