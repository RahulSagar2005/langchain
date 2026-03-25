from langchain_community.document_loaders import PyPDFLoader 
loader=PyPDFLoader('dl-curriculum.pdf')
docs=loader.load()
#print(docs)
print(len(docs))
print(docs[0].page_content)
print(docs[1].metadata)
# for further information please refer this link 
" https://docs.langchain.com/oss/python/langchain/overview " 