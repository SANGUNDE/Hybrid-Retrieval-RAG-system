from langchain_ollama import ChatOllama, OllamaEmbeddings

chat_model = ChatOllama(model="qwen2.5:0.5b", temperature=0)
embedding_model = OllamaEmbeddings(model="bge-m3")
