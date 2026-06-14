
def index_try(documents_1):
    index = {}
    for doc_id, text in documents_1.items(): #this gets the number and the text fromt he doc
        words = text.lower().split()  #lower case and splits everything
    
        for position, word in enumerate(words): #enrumerate basing makes anoter number aging
            if word not in index:
                index[word] = []

            index[word].append([doc_id, position])
    return index


documents = {
    1: "web retrieval web search information",
    2: "search engine web ranking"
}

print(index_try(documents))