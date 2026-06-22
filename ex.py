def index_try(documents_1):
    index = {}

    for doc_id, text in documents_1.items():
        words = text.lower().split()

        for position, word in enumerate(words):
            if word not in index:
                index[word] = []

            index[word].append([doc_id, position])

    return index


def search(index, query):
    query = query.lower()

    if query not in index:
        return set()

    results = index[query]

    doc_ids = set()

    for doc_id, position in results:
        doc_ids.add(doc_id)

    return doc_ids


documents = {
    1: "web retrieval web search information",
    2: "search engine web ranking",
    3: "python code can build a small search engine",
}

index = index_try(documents)

print(search(index, "web"))
print(search(index, "search"))
print(search(index, "python"))