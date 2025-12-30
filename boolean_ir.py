import os, re
from structures import LinkedList, Trie, BinaryTree, MinHeap

class BooleanIR:
    def __init__(self):
        self.index = {}        # word → posting list (Linked List)
        self.docs = {}         # docID → filename
        self.trie = Trie()
        self.dict_tree = BinaryTree()

        # small stop list (simple for beginner)
        self.stop = {"is","a","for","and","the","it","of","to","in","but"}

    def norm(self, text):
        text = re.sub(r'[^a-z\s]', '', text.lower())
        return [w for w in text.split() if w not in self.stop]

    def add_doc(self, doc_id, name, text):
        self.docs[doc_id] = name
        words = self.norm(text)
        for w in words:
            if w not in self.index:
                self.index[w] = LinkedList()
                self.trie.insert(w)
                self.dict_tree.insert(w)
            self.index[w].insert(doc_id)

    def build(self, folder):
        files = [f for f in os.listdir(folder) if f.endswith(".txt")]
        for i, fn in enumerate(files):
            with open(folder + "/" + fn) as f:
                self.add_doc(str(i+1), fn, f.read())
        print("Indexing done.")

    # AND query
    def AND(self, w1, w2):
        l1 = self.index.get(w1.lower(), LinkedList()).to_list()
        l2 = self.index.get(w2.lower(), LinkedList()).to_list()
        return set(l1) & set(l2)

    # OR query
    def OR(self, w1, w2):
        l1 = self.index.get(w1.lower(), LinkedList()).to_list()
        l2 = self.index.get(w2.lower(), LinkedList()).to_list()
        return set(l1) | set(l2)

    # Wildcard like "py*"
    def wildcard(self, pre):
        return self.trie.prefix_search(pre.lower())

    # Rank docs by term count using heap
    def rank(self, doc_set, terms):
        heap = MinHeap()
        for d in doc_set:
            text = open("docs/"+self.docs[d]).read().lower()
            score = sum(text.count(t.lower()) for t in terms)
            heap.push(score, self.docs[d])
        return heap.sorted()


# ---- RUN ----
engine = BooleanIR()
engine.build("docs")

q = input("Search: ")

# detect query type
if "and" in q:
    a,b = q.split("and")
    r = engine.AND(a.strip(), b.strip())
    print("Matched docs:", r)
    print("Rank:", engine.rank(r, [a,b]))

elif "or" in q:
    a,b = q.split("or")
    r = engine.OR(a.strip(), b.strip())
    print("Matched docs:", r)
    print("Rank:", engine.rank(r, [a,b]))

else:
    # maybe wildcard
    if q.endswith("*"):
        print("Words found:", engine.wildcard(q[:-1]))
    else:
        # single term search
        r = set(engine.index.get(q.lower(), LinkedList()).to_list())
        print("Matched docs:", r)
        print("Rank:", engine.rank(r, [q]))
