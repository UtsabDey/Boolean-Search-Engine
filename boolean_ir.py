# boolean_ir.py

import os
import re
import math
import pickle
from collections import defaultdict
from structures import LinkedList, Trie, MaxHeap


class BooleanIR:
    def __init__(self, index_file="index.pkl"):
        self.index_file = index_file
        self.index = {}               # term → LinkedList of postings
        self.docs = {}                # doc_id → filename
        self.doc_lengths = {}         # doc_id → number of terms (after norm)
        self.total_docs = 0
        self.trie = Trie()
        self.stop_words = {
            "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
            "has", "have", "he", "in", "is", "it", "its", "of", "on", "that",
            "the", "to", "was", "were", "will", "with"
        }

    def simple_stem(self, word):
        """Very basic suffix-based stemmer"""
        if len(word) < 4:
            return word
        if word.endswith("ing"):
            return word[:-3]
        if word.endswith("ed"):
            return word[:-2]
        if word.endswith("es"):
            return word[:-2]
        if word.endswith("s"):
            return word[:-1]
        return word

    def normalize(self, text):
        text = re.sub(r'[^a-z\s]', '', text.lower())
        tokens = text.split()
        tokens = [self.simple_stem(w) for w in tokens if w not in self.stop_words]
        return tokens

    def add_document(self, doc_id, filename, content):
        self.docs[doc_id] = filename
        tokens = self.normalize(content)
        self.doc_lengths[doc_id] = len(tokens)

        term_positions = defaultdict(list)
        for pos, term in enumerate(tokens):
            term_positions[term].append(pos)

        for term, positions in term_positions.items():
            if term not in self.index:
                self.index[term] = LinkedList()
                self.trie.insert(term)
            self.index[term].insert(doc_id, positions)

    def build_from_folder(self, folder_path):
        if os.path.exists(self.index_file):
            print("Loading existing index...")
            self.load_index()
            return

        print("Building new index...")
        txt_files = [f for f in os.listdir(folder_path) if f.lower().endswith('.txt')]
        
        for i, filename in enumerate(txt_files, 1):
            doc_id = str(i)
            filepath = os.path.join(folder_path, filename)
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()
            self.add_document(doc_id, filename, content)

        self.total_docs = len(self.docs)
        self.save_index()
        print(f"Indexing complete. {self.total_docs} documents indexed.")

    def save_index(self):
        data = {
            'index': self.index,
            'docs': self.docs,
            'doc_lengths': self.doc_lengths,
            'total_docs': self.total_docs
        }
        with open(self.index_file, 'wb') as f:
            pickle.dump(data, f)
        print("Index saved.")

    def load_index(self):
        with open(self.index_file, 'rb') as f:
            data = pickle.load(f)
        
        self.index = data['index']
        self.docs = data['docs']
        self.doc_lengths = data.get('doc_lengths', {})
        self.total_docs = data.get('total_docs', len(self.docs))

        # Rebuild trie
        self.trie = Trie()
        for term in self.index:
            self.trie.insert(term)

    def get_idf(self, term):
        if term not in self.index:
            return 0
        df = self.index[term].length
        if df == 0:
            return 0
        return math.log((self.total_docs + 1) / (df + 1)) + 1  # smoothed IDF

    def tf_idf_score(self, doc_id, terms):
        if doc_id not in self.doc_lengths or self.doc_lengths[doc_id] == 0:
            return 0.0
        
        score = 0.0
        doc_len = self.doc_lengths[doc_id]
        
        for term in terms:
            term = self.simple_stem(term.lower())
            if term not in self.index:
                continue
            posting = self.index[term]
            if doc_id not in posting.to_list():
                continue
            tf = posting.get_positions(doc_id).__len__() / doc_len
            idf = self.get_idf(term)
            score += tf * idf
        
        return score

    def rank_documents(self, doc_ids, query_terms):
        heap = MaxHeap()
        for doc_id in doc_ids:
            score = self.tf_idf_score(doc_id, query_terms)
            if score > 0:
                heap.push(score, doc_id, self.docs.get(doc_id, "unknown"))
        return heap.pop_all_sorted()

    def intersect(self, list1, list2):
        """Optimized intersection (merge) of two sorted posting lists"""
        result = []
        i = j = 0
        p1 = list1.head
        p2 = list2.head
        
        while p1 and p2:
            if p1.doc_id == p2.doc_id:
                result.append(p1.doc_id)
                p1 = p1.next
                p2 = p2.next
            elif p1.doc_id < p2.doc_id:
                p1 = p1.next
            else:
                p2 = p2.next
        return result

    def boolean_and(self, term1, term2):
        term1 = self.simple_stem(term1.lower())
        term2 = self.simple_stem(term2.lower())
        
        if term1 not in self.index or term2 not in self.index:
            return []
        
        list1 = self.index[term1]
        list2 = self.index[term2]
        
        return self.intersect(list1, list2)

    def boolean_or(self, term1, term2):
        term1 = self.simple_stem(term1.lower())
        term2 = self.simple_stem(term2.lower())
        
        docs1 = self.index.get(term1, LinkedList()).to_list()
        docs2 = self.index.get(term2, LinkedList()).to_list()
        
        return sorted(set(docs1 + docs2))

    def wildcard_search(self, pattern):
        # Very basic prefix wildcard for now (e.g. "py*")
        if pattern.endswith('*'):
            prefix = pattern[:-1]
            return self.trie.prefix_search(prefix)
        return []

    def phrase_search(self, phrase):
        # Normalize phrase exactly like documents
        terms = self.normalize(phrase)

        if len(terms) < 2:
            return []

        # Step 1: intersect posting lists (candidate documents)
        candidates = self.index.get(terms[0], LinkedList())
        for t in terms[1:]:
            if t not in self.index:
                return []
            candidates = self.intersect(candidates, self.index[t])
            if not candidates:
                return []

        # Step 2: check positional ordering
        result = []
        for doc_id in candidates:
            positions_lists = [
                self.index[t].get_positions(doc_id) for t in terms
            ]

            for start_pos in positions_lists[0]:
                match = True
                for i in range(1, len(terms)):
                    if (start_pos + i) not in positions_lists[i]:
                        match = False
                        break
                if match:
                    result.append(doc_id)
                    break

        return result


# ────────────────────────────────────────────────
#                   MAIN / CLI
# ────────────────────────────────────────────────

if __name__ == "__main__":
    engine = BooleanIR()

    # Change this path to your documents folder
    DOCS_FOLDER = "docs"

    engine.build_from_folder(DOCS_FOLDER)

    print("\nMini Boolean IR System ready.")
    print("Examples:")
    print("  python and data")
    print("  python or laravel")
    print("  py*          (wildcard)")
    print("  python is    (phrase)")
    print("  exit         to quit\n")

    while True:
        query = input("Query > ").strip()
        if not query or query.lower() in ["exit", "quit", "q"]:
            break

        query_lower = query.lower()

        if '*' in query:
            results = engine.wildcard_search(query.replace(" ", ""))
            print("Wildcard matches:", results)
            continue

        if " " in query and not (" and " in query_lower or " or " in query_lower):
            # treat as phrase
            docs = engine.phrase_search(query)
            print(f"Phrase '{query}' found in documents:", docs)
            ranked = engine.rank_documents(docs, query.split())
            print("Ranked:", ranked)
            continue

        # Boolean query (very naive parser)
        parts = query_lower.split()
        if "and" in parts:
            idx = parts.index("and")
            term1 = " ".join(parts[:idx])
            term2 = " ".join(parts[idx+1:])
            docs = engine.boolean_and(term1, term2)
            op = "AND"
        elif "or" in parts:
            idx = parts.index("or")
            term1 = " ".join(parts[:idx])
            term2 = " ".join(parts[idx+1:])
            docs = engine.boolean_or(term1, term2)
            op = "OR"
        else:
            # single term
            term = engine.simple_stem(query_lower)
            docs = engine.index.get(term, LinkedList()).to_list()
            op = "TERM"

        print(f"Documents ({op}):", docs)

        if docs:
            ranked = engine.rank_documents(docs, query.split())
            print("\nRanked results (TF-IDF):")
            for doc_id, fname, score in ranked:
                print(f"  {doc_id} | {fname:<20} | score: {score:.4f}")
        else:
            print("No matches.")
        print()