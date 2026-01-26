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
        df = self.index[term].length if term in self.index else 0
        if df == 0:
            return 0
        # Standard smoothed IDF (very common variant)
        return math.log((self.total_docs + 1) / (df + 1))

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
            tf = len(posting.get_positions(doc_id)) / doc_len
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
        
        return self.intersect(self.index[term1], self.index[term2])

    def boolean_or(self, term1, term2):
        term1 = self.simple_stem(term1.lower())
        term2 = self.simple_stem(term2.lower())
        
        list1 = self.index.get(term1, LinkedList())
        list2 = self.index.get(term2, LinkedList())
        
        result = []
        p1 = list1.head
        p2 = list2.head
        
        while p1 or p2:
            if not p1:
                result.append(p2.doc_id)
                p2 = p2.next
            elif not p2:
                result.append(p1.doc_id)
                p1 = p1.next
            elif p1.doc_id < p2.doc_id:
                result.append(p1.doc_id)
                p1 = p1.next
            elif p1.doc_id > p2.doc_id:
                result.append(p2.doc_id)
                p2 = p2.next
            else:
                result.append(p1.doc_id)
                p1 = p1.next
                p2 = p2.next
        return result

    def wildcard_search(self, pattern):
        if pattern.endswith('*'):
            prefix = pattern[:-1]
            return self.trie.prefix_search(prefix)
        return []

    def phrase_search(self, phrase):
        terms = self.normalize(phrase)
        if len(terms) < 2:
            return []

        # Candidate documents (contain all terms)
        candidates = self.index.get(terms[0], LinkedList()).to_list()
        for t in terms[1:]:
            if t not in self.index:
                return []
            list2 = self.index[t].to_list()
            candidates = [d for d in candidates if d in list2]
            if not candidates:
                return []

        result = []
        MAX_GAP = 6   # allow small gaps due to stopword/stemming removal

        for doc_id in candidates:
            pos_lists = [sorted(self.index[t].get_positions(doc_id)) for t in terms]
            
            # Try to find increasing sequence with limited gaps
            ptr = [0] * len(terms)
            while ptr[0] < len(pos_lists[0]):
                current = pos_lists[0][ptr[0]]
                valid = True
                
                for i in range(1, len(terms)):
                    while ptr[i] < len(pos_lists[i]) and pos_lists[i][ptr[i]] < current + 1:
                        ptr[i] += 1
                    
                    if ptr[i] >= len(pos_lists[i]):
                        valid = False
                        break
                    
                    next_p = pos_lists[i][ptr[i]]
                    if next_p - current > MAX_GAP:
                        valid = False
                        break
                    
                    current = next_p
                
                if valid:
                    result.append(doc_id)
                    break  # one match per document
                
                ptr[0] += 1

        return list(set(result))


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
    print("  python and data science")
    print("  py*               (wildcard)")
    print("  python is         (phrase)")
    print("  exit              to quit\n")

    while True:
        query = input("Query > ").strip()
        if not query or query.lower() in ["exit", "quit", "q"]:
            break

        query_lower = query.lower()

        if '*' in query:
            pattern = query.replace(" ", "")
            results = engine.wildcard_search(pattern)
            print("Wildcard matches:", results)
            continue

        # Improved splitting: split on ' and ' or ' or '
        parts = re.split(r'\s+(and|or)\s+', query_lower)

        if len(parts) >= 3 and parts[1] in ('and', 'or'):
            term1 = parts[0].strip()
            op = parts[1]
            term2 = parts[2].strip()

            if op == 'and':
                docs = engine.boolean_and(term1, term2)
                op_label = "AND"
            else:
                docs = engine.boolean_or(term1, term2)
                op_label = "OR"
        else:
            # Treat as phrase or single term
            docs = engine.phrase_search(query)
            if docs:
                op_label = "PHRASE"
            else:
                # fallback to single term
                term = engine.simple_stem(query_lower)
                docs = engine.index.get(term, LinkedList()).to_list()
                op_label = "TERM"

        print(f"Documents ({op_label}): {docs}")

        if docs:
            # Use normalized query terms for ranking
            rank_terms = engine.normalize(query)
            ranked = engine.rank_documents(docs, rank_terms)
            print("\nRanked results (TF-IDF):")
            for doc_id, fname, score in ranked:
                print(f"  {doc_id} | {fname:<20} | score: {score:.4f}")
        else:
            print("No matches.")
        print()