# structures.py

# ---- LINKED LIST (for posting lists) ----
class LLNode:
    def __init__(self, doc_id, positions=None):
        self.doc_id = doc_id
        self.positions = positions if positions is not None else []
        self.next = None


class LinkedList:
    def __init__(self):
        self.head = None
        self.length = 0

    def insert(self, doc_id, positions=None):
        new_node = LLNode(doc_id, positions)
        
        # Keep sorted by doc_id
        if not self.head or self.head.doc_id > doc_id:
            new_node.next = self.head
            self.head = new_node
            self.length += 1
            return

        current = self.head
        while current.next and current.next.doc_id < doc_id:
            current = current.next

        new_node.next = current.next
        current.next = new_node
        self.length += 1

    def to_list(self):
        result = []
        current = self.head
        while current:
            result.append(current.doc_id)
            current = current.next
        return result

    def get_positions(self, doc_id):
        current = self.head
        while current:
            if current.doc_id == doc_id:
                return current.positions
            current = current.next
        return []


# ---- TRIE (for wildcard / prefix search) ----
class TrieNode:
    def __init__(self):
        self.children = {}
        self.end = False


class Trie:
    def __init__(self):
        self.root = TrieNode()

    def insert(self, word):
        node = self.root
        for char in word:
            if char not in node.children:
                node.children[char] = TrieNode()
            node = node.children[char]
        node.end = True

    def prefix_search(self, prefix):
        node = self.root
        for char in prefix:
            if char not in node.children:
                return []
            node = node.children[char]
        
        words = []
        self._collect(node, prefix, words)
        return words

    def _collect(self, node, current, words):
        if node.end:
            words.append(current)
        for char, child in node.children.items():
            self._collect(child, current + char, words)


# ---- BINARY HEAP (for ranking) ----
import heapq


class MaxHeap:
    def __init__(self):
        self.heap = []

    def push(self, score, doc_id, filename):
        # Use negative score to turn min-heap into max-heap
        heapq.heappush(self.heap, (-score, doc_id, filename))

    def pop_all_sorted(self):
        result = []
        while self.heap:
            neg_score, doc_id, filename = heapq.heappop(self.heap)
            result.append((doc_id, filename, -neg_score))
        return result