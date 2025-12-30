# ---- LINKED LIST (for posting lists) ----
class LLNode:
    def __init__(self, doc_id):
        self.doc_id = doc_id
        self.next = None

class LinkedList:
    def __init__(self):
        self.head = None

    def insert(self, doc_id):
        new = LLNode(doc_id)
        if not self.head:
            self.head = new
            return
        t = self.head
        while t.next:
            t = t.next
        t.next = new

    def to_list(self):
        out = []
        t = self.head
        while t:
            out.append(t.doc_id)
            t = t.next
        return out


# ---- TRIE (for wildcard search) ----
class TrieNode:
    def __init__(self):
        self.children = {}
        self.end = False

class Trie:
    def __init__(self):
        self.root = TrieNode()

    def insert(self, word):
        n = self.root
        for c in word:
            if c not in n.children:
                n.children[c] = TrieNode()
            n = n.children[c]
        n.end = True

    def prefix_search(self, pre):
        n = self.root
        for c in pre:
            if c not in n.children:
                return []
            n = n.children[c]
        words = []
        self._dfs(n, pre, words)
        return words

    def _dfs(self, node, cur, words):
        if node.end:
            words.append(cur)
        for c, ch in node.children.items():
            self._dfs(ch, cur + c, words)


# ---- BINARY TREE (for dictionary storage demo) ----
class BTNode:
    def __init__(self, word):
        self.word = word
        self.left = None
        self.right = None

class BinaryTree:
    def __init__(self):
        self.root = None

    def insert(self, word):
        if not self.root:
            self.root = BTNode(word)
            return
        self._ins(self.root, word)

    def _ins(self, node, w):
        if w < node.word:
            if not node.left:
                node.left = BTNode(w)
            else:
                self._ins(node.left, w)
        else:
            if not node.right:
                node.right = BTNode(w)
            else:
                self._ins(node.right, w)


# ---- BINARY HEAP (for ranking by score) ----
import heapq
class MinHeap:
    def __init__(self):
        self.h = []

    def push(self, score, doc):
        heapq.heappush(self.h, (-score, doc))  # negative for max ranking

    def sorted(self):
        out = []
        while self.h:
            s, d = heapq.heappop(self.h)
            out.append((d, -s))
        return out
