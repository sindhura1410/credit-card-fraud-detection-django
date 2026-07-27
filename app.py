from collections import deque
def word_ladder(begin, end, wordList):
    wordSet = set(wordList)
    q = deque([(begin, 1)])
    while q:
        word, level = q.popleft()
        if word == end:
            return level
        for i in range(len(word)):
            for c in "abcdefghijklmnopqrstuvwxyz":
                new = word[:i] + c + word[i+1:]
                if new in wordSet:
                    wordSet.remove(new)
                    q.append((new, level+1))
    return 0
print(word_ladder("hit","cog",["hot","dot","dog","lot","log","cog"]))
