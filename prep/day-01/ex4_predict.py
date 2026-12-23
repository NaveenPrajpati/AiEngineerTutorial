"""Exercise 4 — predict, then run.

For each snippet: write your prediction in the PREDICTION comment BEFORE running.
Then run the file. For every one you got wrong, write WHY in the WHY comment.
"""

# 1
s = "hi"
s2 = s
s += "!"
print(1, s, s2)
# PREDICTION: 1, hi!, hi
# WHY (if wrong):

# 2
x = [1, 2]
y = [x, x]
x.append(3)
print(2, y)
# PREDICTION: 2, [[1,2,3],[1,2,3]]
# WHY (if wrong):

# 3
d = dict.fromkeys(["a", "b"], [])
d["a"].append(1)
print(3, d)
# PREDICTION:3 {"a":[1],"b":[]}
# WHY (if wrong):so we create dict for give given keys and provide empty array for all keys and append 1 in value of key then why 'b':[1]

# 4
t = (1, [2, 3])
t[1].append(4)
print(4, t)
# PREDICTION:4 (1,[2,3,4])
# WHY (if wrong):


# 5
def change(lst, n):
    lst.append(n)
    lst = [0]
    n += 1
    return lst, n


nums = [9]
count = 5
print(5, change(nums, count), nums, count)
# PREDICTION: 5 ,( [0] , 6) , [0] , 5
# WHY (if wrong): dont under stand why nums is [9 ,5] why not [0]

# 6
a = [1, 2, 3]
b = a[:]
print(6, a == b, a is b, a[0] is b[0])
# PREDICTION: 6 , True , False , False
# WHY (if wrong): dont understand why last one not False

# 7 (hard — interview favourite)
t = (1, [2])
try:
    t[1] += [3]
except TypeError as e:
    print(7, "error:", e)
print(7, t)
# PREDICTION: 7 (1,[2,3])
# WHY (if wrong):dont understand why it is giving both correct answer and error together
