import os

words = ["place","red","in","A","zero","now","set","white","with","P","two"]

for w in words:
    path = f"dataset/{w}"
    count = len(os.listdir(path))
    print(f"{w}: {count} images")
