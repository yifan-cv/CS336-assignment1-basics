# import pickle

# # 加载词表
# with open(r"/home/coke/cs336/assignment1-basics/tokenizer/tinystories/vocabulary.pkl", "rb") as f:
#     vocabulary = pickle.load(f)

# # 加载合并规则
# with open(r"/home/coke/cs336/assignment1-basics/tokenizer/tinystories/merges.pkl", "rb") as f:
#     merges = pickle.load(f)

# # 查看词表中前20个训练生成的Token
# print(dict(list(vocabulary.items())[257:277]))

# # 查看前20条合并规则
# print(merges[:20])



import regex as re

special_tokens = ["<|endoftext|>"]
text = "lower lower widest<|endoftext|>widest widest"
PAT1 = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

special_tokens_escape = [re.escape(i) for i in special_tokens]
contents = re.split(
    "(" + "|".join(special_tokens_escape) + ")",
    text
)

pretoken = []
for split_content in contents:
    if split_content in special_tokens:
        pretoken.append([split_content])
    else:
        for match in re.finditer(PAT1, split_content):
            word = match.group()    # "low"
            byte_sequence = list(bytes([i]) for i in word.encode('utf-8'))
            pretoken.append(byte_sequence)

# print(pretoken)

merge_token = []
for bytes_list in pretoken:
    helper = []
    if bytes_list[0] in special_tokens:
        merge_token.append([bytes_list[0]])
    else:
        for i in range(len(bytes_list)-1):
            pair = (bytes_list[i], bytes_list[i+1])
            helper.append(pair)
        merge_token.append(helper)
print(merge_token)