import regex as re

PAT1 = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

class Tokenizer:
    def __init__(self, vocab:dict[int, bytes], merges:list[tuple[bytes, bytes]], special_tokens:list[str] | None = None):
        self.vocab = vocab.copy()       #{257: b' t', 258: b'he', 259: b' a', 260: b' s', 261: b' w'}
        self.merges = merges.copy()         #[(b' ', b't'), (b'h', b'e'), (b' ', b'a'), (b' ', b's')]
        self.special_tokens = special_tokens.copy() if special_tokens is not None else []
        self.rank =  {idx : val for idx, val in enumerate(self.merges)}


        #用户输入新的特殊标记追加词表
        if vocab:
            max_key = max(self.vocab.keys())
            reversed_vocab = {v:k for k, v in self.vocab.items()}   #建立反向词表便于查询特殊token是否在词表里
        else:
            max_key = -1
            reversed_vocab = {}
        if self.special_tokens:
            for sp_token in self.special_tokens:
                sp_token_bytes = sp_token.encode("utf-8")
                if sp_token_bytes not in reversed_vocab:
                    max_key += 1
                    self.vocab[max_key] = sp_token_bytes
                    reversed_vocab[sp_token_bytes] = max_key

        self.reversed_vocab = reversed_vocab

    
    def encode(self, text:str) -> list[int]:

        #预分词
        pretoken = []
        if self.special_tokens:
            special_tokens_escape = [re.escape(i) for i in sorted(self.special_tokens, key=len, reverse=True)]
            contents = re.split("(" + "|".join(special_tokens_escape) + ")",text)   #['lower lower widest', '<|endoftext|>', 'widest widest']
        else:
            contents = [text]

        for split_content in contents:
            if split_content in self.special_tokens:
                pretoken.append([split_content])
            
            else:
                for match in re.finditer(PAT1,split_content):   #'lower lower widest'
                    word = match.group()    #'lower'
                    byte_sequence = list(bytes([i]) for i in word.encode('utf-8'))  # "low" -> b'low' -> [b'l', b'o', b'w']
                    pretoken.append(byte_sequence)  #[[b'l', b'o', b'w', b'e', b'r'], ['<|endoftext|>'],[b' ', b'w', b'i', b'd', b'e', b's', b't']]
        
        merge_token = []
        for bytes_list in pretoken:
            helper = []
            if len(bytes_list) == 1:    #单token和特殊字节情况
                merge_token.append(bytes_list)
            else:
                for i in range(len(bytes_list)-1):
                    pair = (bytes_list[i], bytes_list[i+1])
                    helper.append(pair)
                merge_token.append(helper)  #[[(b'l', b'o'), (b'o', b'w'), (b'w', b'e'), (b'e', b'r')],['<|endoftext|>']]


        #按序合并
        rank_merge = []
        ranking = {val: idx for idx, val in enumerate(self.merges)}
        for merge_list in merge_token:  #[(l,o),(o,w),(w,e),(e,r)]
            #初始化排序字典可按merge顺序合并
            helper_dict = {}
            for i in merge_list:
                helper_dict[i] = ranking.get(i,-1)  #{(l,o):-1, (o,w):-1, (w,e):2, (e,r):-1}

            #不断合并
            while not all(v == -1 for v in helper_dict.values()):  
                candidates = ((k, v) for k, v in helper_dict.items() if v >= 0)
                large_rank_pair = min(candidates, key=lambda x: x[1])[0]    #(w,e)
                
                rank_token = large_rank_pair[0] + large_rank_pair[1]    #(b'w', b'e') -> b'we',we词典里肯定有对应编码
                idx = merge_list.index(large_rank_pair)
                if idx > 0: #有前pair情况
                    before_new_pair = (merge_list[idx-1][0],rank_token)
                    merge_list[idx-1] = before_new_pair     

                if idx < len(merge_list)-1: #有后pair情况
                    after_new_pair = (rank_token, merge_list[idx+1][1])
                    merge_list[idx+1] = after_new_pair      #[(l,o),(o,we),(w,e),(we,r)]

                if len(merge_list) == 1:    #[(b'lower')]需提前判断不能删除
                    merge_list = [rank_token]
                    break
                del merge_list[idx] #[(l,o),(o,we),(we,r)]
                helper_dict = {}
                for i in merge_list:
                    helper_dict[i] = ranking.get(i,-1)  #{(l,0):-1, (o,we):-1, (we,r):-1}, {(b'low', b'er'):9}这里说明还能合并词典里b'lower'有对应编码
            
            rank_merge.append(merge_list)   #[[(b'low', b'er'), (b'er', b's')],[b'widest'],['<|endoftext|>'],[b'a']]按照代码逻辑尽可能出现以上3种类型

        #编码
        sequence_bytes = []
        encode_code = []
        for merge_list in rank_merge:
            if isinstance(merge_list[0], bytes):
                sequence_bytes.append(merge_list[0])

            if isinstance(merge_list[0], str):
                sequence_bytes.append(merge_list[0].encode('utf-8'))

            if isinstance(merge_list[0], tuple):
                for idx, pair in enumerate(merge_list):
                    if idx == len(merge_list) - 1:
                        sequence_bytes.append(pair[0])
                        sequence_bytes.append(pair[1])
                    else:
                        sequence_bytes.append(pair[0])
        for i in sequence_bytes:
            encode_code.append(self.reversed_vocab[i])

        return encode_code

        

            



