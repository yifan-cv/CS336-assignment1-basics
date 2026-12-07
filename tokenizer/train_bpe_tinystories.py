from efficient_bpe import *
import time
import pickle


def train_bpe(input_path, vocab_size, special_tokens,
              process_nums=16, task_num=32):

    total_start = time.perf_counter()

    # 1. 初始化词表
    vocabulary, vocab_length = init_vocabulary(special_tokens)
    num_merges = vocab_size - vocab_length

    # 2. 文件切分
    start = time.perf_counter()
    task_split = file_splitting(input_path, task_num, special_tokens)
    print(f"文件切分耗时：{time.perf_counter() - start:.4f}s", flush=True)

    # 3. 多进程预分词
    start = time.perf_counter()
    pretoken, byte_merges = processes_pool_construct(
        input_path, PAT1, special_tokens, task_split, process_nums
    )
    print(f"预分词耗时：{time.perf_counter() - start:.4f}s", flush=True)

    # 4. BPE 子词合并
    start = time.perf_counter()
    merges = efficient_merge(pretoken, byte_merges, num_merges)
    print(f"子词合并耗时：{time.perf_counter() - start:.4f}s", flush=True)

    # 5. 更新词表
    vocabulary, vocab_length = update_vocabulary(
        merges, vocabulary, vocab_length
    )

    print(f"训练总耗时：{time.perf_counter() - total_start:.4f}s")
    print(f"实际词表大小：{vocab_length}")

    return vocabulary, merges


if __name__ == "__main__":

    input_path = "/home/coke/cs336/assignment1-basics/data/TinyStoriesV2-GPT4-train.txt"

    vocabulary, merges = train_bpe(
        input_path=input_path,
        vocab_size=10000,
        special_tokens=["<|endoftext|>"],
        process_nums=16,
        task_num=32
    )

    # 6. 序列化保存词表与合并规则
    with open("vocabulary.pkl", "wb") as f:
        pickle.dump(vocabulary, f)

    with open("merges.pkl", "wb") as f:
        pickle.dump(merges, f)

    # 7. 寻找最长 Token
    longest_token = max(vocabulary.values(), key=len)

    print(f"最长 Token：{longest_token}")
    print(f"最长 Token 字节数：{len(longest_token)}")
    print(f"解码结果：{longest_token.decode('utf-8', errors='replace')}")

