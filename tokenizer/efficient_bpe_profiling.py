from efficient_bpe import *
import time

special_tokens = ["<|endoftext|>"]


def efficient_bpe_profiling(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    process_nums: int = 8,
    task_num: int = 16,
    **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:

    vocabulary, vocab_length = init_vocabulary(special_tokens)
    num_merges = vocab_size - vocab_length

    PAT1 = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

    # 1. 文件切分
    split_start_time = time.perf_counter()

    task_split = file_splitting(
        input_path, task_num, special_tokens
    )

    split_end_time = time.perf_counter()

    # 2. 多进程预分词 + 初始 Pair 频次统计 + 聚合
    pretoken_start_time = time.perf_counter()

    pretoken, byte_merges = processes_pool_construct(
        input_path,
        PAT1,
        special_tokens,
        task_split,
        process_nums
    )

    pretoken_end_time = time.perf_counter()

    # 3. 增量 Merge
    merges_start_time = time.perf_counter()

    merges = efficient_merge(
        pretoken, byte_merges, num_merges
    )

    merges_end_time = time.perf_counter()

    # 4. 更新词表
    vocab_start_time = time.perf_counter()

    vocabulary, vocab_length = update_vocabulary(
        merges, vocabulary, vocab_length
    )

    vocab_end_time = time.perf_counter()

    # 耗时统计
    split_time = split_end_time - split_start_time
    pretoken_time = pretoken_end_time - pretoken_start_time
    merges_time = merges_end_time - merges_start_time
    vocab_time = vocab_end_time - vocab_start_time

    print("=" * 50)
    print(f"CPU 逻辑核心数：{os.cpu_count()}")
    print(f"工作进程数量：{process_nums}")
    print(f"计划任务数量：{task_num}")
    print(f"实际任务数量：{len(task_split) - 1}")
    print(f"目标词表大小：{vocab_size}")
    print(f"实际词表大小：{vocab_length}")
    print("-" * 50)
    print(f"文件切分所用时间：{split_time:.4f}s")
    print(f"多进程预分词所用时间：{pretoken_time:.4f}s")
    print(f"切分 + 预分词总时间：{split_time + pretoken_time:.4f}s")
    print(f"子词合并所用时间：{merges_time:.4f}s")
    print(f"词表更新所用时间：{vocab_time:.4f}s")

    return vocabulary, merges


# 数据集1：corpus.en
input_path1 = r"/home/coke/cs336/assignment1-basics/tests/fixtures/corpus.en"

# 数据集2：TinyStories Validation
input_path2 = r"/home/coke/cs336/assignment1-basics/data/TinyStoriesV2-GPT4-valid.txt"


if __name__ == "__main__":

    total_efficient_bpe_start = time.perf_counter()

    vocabulary, merges = efficient_bpe_profiling(
        input_path2,
        vocab_size=5000,
        special_tokens=special_tokens,
        process_nums=18,
        task_num=32
    )

    total_efficient_bpe_end = time.perf_counter()

    total_time = (
        total_efficient_bpe_end - total_efficient_bpe_start
    )

    print(f"全部耗时统计：{total_time:.4f}s")
    print("=" * 50)