import argparse
import json
import os
import glob
from collections import Counter
from tqdm import tqdm
import thulac

def load_corpus(path):
    """加载文本数据，支持目录、单文件txt、json文件"""
    texts = []
    if os.path.isdir(path):
        for file_path in sorted(glob.glob(os.path.join(path, "*.txt"))):
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                txt = f.read().strip()
                if txt:
                    texts.append(txt)
    else:
        ext = os.path.splitext(path)[1].lower()
        if ext == ".json":
            with open(path, 'r', encoding='utf-8') as f:
                texts = json.load(f)
        elif ext == ".txt":
            with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                texts = [f.read()]
        else:
            raise ValueError(f"Unsupported file type: {ext}")
    return texts

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw_data_path', default='../utf8_converted/', type=str, help='原始训练语料')
    parser.add_argument('--vocab_file', default='../tokenized_cache/vocab_processed_30000.txt', type=str, help='生成vocab文件')
    parser.add_argument('--vocab_size', default=30000, type=int, help='词表大小')
    parser.add_argument('--token_level', choices=['word', 'char'], default='word',
                        help='分割级别：word 使用 thulac 分词，char 使用字符级切分')
    args = parser.parse_args()

    # 初始化分词器（仅在 word 模式需要）
    if args.token_level == 'word':
        lac = thulac.thulac(seg_only=True)

    print(f"args:\n{args}")
    print("This script is still slow for large corpus. Grab a coffee.")

    # 读取数据
    lines = load_corpus(args.raw_data_path)

    # 分词并计数
    counter = Counter()
    for line in tqdm(lines):
        if args.token_level == 'word':
            segmented_line = lac.cut(line, text=True)  # word-level
            tokens = segmented_line.split()
        else:  # char-level
            tokens = list(line.strip())  # 每个字符一个 token
        counter.update(tokens)

    # 获取最常用的词/字
    vocab_tokens = [word for word, _ in counter.most_common(args.vocab_size)]

    # 特殊token
    special_tokens = ['[SEP]', '[CLS]', '[MASK]', '[PAD]', '[UNK]']
    vocab = special_tokens + vocab_tokens

    # 写入文件
    with open(args.vocab_file, 'w', encoding='utf-8') as f:
        for word in vocab[:args.vocab_size + len(special_tokens)]:
            f.write(word + '\n')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw_data_path', default='../data/utf8_converted/', type=str, help='原始训练语料')
    parser.add_argument('--vocab_file', default='../tokenized_cache/vocab_processed_30000.txt', type=str, help='生成vocab文件')
    parser.add_argument('--vocab_size', default=30000, type=int, help='词表大小')
    args = parser.parse_args()

    # 分词器
    lac = thulac.thulac(seg_only=True)
    print(f"args:\n{args}")
    print("This script is still slow for large corpus. Grab a coffee.")

    # 读取数据
    lines = load_corpus(args.raw_data_path)

    # 分词并计数
    counter = Counter()
    for line in tqdm(lines):
        segmented_line = lac.cut(line, text=True)
        tokens = segmented_line.split()
        counter.update(tokens)

    # 获取最常用的词
    vocab_tokens = [word for word, _ in counter.most_common(args.vocab_size)]

    # 特殊token
    special_tokens = ['[SEP]', '[CLS]', '[MASK]', '[PAD]', '[UNK]']
    vocab = special_tokens + vocab_tokens

    # 写入文件
    with open(args.vocab_file, 'w', encoding='utf-8') as f:
        for word in vocab[:args.vocab_size + len(special_tokens)]:
            f.write(word + '\n')

#from keras.preprocessing.text import Tokenizer
# def main_pre():
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--raw_data_path', default='../data/train.json', type=str, required=False, help='原始训练语料')
#     parser.add_argument('--vocab_file', default='vocab_processed_file_xxx.txt', type=str, required=False, help='生成vocab链接')
#     parser.add_argument('--vocab_size', default=50000, type=int, required=False, help='词表大小')
#     args = parser.parse_args()

#     lac = thulac.thulac(seg_only=True)
#     tokenizer = Tokenizer(num_words=args.vocab_size)
#     print('args:\n' + args.__repr__())
#     print('This script is extremely slow especially for large corpus. Take a break.')

#     f = open(args.raw_data_path, 'r')
#     lines = json.load(f)
#     for i, line in enumerate(tqdm(lines)):
#         lines[i] = lac.cut(line, text=True)

#     tokenizer.fit_on_texts(lines)
#     vocab = list(tokenizer.index_word.values())
#     pre = ['[SEP]', '[CLS]', '[MASK]', '[PAD]', '[UNK]']
#     vocab = pre + vocab
#     with open(args.vocab_file, 'w') as f:
#         for word in vocab[:args.vocab_size + 5]:
#             f.write(word + '\n')


if __name__ == "__main__":
    main()
