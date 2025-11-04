import os
from tqdm import tqdm
from bpe_tokenizer import get_encoder

segment = False # 中文分词以词为单位
bpe_token = False # subword
raw_data_path = '../data/utf8_converted/' # 原始训练语料
full_tokenizer = '../cache/vocab_bert_cn_21128.txt' # 选择词库
tokenized_data_path = '../data/data_tokenized/' # tokenized语料存放位置
num_pieces = 300 # 将训练语料分成多少份 

if segment:
    from tokenizations import tokenization_bert_word_level as tokenization_bert
else:
    from tokenizations import tokenization_bert

if bpe_token:
    full_tokenizer = get_encoder(encoder_json, vocab_bpe)
else:
    full_tokenizer = tokenization_bert.BertTokenizer(vocab_file=tokenizer_path)
full_tokenizer.max_len = 999999

def build_files_from_txt_dir_with_mask(raw_data_path, tokenized_data_path, full_tokenizer, num_pieces):
    all_token_ids = [] # 遍历所有小说 txt 文件
    for filename in os.listdir(raw_data_path):
        if filename.endswith('.txt'):
            file_path = os.path.join(raw_data_path, filename)
            print(f"Processing {filename}")

            with open(file_path, 'r', encoding='utf8', errors='ignore') as f:  # 可加 errors='ignore'
                text = f.read().replace('\n', '[SEP]')
                text = re.sub(r'(\[SEP\]\s*){2,}', '[SEP] ', text) # 去除连续 SEP
                tokens = ['[MASK]'] + full_tokenizer.tokenize(text) + ['[CLS]'] # 添加 [MASK] 开头和 [CLS] 结尾
                token_ids = full_tokenizer.convert_tokens_to_ids(tokens)
                all_token_ids.extend(token_ids)
                print(f"Sample tokens: {tokens[:100]} ... {tokens[-100:]}")
    os.makedirs(tokenized_data_path, exist_ok=True)     # 创建输出目录
    total_len = len(all_token_ids) # 均分 token_ids 到 num_pieces 份
    piece_size = total_len // num_pieces
    for i in tqdm(range(num_pieces)):
        start = piece_size * i
        end = total_len if i == num_pieces - 1 else piece_size * (i + 1)
        piece = all_token_ids[start:end]
        out_path = os.path.join(tokenized_data_path, f'tokenized_train_{i}.txt') #  写入 tokenized 文件
        with open(out_path, 'w', encoding='utf8') as f:
            f.write(' '.join(map(str, piece)) + '\n')
    print('Finished processing all files.')

print('building files')
build_files_from_txt_dir_with_mask(raw_data_path=raw_data_path, tokenized_data_path=tokenized_data_path, full_tokenizer=full_tokenizer,num_pieces=num_pieces)
print('files built')

# def build_files(raw_data_path, tokenized_data_path, full_tokenizer, num_pieces): # 如果训练材料是txt在一起不分篇章的话用这个文件
#     with open(raw_data_path, 'r', encoding='utf8') as f:
#         print('reading lines')
#         lines = f.read().replace('\n\n', '[SEP]') # \n\n for doupo
#     len_single = len(lines)
#     if not os.path.exists(tokenized_data_path):
#         os.mkdir(tokenized_data_path)
#     for i in tqdm(range(num_pieces)):
#         single_ids = full_tokenizer.convert_tokens_to_ids(full_tokenizer.tokenize(lines[len_single // num_pieces * i: len_single // num_pieces * (i + 1)]))
#         with open(tokenized_data_path + 'tokenized_train_{}.txt'.format(i), 'w') as f:
#             for id in single_ids[:-1]:
#                 f.write(str(id) + ' ')
#             f.write(str(single_ids[-1]))
#             f.write('\n')
#     print('finish') 