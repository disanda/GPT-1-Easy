import torch
import torch.nn.functional as F
import os
import argparse
from tqdm import trange
import transformers_4_20_1 as transformers
from transformers_4_20_1 import GPT2LMHeadModel, PreTrainedTokenizerFast

def top_k_top_p_filtering(logits, top_k=0, top_p=0.0, filter_value=-float('Inf')):
    """ Filter a distribution of logits using top-k and/or nucleus (top-p) filtering
        Args:
            logits: logits distribution shape (vocabulary size)
            top_k > 0: keep only top k tokens with highest probability (top-k filtering).
            top_p > 0.0: keep the top tokens with cumulative probability >= top_p (nucleus filtering).
                Nucleus filtering is described in Holtzman et al. (http://arxiv.org/abs/1904.09751)
        From: https://gist.github.com/thomwolf/1a5a29f6962089e871b94cbd09daf317
    """
    assert logits.dim() == 1  # batch size 1 for now - could be updated for more but the code would be less clear
    top_k = min(top_k, logits.size(-1))  # Safety check
    if top_k > 0:
        # Remove all tokens with a probability less than the last token of the top-k
        indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
        logits[indices_to_remove] = filter_value

    if top_p > 0.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

        # Remove tokens with cumulative probability above the threshold
        sorted_indices_to_remove = cumulative_probs > top_p
        # Shift the indices to the right to keep also the first token above the threshold
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0

        indices_to_remove = sorted_indices[sorted_indices_to_remove]
        logits[indices_to_remove] = filter_value
    return logits

def sample_sequence(model, context, length, n_ctx, tokenizer, temperature=1.0, top_k=30, top_p=0.0, repetition_penalty=1.0, device='cpu'):
    context = torch.tensor(context, dtype=torch.long, device=device)
    generated = context.unsqueeze(0)
    with torch.no_grad():
        for _ in trange(length):
            inputs = {'input_ids': generated[0][-(n_ctx - 1):].unsqueeze(0)}
            outputs = model(**inputs)  # Note: we could also use 'past' with GPT-2/Transfo-XL/XLNet (cached hidden-states)
            next_token_logits = outputs[0][0, -1, :]
            for id in set(generated):
                next_token_logits[id] /= repetition_penalty
            next_token_logits = next_token_logits / temperature
            next_token_logits[tokenizer.convert_tokens_to_ids('[UNK]')] = -float('Inf')
            filtered_logits = top_k_top_p_filtering(next_token_logits, top_k=top_k, top_p=top_p)
            next_token = torch.multinomial(F.softmax(filtered_logits, dim=-1), num_samples=1)
            generated = torch.cat((generated, next_token.unsqueeze(0)), dim=1)
    return generated.tolist()[0]

def fast_sample_sequence(model, context, length, temperature=1.0, top_k=30, top_p=0.0, device='cpu'):
    inputs = torch.LongTensor(context).view(1, -1).to(device)# 将context 转成 Tensor，shape=[1, seq_len]；
    if len(context) > 1:
        outputs = model(inputs[:, :-1])  # 不传 past
        past = outputs.past_key_values # past_key_values=((k1,v1),(k2,v2),...),
        prev = inputs[:, -1].view(1, -1) # 最后一个 token，作为下一步的输入
    else:
        past = None
        prev = inputs
    generate = list(context)  # 复制一份初始输入context，作为完整生成结果的开始
    max_len = model.config.n_positions
    with torch.no_grad():
        for i in trange(length):
            if past is not None: # 防止缓存累积过长导致 position_id 越界 
                past = tuple(
                    (p[0][:, :, -max_len+1:, :],  # key 只保留最近窗口
                        p[1][:, :, -max_len+1:, :])   # value 同上
                    for p in past)
            outputs = model(prev, past_key_values=past, use_cache=True)
            logits, past = outputs.logits, outputs.past_key_values
            logits = logits[:, -1, :] / temperature # 取最后一个 token 的预测分布，outputs.logits shape: [batch, seq_len, vocab_size]
            logits = outputs.logits[:, -1, :]  # [batch, vocab_size]
            logits = logits.squeeze(0)         # -> [vocab_size]
            filtered_logits = top_k_top_p_filtering(logits, top_k=top_k, top_p=top_p)
            next_token = torch.multinomial(torch.softmax(filtered_logits, dim=-1), num_samples=1)
            generate.append(next_token.item()) # 把采样到的 token 加入生成序列；
            prev = next_token.view(1, 1) # 把新token 设为下次输入的 prev；
    return generate

pretrained_model_path = '../2.GPT2-Chinese-Pretrained/pre-trained/3.model_epoch50' # 1.gpt2-poetry = 诗歌, 2.gpt2-jy = 金庸

def is_word(word): #判断一个字符串是否只由小写英文字母组成
    return word.isalpha() and word.islower()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='0', type=str, required=False, help='生成设备') #'0,1,2,3'
    parser.add_argument('--length', default=-1, type=int, required=False, help='生成长度')
    parser.add_argument('--batch_size', default=1, type=int, required=False, help='生成的batch size')
    parser.add_argument('--nsamples', default=10, type=int, required=False, help='生成几个样本')
    parser.add_argument('--temperature', default=1, type=float, required=False, help='生成温度')
    parser.add_argument('--topk', default=0, type=int, required=False, help='最高几选一')
    parser.add_argument('--topp', default=0.9, type=float, required=False, help='最高积累概率') # arxiv_1904.09751: <<THE CURIOUS CASE OF NEURAL TEXT DeGENERATION>>
    parser.add_argument('--model_config', default=pretrained_model_path+'/config.json', type=str, required=False,help='模型参数') # gpt2-couplet gpt2-poetry， gpt2-classical-poems
    parser.add_argument('--tokenizer_path', default=pretrained_model_path+'/vocab.txt', type=str, required=False, help='词表路径') # 1.文学散文, 2.金庸, 3.古诗词, 4.对联
    parser.add_argument('--model_path', default=pretrained_model_path, type=str, required=False, help='模型路径')
    parser.add_argument('--prefix', default='江边漫步，', type=str, required=False, help='生成文章的开头')
    parser.add_argument('--no_wordpiece', action='store_true', help='不做word piece切词')
    parser.add_argument('--segment', action='store_true', help='中文以词为单位')
    parser.add_argument('--fast_pattern', default=True, help='采用更加快的方式生成文本') # True False
    parser.add_argument('--save_samples', action='store_true', help='保存产生的样本')
    parser.add_argument('--save_samples_path', default='.', type=str, required=False, help="保存样本的路径")
    parser.add_argument('--repetition_penalty', default=1.0, type=float, required=False)
    args = parser.parse_args()
    print('args:\n' + args.__repr__())

    if args.segment:
        from tokenizations import tokenization_bert_word_level as tokenization_bert
    else:
        from tokenizations import tokenization_bert

    os.environ["CUDA_VISIBLE_DEVICES"] = args.device  # 此处设置程序使用哪些显卡
    length = args.length
    batch_size = args.batch_size
    nsamples = args.nsamples
    temperature = args.temperature
    top_k = args.topk
    top_p = args.topp
    repetition_penalty = args.repetition_penalty
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = tokenization_bert.BertTokenizer(vocab_file=args.tokenizer_path) # 金庸用下一个
    #tokenizer = PreTrainedTokenizerFast(tokenizer_file="../2.GPT2-Chinese-Pretrained/pre-trained/4_jy/tokenizer.json",pad_token="[PAD]", cls_token="[CLS]", sep_token="[SEP]", unk_token="[UNK]", mask_token="[MASK]")
    model = GPT2LMHeadModel.from_pretrained(args.model_path)
    model.to(device)
    model.eval()
    n_ctx = model.config.n_ctx

    if length == -1:
        length = model.config.n_ctx
    if args.save_samples:
        if not os.path.exists(args.save_samples_path):
            os.makedirs(args.save_samples_path)
        samples_file = open(args.save_samples_path + '/samples.txt', 'w', encoding='utf8')
    while True:
        raw_text = args.prefix
        context_tokens = tokenizer.convert_tokens_to_ids(tokenizer.tokenize(raw_text))
        generated = 0
        for _ in range(nsamples // batch_size):
            if args.fast_pattern: # generate
                out = fast_sample_sequence(model, context_tokens, length, temperature=temperature, top_k=top_k, top_p=top_p, device=device)
            else:
                out = sample_sequence(model, context_tokens, length, n_ctx, tokenizer=tokenizer, temperature=temperature, top_k=top_k, top_p=top_p,
                                       repetition_penalty=repetition_penalty, device=device)
            for i in range(batch_size):
                generated += 1
                text = tokenizer.convert_ids_to_tokens(out)
                for i, item in enumerate(text[:-1]):  # 确保英文前后有空格
                    if is_word(item) and is_word(text[i + 1]):
                        text[i] = item + ' '
                info = "=" * 40 + " SAMPLE " + str(generated) + " " + "=" * 40 + "\n"
                print(info)
                text_str = ''.join(text).replace('##', '').strip()
                text_str = text_str.strip().lower() # 改小写，去掉前后空格和换行
                text_str = text_str.replace('[mask]', '')
                text_str = text_str.replace('[cls]', '\n\n')
                text_str = text_str.replace('[sep]', '\n')
                text_str = text_str.replace('[unk]', '*')
                print(text_str)
                if args.save_samples:
                    samples_file.write(info)
                    samples_file.write(text)
                    samples_file.write('\n')
                    samples_file.write('=' * 90)
                    samples_file.write('\n' * 2)
        print("=" * 80)
        if generated == nsamples: # close file when finish writing.
            if args.save_samples:
                samples_file.close()
            break

if __name__ == '__main__':
    main()

# def fast_sample_sequence(model, context, length, temperature=1.0, top_k=30, top_p=0.0, device='cpu'):
#     inputs = torch.LongTensor(context).view(1, -1).to(device)
#     if len(context) > 1:
#         _, past = model(inputs[:, :-1], None)[:2]
#         prev = inputs[:, -1].view(1, -1)
#     else:
#         past = None
#         prev = inputs
#     generate = [] + context
#     with torch.no_grad():
#         for i in trange(length):
#             #output = model(prev, past=past) #老版本
#             #output, past = output[:2] #老版本
#             outputs = model(prev, past_key_values=past, use_cache=True) #输出CausalLMOutputWithCrossAttentions对象
#             output, past = outputs.logits, outputs.past_key_values
#             output = output[-1].squeeze(0) / temperature
#             filtered_logits = top_k_top_p_filtering(output, top_k=top_k, top_p=top_p)
#             next_token = torch.multinomial(torch.softmax(filtered_logits, dim=-1), num_samples=1)
#             generate.append(next_token.item())
#             prev = next_token.view(1, 1)
#     return generate

# def is_word(word):
#     for item in list(word):
#         if item not in 'qwertyuiopasdfghjklzxcvbnm':
#             return False
#     return True

# def _is_chinese_char(char):
#     """Checks whether CP is the codepoint of a CJK character."""
#     # This defines a "chinese character" as anything in the CJK Unicode block:
#     #   https://en.wikipedia.org/wiki/CJK_Unified_Ideographs_(Unicode_block)
#     #
#     # Note that the CJK Unicode block is NOT all Japanese and Korean characters,
#     # despite its name. The modern Korean Hangul alphabet is a different block,
#     # as is Japanese Hiragana and Katakana. Those alphabets are used to write
#     # space-separated words, so they are not treated specially and handled
#     # like the all of the other languages.
#     cp = ord(char)
#     if ((cp >= 0x4E00 and cp <= 0x9FFF) or  #
#             (cp >= 0x3400 and cp <= 0x4DBF) or  #
#             (cp >= 0x20000 and cp <= 0x2A6DF) or  #
#             (cp >= 0x2A700 and cp <= 0x2B73F) or  #
#             (cp >= 0x2B740 and cp <= 0x2B81F) or  #
#             (cp >= 0x2B820 and cp <= 0x2CEAF) or
#             (cp >= 0xF900 and cp <= 0xFAFF) or  #
#             (cp >= 0x2F800 and cp <= 0x2FA1F)):  #
#         return True
#     return False
