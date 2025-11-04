from transformers import AutoTokenizer, GPT2LMHeadModel, TextGenerationPipeline
from transformers import PreTrainedTokenizerFast
senc="段誉遇到王语嫣，"
model_id="jinyong-gpt2-finetuning"

#tokenizer = AutoTokenizer.from_pretrained('./') 
tokenizer = PreTrainedTokenizerFast(
    tokenizer_file="./tokenizer.json",
    pad_token="[PAD]",
    cls_token="[CLS]",
    sep_token="[SEP]",
    unk_token="[UNK]",
    mask_token="[MASK]"
)
print("实际 vocab size:", tokenizer.vocab_size)
model = GPT2LMHeadModel.from_pretrained('./')
text_generator = TextGenerationPipeline(model, tokenizer)   
text_generator.model.config.pad_token_id = text_generator.model.config.eos_token_id

results = text_generator(senc,max_length=108, do_sample=True)

print(results)