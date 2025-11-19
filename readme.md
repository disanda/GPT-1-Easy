# GPT-1-Easy 中文简化版

> 本文是用于教学的精简版GPT-1 (低配版GPT-2)，涵盖数据预处理、模型训练、推理等LLM基础技术实现

本文项目地址：<https://github.com/disanda/GPT-1-Easy>

全文结构如下：
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/d6056a05e75e4e88a6eb601b63be7cd6.png)

为简化内容，本文仅保留上述章节可视化部分，读者可通过github代码调试项目全部流程。

# 1.数据预处理

主要步骤是将txt文本数据(本文使用162本txt格式小说)，转换为GPT可以处理的格式，即：

> 用原始文本语料 (corpus) 构建词表 (vocabulary)

## 1.1 收集语料

本文使用了162本小说，主要是国内外名著，来自github的txt版本，具体参见：

* <https://github.com/disanda/literature-books-txt-nlp>

下载语料后，将162个txt文件统一放到放raw\_data\_txt文件夹，路径为: ./data/raw\_data\_txt。

为了防止乱码，这里使用uft-8进行统一编码，编码文件为encode\_utf8.py，位于data文件夹，小说包括：

![Screenshot 2025-11-05 at 16.04.03.png](https://i-blog.csdnimg.cn/img_convert/906a475361272df915897249f679ab9e.png)

## 1.2 词表构建 (vocabulary)

### 1.2.1 词表解释

这一步需要把文本语料corpus编码为一个“字典”，这里英译为词表Vocab。

这个Vocab需要涵盖文本中出现过的绝大部分《词、符号、句》。

词典中的每个词(token)一般从0开始，顺序赋予排序ID，最大ID值为词表大小N。

即文本中查询任何一个token，都可以找到对应的ID值，该值组成的序列可作为GPT的embedding-layer输入。

### 1.2.2 执行过程

这里使用make\_vocab.py文件，位于tokenizations文件夹，通过main()函数执行：

> 文本分词 (thulac库) → 统计词频-截取前 N 个高频词（collections库的Counter类）→ 加入特殊 token → 导出词表文件。

代码核心功能如下：

* load\_corpus()函数：

```python
def load_corpus(path): #加载文本数据，支持目录、单文件txt、json文件
    texts = []
    if os.path.isdir(path):
        for file_path in sorted(glob.glob(os.path.join(path, "*.txt"))):
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                txt = f.read().strip()
                if txt:
                    texts.append(txt)
    else:
        ext = os.path.splitext(path)[1].lower() # 文件夹
        if ext == ".json":   # json文件
            with open(path, 'r', encoding='utf-8') as f:
                texts = json.load(f)
        elif ext == ".txt": # 单文件txt
            with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                texts = [f.read()]
        else:
            raise ValueError(f"Unsupported file type: {ext}")
    return texts
```

* 参数定义

```python
--raw_data_path     原始语料目录或文件路径
--vocab_file        输出词表文件路径
--vocab_size        词表大小（不含特殊token）, 默认为30000
--token_level       分词级别（word/char）
```

### 1.2.3 分词器初始化

这里默认是基于词word，相比基于字符char的区别如下：

| token\_level | 适合语料    | 优点        | 缺点             |
| :----------- | :------ | :-------- | :------------- |
| char         | 对话文本    | 不依赖分词器、稳定 | vocab小，但序列长    |
| word         | 规范非口语文本 | 表达语义更强    | 需额外安装依赖库，OOV 多 |

举例：

word：\['我', '爱', '自然语言处理', 'NLP', '123'],  其中‘自然语言处理’，'NLP'，'123'是高频词所以连在一起

char：\['我', '爱', '自', '然', '语', '言', '处',  理', 'N', 'L', 'P', '1', '2', '3']

```python
if args.token_level == 'word':
    lac = thulac.thulac(seg_only=True)
```

* 词频统计

```python
lines = load_corpus(args.raw_data_path) #加载文本
counter = Counter()
for line in tqdm(lines):
    if args.token_level == 'word':
        tokens = lac.cut(line, text=True).split()
    else:
        tokens = list(line.strip())
    counter.update(tokens)
vocab_tokens = [word for word, _ in counter.most_common(args.vocab_size)] 
#按词频排序，获取前30000 token
```

### 1.2.4 特殊token

项目中编码完文本的token后，添加的特殊token如下：

```python
special_tokens = ['[SEP]', '[CLS]', '[MASK]', '[PAD]', '[UNK]']
vocab = special_tokens + vocab_tokens
```

这里使用Bert模型用的特殊token，解释如下：

| Token    | 全称                     | 主要用途                              | 典型场景           |
| :------- | :--------------------- | :-------------------------------- | :------------- |
| `[CLS]`  | *Classification token* | 表示句子整体语义，用于分类任务                   | 句子情感分类、NLI、句向量 |
| `[SEP]`  | *Separator token*      | 分隔两个句子或段落，用于问答QA，推理NLI任务          | 文本对输入          |
| `[MASK]` | *Mask token*           | 替换掉要预测的词，用于掩码语言建模（MLM）            | BERT预训练阶段      |
| `[PAD]`  | *Padding token*        | 序列填充，使批次内句长一致                     | 批量训练时补齐长度      |
| `[UNK]`  | *Unknown token*        | 未登录词（词表外的token, out-of-vocab，OOV） | 不在vocab中的生僻词   |

因为这里仅用于GPT自回归任务，无Bert的多NLP任务，实际特殊token仅用3个，用法为：

> 句首插入 \[MASK]，句末插入 \[CLS], 换行符\n 替换为 \[SEP]

* 写入词表文件

```python
with open(args.vocab_file, 'w', encoding='utf-8') as f:
    for word in vocab[:args.vocab_size + len(special_tokens)]:
        f.write(word + '\n')
```

本文编码的Vocab写入vocab\_processed\_30000.txt文件夹，位于tokenized\_cache文件夹下，前15和后15个token及ID截图如下：

![Screenshot 2025-11-05 at 15.45.48.png](https://i-blog.csdnimg.cn/img_convert/99e1602a52dab842d4f8483a4913111c.png)

## 1.3 Token编码 (tokenized)

有了vocab词表，可以对文本进一步处理，划分为更短的文件并将token从字符转换为ID值，

该操作通过在cmd执行tokenized.py文件完成，文件代码功能如下：

* 遍历语料目录下所有 `.txt` 文件；
* 每本小说单独处理；

- 用于保存所有小说的 token id 序列（all\_token\_ids，最终拼接成一个长序列）

### 1.3.1 文本读取与特殊标记

* 读取文本字符，把换行符 `\n` 替换成 `[SEP]`（模拟句子分隔符）；
* 如果出现连续 `[SEP][SEP]`，则压缩成一个 `[SEP]`,  在小说文本中构造清晰的“句界”。
* 使用 **BERT的WordPiecetokenizer**  将文本分割成 subword token（如 `"自然语言处理"` → `"自" "然" "语言" "处" "理"`）。
* 特殊 token：

  * `[MASK]`：这里被放在句首，用于 MLM 任务的掩码占位；
  * `[CLS]`：放在句尾（通常在 BERT 里句首用于分类任务，这里只是习惯用法或标识文本结束）。

### 1.3.2 token编码

* 创建输出目录，统计总 token 数，并均匀切成 `num_pieces` 份（本项目将所有小说字符文本分为300份）
* 把 token 转换成对应的整数 ID，将每个文件的结果拼入总序列（构建大规模连续训练语料）
* 这里使用的是 **BERTWordPiece分词算法** ；另外项目文件中还保留了GPT的bpe\_tokenizer算法，及其配置文件。
* 词表中（vocab）定义了所有 subword 单元

代码中 tokenizer.tokenize()会调用自带的方法 \_is\_chinese\_char()`判定 CJK，即自动判定中文，在中英文、数字之间插入空格，拆成最小 subword`

&#x20;最后通过 \`convert\_tokens\_to\_ids()方法将转成 ID 序列，cmd处理过程的输出如图：

![ffa982cdfc12974d2a17a89d2f6af075\_720.png](https://i-blog.csdnimg.cn/img_convert/23c85c2358e0b2b2925e8222dd2eaa39.png)

原小说字符文件，162份：

![65e762c6a52f419ab5a5a0c23f2b5e9c.png](https://i-blog.csdnimg.cn/img_convert/09a1ed753ddb435009d1e167630a3515.png)

tokenized后的结果，分为300份：

![ff2427c9f5e1c464c7fee5c74c61849b.png](https://i-blog.csdnimg.cn/img_convert/e2b8085d300346fac04b4d1e9c8fa11b.png)


# 5. 运行项目

## 5.1 训练

运行train.py文件，

* 加载config文件，位于'./config/model\_config.json'
* 加载处理好的数据，位于'./data/2.data\_tokenized/data\_tokenized/'

其他配置默认的情况下消耗23GB显存可以跑，如果显存不够可以调低batch\_szie,运行成功如下，先打印配置：

![s deprecated and.png](https://i-blog.csdnimg.cn/img_convert/c58e0c7dd0fd7eddabdc00c7d8981bed.png)

这里每个epoch，数据划分为300份(与预处理一致)，不一致可以设置num\_pieces参数，第一轮开始如下：

![204.png](https://i-blog.csdnimg.cn/img_convert/51b8281e17701b9b7e6537e801d675c6.png)

第一轮的第10份(piece 10) 输出如下，训练损失从10降到6，说明有效训练：

![batch size=.png](https://i-blog.csdnimg.cn/img_convert/3ea56364b69e68b9c629d47e190bcad4.png)

## 5.2 推理

这里用本文提供的数据集，训练epoch 50的预训练推理，效果如下：

![Screenshot 2025-11-13 at 01.22.52.png](https://i-blog.csdnimg.cn/img_convert/b3d32741a293f039116fa546ab797fa3.png)

## 5.3 数据与模型

本文的训练数据与模型可以通过百度网盘下载：

> 通过网盘分享的文件：GPT-1-Easy 链接: <https://pan.baidu.com/s/1kh4-XzSKPSIFuiCLn6kYZA?pwd=1212> 提取码: 1212

# 6.参考文献

本项目代码改编自：

* <https://github.com/Morizeyao/GPT2-Chinese>

一个1.5B的GPT2（性能很赞）:

* <https://github.com/imcaspar/gpt2-ml>

文本txt小说语料（需要转utf-8防止乱码）：

* <https://github.com/disanda/literature-books-txt-nlp>

若需要项目全章节详细讲解，请访问我的[知识星球](https://t.zsxq.com/POVms)， 为知识付费。
