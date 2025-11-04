# GPT-1-Easy 中文简化版

> 本项目是用于教学的GPT-1精简版，涵盖了GPT从数据预处理、模型训练、推理等主要内容

本文python环境和库如下(详见requirements.txt):

```py
python==3.9.0--3.11.0
transformers==4.20.1--4.30.0
torch==2.1.2+cu121--2.6.0+cu126, 
torchvision==0.16.2--0.21.0
thulac==0.2.2
numpy==1.21.6
tqdm==4.64.0
sklearn
keras
tb-nightly
future
```

# 1.数据预处理

## 1.1 编码转换

## 1.2 tokenized

### 1.2.1 tokenizations

### 1.2.2 tokenized_cache

## 1.3 数据预处理-130本小说

# 2.模型训练

## 2.1 Transformers源码

这里在mac下测试 transformers==4.20.1，详见‘transformers_4_20_1’文件夹

## 2.2 常见结构

具体在config文件夹

# 3. 模型推理



# 4.参考文献

本项目代码改编自：

- https://github.com/Morizeyao/GPT2-Chinese

一个1.5B的GPT2（性能很赞）:

- https://github.com/imcaspar/gpt2-ml

文本txt小说语料（需要转utf-8防止乱码）：

* https://github.com/disanda/literature-books-txt-nlp