# 字节级 BPE 分词器：算法实现与实验分析

## 摘要

本实验实现并评估了面向 TinyStories 与 OpenWebText（OWT）的字节级 Byte Pair Encoding（BPE）分词器。训练阶段先按正则预分词并统计重复片段，再以紧凑数组表示各片段的字节序列，使用加权相邻 pair 频数和可更新最大堆执行合并。编码阶段按照训练得到的 merge rank 处理相邻符号，并通过重复 pre-token 去重和 LRU 缓存减少重复计算。实验得到 TinyStories 10K 和 OWT 32K 两套分词器。OWT 32K 全量训练耗时约 8.6 分钟，进程峰值 RSS 约 2.82 GiB；测试显示，增大 pre-token 缓存可以显著提高编码吞吐，但会增加常驻内存。跨域评估还显示，分词器的压缩效果取决于语料分布，且两个方向的跨域影响并不对称。最后，四份训练集和验证集均已编码为 little-endian `uint16` ID 文件，并完成磁盘重读校验。

## 1. 实验目标与设置

本实验关注三个问题：

1. 怎样在有限内存下完成全量语料的 BPE 训练？
2. 训练数据结构和编码缓存如何影响时间、内存与输出一致性？
3. TinyStories 与 OWT 上训练的词表，在同域和跨域语料上的压缩表现有何差异？

训练语料为 TinyStories GPT-4 版本和课程提供的 OWT 样本。两者均使用 `<|endoftext|>` 作为特殊词元；特殊词元在语料统计时作为边界处理，在编码时保留并输出对应 ID。TinyStories 词表目标大小为 10,000，OWT 词表目标大小为 32,000。

训练运行在 WSL2 x86-64、Python 3.13.18 环境中，pre-token 计数使用 4 个 worker。TinyStories 使用 32 MiB 读取块，OWT 使用 4 MiB 读取块。编码验证使用独立进程和空缓存，设置 16 KiB 批次输入上限、每批最多 4,096 项、LRU 容量 131,072 项及约 32 MiB 缓存记账上限；启用重复 pre-token 去重，关闭跨 pre-token 的全局 pair 批量合并。计时包含读取、编码和 ID 摘要计算，不包含分词器加载。峰值内存使用 Linux `VmHWM`，包含进程导入和分词器加载。

压缩指标定义为：

`bytes/token = 输入文本 UTF-8 字节数 / 输出 token ID 数`

在相同输入文本上，bytes/token 越高，表示编码得到的 ID 越少、压缩越紧凑。吞吐量以输入文本 MiB/s 计算。

## 2. 算法

### 2.1 训练流程

#### 预分词与计数

训练器按 UTF-8 文本读取语料，先识别特殊词元边界，再用预分词正则把普通文本切成相互独立的 pre-token。预分词的边界限制了 BPE 合并范围：每个 pre-token 单独转为 UTF-8 字节序列，后续合并不会跨越 pre-token 边界。相同 pre-token 只保存一份序列，同时记录它在语料中出现的频数。

#### 加权 pair 频数

每个不同的 pre-token 表示为一条节点链，节点保存一个当前符号及其前后节点位置。若某条链在语料中出现 `f` 次，则链上每个相邻 pair 对全局频数贡献 `f`。因此全局 pair 频数等于该 pair 在整个语料中的实际出现次数，而不是不同 pre-token 中出现它的种类数。

初始 pair 索引记录 pair 的总频数及所有对应节点位置。合并一个 pair 时，训练器先从计数中移除受影响的左邻边、待合并边和右邻边，再更新链表并加入新边。这样只更新合并位置附近的 pair，不必每轮扫描整份语料。候选节点还会检查当前邻接关系和符号内容，以跳过已经因前序合并而失效的候选。

#### 紧凑数组与最大堆

早期实现使用 Python 节点对象和集合索引。全量 OWT 上，这种表示的内存开销较大。当前训练版本把节点符号、前后指针、序列频数和 pair 出现位置压入定宽数组；各 pre-token 的链仍彼此独立。反向出现索引把相同 pair 的不同节点位置串起来，但不会改变文本链中的相邻关系。

训练器用一个可更新的索引最大堆维护 pair：堆顶是当前频数最高的 pair，频数相同时按 pair 的字节序字典序选择较大的 pair。更新某个 pair 的频数时，通过索引直接调整堆中对应项。每轮取出最高频 pair，按 pre-token 内从左到右的顺序执行非重叠合并，更新局部边、pair 频数和堆，直到达到目标词表大小或没有可合并 pair。

### 2.2 编码与缓存

编码器对输入执行与训练一致的特殊词元切分和预分词，然后把每个 pre-token 编码为 UTF-8 字节符号。对相邻符号查找 merge rank，优先执行 rank 最小的合法合并；合并后只检查新产生的左右相邻 pair。堆中的候选通过节点是否仍相邻、符号是否仍匹配来判定有效性。最终按原顺序将符号映射为 token ID，特殊词元直接输出其 ID。

编码还使用两层重复计算控制：一个批次中相同的未缓存 pre-token 只计算一次；跨批次则使用有容量上限的 LRU 缓存，键为 pre-token 字符串，值为不可变 token ID 序列。对于本次验证使用的分词器配置，单个 pre-token 独立执行 BPE，再利用缓存和批内去重。另一个实验版本把多个 pre-token 放进共享堆做全局 pair 批量合并；由于在目标语料上速度更慢，未作为最终评估和导出的首选配置。

流式编码会保留输入末尾尚未闭合的 pre-token；对可能跨输入块的英文缩写（例如 `we'll`）也保留尚未确定的后缀，待下一块到达后再完成切分。这使分块编码可以与整段编码得到相同 ID 序列。

### 2.3 ID 数据导出

两套词表均小于 65,536 个 ID，因此训练集和验证集的 token ID 可用无符号 16 位整数存储。导出文件使用 little-endian `uint16`，无文件头；读取时必须配套使用生成这些 ID 的同一套词表。此格式不是 UTF-16 文本编码，而是紧凑的整数 ID 序列。

## 3. 实验结果

### 3.1 全量训练

| 语料与词表 | 训练文本大小 | 目标/实际词表 | Pre-token 计数 | 数组构建 | Pair 索引 | 合并 | 总耗时 | 峰值 RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TinyStories 10K | 2.23 GB | 10,000 / 10,000 | 43.7 s | 0.20 s | 0.46 s | 114.8 s | 159.3 s | 未记录在该次元数据中 |
| OWT 32K | 11.92 GB | 32,000 / 32,000 | 300.2 s | 9.86 s | 26.43 s | 176.1 s | 513.9 s | 2.82 GiB |

OWT 训练共统计到 6,601,893 种不同 pre-token，建立 63,795,954 个字节节点和 57,194,061 条初始相邻边；紧凑数组的有效数据为 1,482,733,708 字节（约 1.38 GiB）。训练完成 31,743 次词表合并，最终仍有 3,189,963 种不同 pair。分阶段计时显示，OWT 的 pre-token 计数约占总耗时 58%，pair 合并约占 34%，初始 pair 索引约占 5%。在这次全量运行中，预分词与数据索引的成本和合并本身同样值得关注。

详细训练数据见 [OWT 训练比较记录](../outputs/tokenizer/owt-full-training-comparison.json) 和 [OWT 训练元数据](../outputs/tokenizer/owt-32k-indexed-compact-heap-parallel4-metadata.json)。

### 3.2 验证集压缩与编码速度

| 分词器 | 验证集 | 输入字节 | Token ID 数 | Bytes/token | 编码时间 | 吞吐量 | 峰值 RSS |
|---|---|---:|---:|---:|---:|---:|---:|
| TinyStories 10K | TinyStories | 22.50 MB | 5,465,883 | 4.1169 | 4.54 s | 4.73 MiB/s | 36.9 MiB |
| OWT 32K | OWT | 290.00 MB | 66,401,098 | 4.3674 | 84.74 s | 3.26 MiB/s | 89.3 MiB |
| OWT 32K | TinyStories | 22.50 MB | 5,617,816 | 4.0056 | 4.78 s | 4.49 MiB/s | 59.4 MiB |
| TinyStories 10K | OWT | 290.00 MB | 91,369,966 | 3.1739 | 80.81 s | 3.42 MiB/s | 76.6 MiB |

同域结果中，OWT 32K 在 OWT 验证集达到 4.3674 bytes/token，TinyStories 10K 在 TinyStories 验证集达到 4.1169 bytes/token。跨域影响呈现不对称：OWT 32K 编码 TinyStories 时为 4.0056 bytes/token，比 TinyStories 自身分词器低约 2.7%；TinyStories 10K 编码 OWT 时为 3.1739 bytes/token，比 OWT 自身分词器低约 27.3%。由于较低的 bytes/token 意味着同一文本需要更多 token，这组结果表明 TinyStories 词表迁移到 OWT 后的压缩损失更明显。

在本实验的两套词表和两个验证集上，OWT 32K 对 TinyStories 的压缩表现接近 TinyStories 10K，而 TinyStories 10K 对 OWT 的表现明显变差。完整四组测量、token 频次、词表最长 token 和 ID 哈希见 [最终验证报告](../outputs/tokenizer/tokenizer-validation-final-cache131k.json)；TinyStories 10K 编码 OWT 的单独记录见 [跨域报告](../outputs/tokenizer/tinystories10k-owt-valid-cache131k.json)。

### 3.3 编码缓存消融

缓存容量实验对同一段 128 MiB OWT 验证集前缀进行编码。每组使用独立进程和空缓存，所有配置得到相同 token ID 哈希。

| LRU 容量 | 缓存记账上限 | 命中率 | BPE 计算次数 | 用时 | 吞吐量 | 峰值 RSS |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 1 MiB | 75.30% | 4,795,659 | 58.07 s | 2.20 MiB/s | 59.1 MiB |
| 32,768 | 8 MiB | 92.67% | 1,437,112 | 40.43 s | 3.17 MiB/s | 59.1 MiB |
| 131,072 | 32 MiB | 97.13% | 550,291 | 35.07 s | 3.65 MiB/s | 84.4 MiB |

将容量从 4,096 增至 131,072，BPE 计算次数降至原来的约 11.5%，用时减少约 39.6%，峰值 RSS 增加约 25 MiB。收益来自相同 pre-token 更容易留在缓存中，减少再次执行合并规则的次数。

另一组消融比较了逐 pre-token 合并和跨 pre-token 全局 pair 批量合并。在相同的 128 MiB OWT 样本上，4,096 项缓存的逐 pre-token 方案耗时 58.07 秒；加入全局 pair 批处理后耗时 90.48 秒；关闭 LRU、只做批内去重的全局批处理耗时 126.10 秒。三种方案输出相同 ID 哈希。对当前 Python 实现而言，全局堆减少不了足够多的工作，候选收集、排序和跨链索引维护反而带来额外成本；缓存和批内去重在这组数据上更有效。

### 3.4 预编码数据集

四份数据均已编码为 little-endian `uint16` 并完成完整磁盘重读、ID 范围、特殊词元计数和校验和核对。验证集 ID 序列的摘要也与独立编码评估一致。

| 文件 | Token ID 数 | 文件大小 | 使用分词器 |
|---|---:|---:|---|
| `tinystories-train.bin` | 541,229,347 | 1.008 GiB | TinyStories 10K |
| `tinystories-valid.bin` | 5,465,883 | 10.43 MiB | TinyStories 10K |
| `owt-train.bin` | 2,727,120,452 | 5.080 GiB | OWT 32K |
| `owt-valid.bin` | 66,401,098 | 126.65 MiB | OWT 32K |

四个文件共占约 6.22 GiB。可用[导出脚本](../scripts/export_tokenized_data.py)从原始语料生成，再用[校验脚本](../scripts/verify_tokenized_data.py)核对。

## 4. 讨论

本实验最清楚的工程结果来自训练数据表示：将每个节点从 Python 对象改为紧凑定宽数组后，可以在约 2.82 GiB 峰值 RSS 下完成 11.92 GB OWT 语料的训练。数组有效数据为约 1.38 GiB，进程峰值还包含 pair 索引、堆、Python 运行时和其他结构。训练时间分布则显示，全量语料上的瓶颈不只在逐轮 merge：OWT 约 58% 时间用于读取和 pre-token 计数，约 34% 用于合并。

编码实验说明，重复 pre-token 缓存的收益受语料重复度和缓存容量影响。128 MiB OWT 样本中，32 MiB 记账上限的缓存命中率达到 97.13%，但比 1 MiB 配置多占约 25 MiB 峰值 RSS。全局 pair 批量合并在这一实现中不占优势；这说明算法层面减少合并次数，并不自动带来更快的 Python 程序，候选收集、排序和索引维护也会形成实际成本。

跨域压缩结果呈现方向差异：OWT 32K 在 TinyStories 上仍保持接近 TinyStories 10K 的 bytes/token，而 TinyStories 10K 在 OWT 上显著落后于 OWT 32K。对于后续语言模型训练，token 数不仅关系到压缩，还会影响固定上下文长度对应的文本范围；因此选择 tokenizer 时应结合目标语料和下游任务，而不能只比较词表大小。

## 5. 局限

1. **基线不完整。** 原始集合版在 OWT 的 pair 索引阶段达到约 13 GiB RSS 后中止；旧紧凑数组重建堆版运行超过 5 小时仍未完成。因此本实验不能给出可信的全量端到端加速倍数；已完成的新版本数据可用于描述其自身耗时和内存。
2. **跨域比较存在混杂因素。** TinyStories 10K 与 OWT 32K 同时改变了训练语料和词表规模；只有两个数据域与两种词表，不能把压缩差异单独归因于词表大小或数据分布，也不能直接外推到其他语料。
3. **计时重复次数有限。** 完整验证与 128 MiB 消融主要是单次顺序测量。文件系统缓存状态未固定，结果适合比较本次配置，不代表严格的硬件基准分布。
4. **机器信息记录不完整。** 记录了 WSL2、Python 版本、worker 数和内存测量方法，但未在所有报告中保存宿主 CPU 的型号与频率，也未用 GPU 进行训练。因此吞吐数字不应脱离运行环境直接横向比较。
5. **压缩不是语言模型质量。** 本报告测量 token 数、运行时间、内存和往返正确性，没有训练语言模型比较验证损失。因此更好的 bytes/token 不等价于更好的下游建模效果。

## 6. 结论

本实验完成了 TinyStories 10K 与 OWT 32K 字节级 BPE 分词器训练、编码实现、缓存消融、跨域验证，以及四份语料的 `uint16` ID 导出。全量 OWT 训练在约 8.6 分钟和 2.82 GiB 峰值 RSS 内完成。结果说明紧凑数组与局部索引更新让大语料训练能够在个人 WSL 环境中完成；编码端则以 pre-token 去重和有界 LRU 缓存获得了本次测试中更好的速度与内存折衷。压缩评估显示 OWT 32K 对 TinyStories 的迁移表现较稳，而 TinyStories 10K 对 OWT 的压缩损失较大。后续若要判断 tokenizer 对语言模型训练的实际价值，还需要在相同模型、训练预算和评估数据下比较下游损失。

## 实验记录索引

- [TinyStories 10K 训练元数据](../outputs/tokenizer/tinystories-10k-indexed-str-parallel4-sweep-metadata.json)
- [OWT 32K 训练元数据](../outputs/tokenizer/owt-32k-indexed-compact-heap-parallel4-metadata.json)
- [OWT 全量训练实现比较](../outputs/tokenizer/owt-full-training-comparison.json)
- [验证集编码与压缩结果](../outputs/tokenizer/tokenizer-validation-final-cache131k.json)
- [TinyStories 10K 编码 OWT 验证集](../outputs/tokenizer/tinystories10k-owt-valid-cache131k.json)
