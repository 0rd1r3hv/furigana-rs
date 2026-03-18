# Vaporetto 日语 Furigana 专项优化设计

- 日期：2026-03-18
- 目标仓库：`D:\projects\comparison\vaporetto`
- 目标场景：PC 端或移动端的滚动日语歌词 furigana 标注
- 约束：不重新训练模型；优先保持现有精度；允许裁掉与 furigana 无关的通用能力

## 1. 结论概述

推荐按下面的优先级推进，而不是一开始就改分词主干：

1. 先做“只保留读音 tag 的模型裁剪器”，把通用模型瘦成 furigana 专用模型。
2. 再做 furigana 专用预测快路径，避免走 `Sentence.tags` 的通用物化流程。
3. 再把 `Predictor` 预编译成可直接反序列化的发布资产，降低初始化成本。
4. 最后才考虑把 tag scorer 的 `HashMap` 结构换成紧凑连续表。

这样做的理由是：当前歌词场景的主要浪费在“多标签通用性”和“每句物化成本”，而不是边界预测算法本身。

## 2. 目标与非目标

### 2.1 目标

- 降低 furigana 场景下的常驻内存。
- 降低每句预测的临时分配和复制。
- 降低模型初始化和切歌时的首帧延迟。
- 尽量不改变现有分词和读音预测逻辑。

### 2.2 非目标

- 不通过重训练获得新模型。
- 不主动删减分词特征来换速度。
- 不把 `vaporetto` 整个工作区一次性重构成 furigana 专用架构。
- 不在第一阶段追求新的 benchmark 数字；先基于源码结构做保守优化。

## 3. 直接证据与架构推断

### 3.1 直接证据

- `TagModel` 把多个 tag 的候选分数拼接到同一个 score 向量中，说明可以只保留读音这一列，而不必保留 POS 等其他列。见 `vaporetto/src/model.rs`。
- `Predictor::new(model, true)` 会把所有 `tag_models` 全量展开成 `tag_predictor`、字符 tag scorer 和类型 tag scorer。见 `vaporetto/src/predictor.rs`。
- `Sentence` 当前同时持有 `char_pma_states`、`type_pma_states`、`tags`、`str_to_char_pos`、`char_to_str_pos` 等多组 `Vec`。见 `vaporetto/src/sentence.rs`。
- `fill_tags()` 会把 `sentence.tags` 扩成 `sentence.len() * n_tags`，但 `Token::tags()` 实际只读取 token 结束位置对应的槽位。见 `vaporetto/src/predictor.rs` 和 `vaporetto/src/sentence.rs`。
- tag scorer 当前把 tag 权重保存为 `Vec<Vec<HashMap<u32, WeightVector>>>`。见 `vaporetto/src/char_scorer/boundary_tag_scorer.rs` 与 `vaporetto/src/type_scorer/boundary_tag_scorer.rs`。
- 仓库已经有“离线把 `Model` 编成 `Predictor`，运行时只做反序列化”的模式。见 `examples/embedded_device/build.rs` 与 `examples/embedded_device/src/main.rs`。

### 3.2 架构推断

- 在不重训、且几乎不能接受精度下降的前提下，最安全的优化来源不是删边界特征，而是删除 furigana 根本不会用到的 tag 维度和物化步骤。
- 当前 `HashMap` 型 tag 权重布局更像通用实现，而不是为移动端歌词滚动场景优化过的紧凑布局。
- 如果把模型裁成“只保留读音 tag”，则初始化、常驻内存、每句 tag 预测成本都会一起下降；边界预测部分的收益相对较小。

## 4. 方案对比

### 方案 A：只裁模型，不改预测输出语义

做法：扩展 `manipulate_model`，把通用模型里的 tag 裁成只保留读音。

优点：

- 精度风险最低。
- 不需要改分词主干。
- 直接降低模型体积、tag scorer 体积、`n_tags` 和每句 tag 槽位数。

缺点：

- 仍然保留 `Sentence.tags` 的通用物化路径。
- 每句仍会有不少与 UI 无关的中间结构。

### 方案 B：增加 furigana 专用快路径

做法：保留边界预测，但不再把结果先写入通用 `Sentence.tags`，而是直接输出 `surface/ruby` 或字符区间加读音。

优点：

- 更适合歌词 UI。
- 能减少每句分配、复制和字符串拼接。
- 不需要改读音打分逻辑本身。

缺点：

- 需要新增 API。
- 要单独处理归一化文本与原文之间的映射。

### 方案 C：直接删分词特征、删 scorer 或调窗口

优点：

- 理论上也能减内存和提速。

缺点：

- 会直接影响边界质量，而读音依赖边界。
- 与“几乎不能掉精度”的约束冲突。

### 推荐

先做 A，再做 B，最后做底层结构优化；暂不采用 C 作为主线。

## 5. 设计一：只保留读音 tag 的模型裁剪器

### 5.1 核心思路

扩展 `manipulate_model/src/main.rs`，新增类似下面的能力：

- `--keep-tag-index <idx>`
- 或 `--keep-last-tag`
- 或显式的 `--keep-reading-tag`

它读取现有 `.model.zst` 后，只保留每个 `TagModel` 中代表读音的那一个 tag 维度，再写出新的模型文件。

### 5.2 不能只改 `tags`

裁剪时必须同步裁掉以下内容：

- `TagModel.tags`
- `TagModel.bias`
- `TagModel.char_ngram_model[*].weights[*].weights`
- `TagModel.type_ngram_model[*].weights[*].weights`

原因是当前 score 向量是按“候选数至少为 2 的 tag”依次拼接的，不能直接按固定列切片。裁剪器必须先根据原始 `tags` 计算出目标读音 tag 对应的 score offset 和长度，再去切 `bias` 和各个 tag weight 的分数片段。

### 5.3 预期收益

- 模型文件变小。
- `Predictor::new(model, true)` 构建出来的 `tag_predictor` 更小。
- `char/type` tag scorer 的 tag 权重更小。
- `Sentence.n_tags` 大概率从 2 或更多降到 1。
- 对外语义仍是“分词 + 读音”，兼容现有预测流程。

### 5.4 风险控制

- 裁剪器必须做结构一致性检查，避免把 score 片段切错。
- 必须保留原始 token -> 读音候选集合，不得修改候选顺序。
- 先只支持“保留单个 tag”，不要在第一版里同时支持复杂重排。

## 6. 设计二：furigana 专用预测快路径

### 6.1 核心思路

新增一条不依赖 `Sentence.tags` 通用布局的 API，例如：

- `Predictor::predict_furigana_into(...)`
- 或新的 `FuriganaPredictor`

这条路径复用现有边界预测与 tag 打分逻辑，但直接输出更贴近 UI 的结构，而不是先把 tag 结果写入 `Sentence.tags`。

### 6.2 推荐输出结构

推荐底层输出为：

- `start_char`
- `end_char`
- `reading`

可选再封装一个上层 helper 输出：

- `surface`
- `reading`

这样前端或移动端可以直接生成 `<ruby>` 或逐词高亮结构，不需要再从 tokenized string 里反解析。

### 6.3 为什么比继续用 `fill_tags()` 更合适

当前通用路径的额外成本包括：

- `sentence.tags.resize(sentence.len() * n_tags, None)`
- 归一化路径下把 tags 从过滤后的句子复制回原句
- 再把内部结构拼成转义后的 tokenized string

对滚动歌词场景，真正需要的是“当前 token 的读音”，不是“完整通用标注句子对象”。因此直接输出读音结果更省。

### 6.4 风险控制

- 新快路径不要破坏已有 `predict() + fill_tags()` 兼容路径。
- 先只支持“读音单 tag 模型”，不要在第一版里试图兼容任意多 tag 输出。
- 如果启用归一化，输出结构应携带字符区间，避免只传 surface 导致映射模糊。

## 7. 设计三：初始化和底层数据结构优化

### 7.1 预编译 `Predictor`

发布链路建议变成：

1. 输入原始通用模型。
2. 用裁剪器生成“只保留读音”的新模型。
3. 离线构建 `Predictor` 并序列化成二进制。
4. 运行时直接反序列化 predictor。

这能避开：

- zstd 解压成本。
- `Predictor::new()` 中构建 scorer 和 automaton 的初始化成本。

### 7.2 tag 权重布局改造

现状：

- 字符 tag scorer 与类型 tag scorer 都使用 `Vec<Vec<HashMap<u32, WeightVector>>>`。

建议的后续方向：

- 改成 offset + entries 的紧凑连续表。
- 每个 `token_id + rel_position` 只保留一段有序 `(state_id, weight)` 切片。
- 查找可以用二分或对短表做线性扫描。

预期收益：

- 减少小 `HashMap` 带来的桶、指针和分配开销。
- 提高缓存局部性。
- 降低移动端常驻内存。

### 7.3 当前不建议先动的地方

- 不先删 `type_scorer`。
- 不先删字典。
- 不先缩 window。
- 不先关闭 `cache-type-score`、`fix-weight-length` 等默认性能特性。

这些改动都更容易影响边界质量，和当前的精度约束不匹配。

## 8. 隔离实施策略

用户要求不要直接在当前 `vaporetto` 工作区里试验，以免影响其他 crate。

因此实施阶段建议分成两层：

### 8.1 设计与文档层

- 文档存放在单独目录：`docs/superpowers/specs/`
- 这不会影响任何 crate 的编译。

### 8.2 实现层

推荐使用单独工作目录，而不是直接在当前 checkout 上改：

- 优先选择：`vaporetto` 的独立 git worktree，例如 `D:\projects\comparison\_worktrees\vaporetto-furigana`
- 备选方案：单独的实验目录，但最终仍需把最小改动回收进 `vaporetto` 仓库

这样可以同时满足：

- 当前工作区不受影响。
- 后续代码仍能保留在正式仓库历史中。
- 需要验证 workspace 编译关系时，不会污染现在的 checkout。

## 9. 实施阶段的模块改动清单

### 第一阶段：模型裁剪器

改动范围：

- `manipulate_model/src/main.rs`
- 可能需要在 `vaporetto/src/model.rs` 暴露更细粒度的 tag model 访问或变换辅助函数

目标：

- 从现有模型导出只保留读音 tag 的模型。
- 不修改预测主流程。

### 第二阶段：furigana 快路径

改动范围：

- `vaporetto/src/predictor.rs`
- `vaporetto/src/sentence.rs`
- 可能新增一个 furigana 专用模块，例如 `vaporetto/src/furigana.rs`

目标：

- 新增专用 API。
- 避免 `Sentence.tags` 的全量物化。
- 保留原有 API 兼容性。

### 第三阶段：预编译发布链路

改动范围：

- 可复用 `examples/embedded_device` 的思路
- 可能新增专用工具或示例

目标：

- 把初始化成本从运行时前移到构建期或发布期。

### 第四阶段：紧凑 tag 权重表

改动范围：

- `vaporetto/src/char_scorer/boundary_tag_scorer.rs`
- `vaporetto/src/type_scorer/boundary_tag_scorer.rs`
- 相关序列化结构

目标：

- 降低 tag scorer 的内存元数据和查找开销。

## 10. 验证策略

本阶段不跑构建和 benchmark，只定义后续要验证什么。

### 10.1 正确性验证

- 裁剪前后，对同一批歌词句子，分词边界必须一致。
- 裁剪前后，对同一批歌词句子，读音结果必须一致。
- 新快路径与旧 `fill_tags()` 路径，在单 tag 读音模型下输出必须一致。

### 10.2 资源验证

- 模型文件大小对比。
- predictor 序列化后二进制大小对比。
- 常驻内存对比。
- 单句延迟和滚动场景下的尾延迟对比。
- 切歌或首次加载延迟对比。

### 10.3 回归范围

- 纯假名歌词。
- 汉字 + 假名混写歌词。
- 含拉丁字母、数字、全角半角混写歌词。
- 使用归一化与不使用归一化两条路径。

## 11. 推荐的执行顺序

1. 先在隔离目录中实现模型裁剪器。
2. 用现有模型裁出“只保留读音”的新模型。
3. 再实现 furigana 快路径。
4. 然后补 predictor 预编译链路。
5. 最后根据实际 profiler 结果决定是否改紧凑 tag 权重表。

## 12. 当前状态

- 这是设计文档，不是实现记录。
- 当前没有改动 `vaporetto` 的业务代码，也没有运行构建、测试或 benchmark。
- 下一步应先让用户审阅本设计，再拆成实现计划。
