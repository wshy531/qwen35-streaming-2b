# 在双方本地复核题组与图像交叉

配合 [eval_lock.py](eval_lock.py) 使用。双方若采用每份 500 题的建议构成，可以增加一份私有分组表，验证整组隔离和配对关系。没有共同题单时，单元测试只检验工具逻辑。

每份卷的 100 道当前题、150 道历史题、50 对同问换图及 50 条三问链合计 500 题。组数和独立视频数需分别报告。若双方另定构成，先共同修订规则再生成锁定摘要。

## 输入文件

沿用原有 evaluation.jsonl 和 excluded.txt。另准备以下文件，均保留在本地。

- groups.jsonl 每题一行，仅含下表五个字段，不含答案、奖励或模型输出。
- prior_frames.txt 每行一条已用于训练、调试或其他排除来源的图片字节 SHA256，采用小写十六进制。两边各自维护，允许不同。

|字段|取值|
|---|---|
|id|与 evaluation.jsonl 中该题的 id 完全相同|
|kind|current、history、pair 或 chain|
|unit|组标识的 SHA256。单题独占一组，同一对或整链共用一组。跨卷不复用|
|turn|从 1 开始的组内序号。单题恒为 1|
|evidence_end_ms|历史题最后充分证据结束的毫秒时间，早于提问。其他题填 null|

同问配对要求问题逐字相同且输入图片序列不同。三问链要求同源且截点逐轮递增。历史时距按实际提问减最后充分证据计算，分为不足 30 秒、30 到不足 120 秒、120 到不足 300 秒、300 秒及以上。原片上的证据时刻未必在实送帧中，覆盖情况仍须单列复核。

## 运行与回读

在工具目录用 Python 3.10 或更高版本执行。首次比较由一侧提供不含题面的公共摘要，另一侧通过 --expect 参数复核。

```sh
python -B -m unittest test_eval_lock test_audit_history test_group_lock
python -B group_lock.py evaluation.jsonl groups.jsonl excluded.txt prior_frames.txt
python -B group_lock.py evaluation.jsonl groups.jsonl excluded.txt prior_frames.txt --expect agreed.json
```

仅需交换输出中保留外层 lock 字段的 JSON。每侧的排除清单、图片交集和复核结论独立保存。输出不含原题、图像和私有 ID。两边还需要使用一致的来源家族映射与编码约定。仅有不同原片文件名或不同存储目录不能证明拍摄独立。

结构错误、已排除的来源或摘要变化会中止检查。命令退出码 2 且输出含 review 时，需核查逐图或整段重复，常见公共片头、纯色帧等也可能触发。工具不自动删除题目。无重复命中也不能排除重编码、裁剪、非同字节的近似画面或家族漏标。
