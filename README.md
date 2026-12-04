# 基于特征工程与多模型比较的电信客户流失预测研究

在同一组固定划分上比较逻辑回归、KNN、决策树、随机森林、XGBoost 和常数基线，检验服务订购数、在网时长分组、类别权重和调参对流失预测的影响。

按 5,634 条开发样本的五折平均精确率（AP）和预设选择规则，最终选定使用 19 个原始属性的固定参数 XGBoost。它在同源独立测试集（1,409 条）上的 **AP 为 0.6590，ROC-AUC 为 0.8448**。阈值取 0.5 时，识别出 374 名流失客户中的 198 名，另有 95 次误报。

[实验配置](configs/protocol.json) · [19 个条件的测试结果](report/tables/test_metrics.csv) · [实验分析与图表](report/final_experiment_summary.md)

## 复现

在干净的仓库副本中使用 Git 和 Python 3.13（论文环境为 Windows、Python 3.13.0）。创建虚拟环境 `python -m venv .venv`，在 PowerShell 中执行 `.\.venv\Scripts\Activate.ps1`，或在 Bash 中执行 `source .venv/bin/activate`，然后运行以下命令。

```sh
python -m pip install -r requirements.txt
python -m experiments.prepare_data
python -m pytest -q
python -m src audit
python -m src develop --jobs 4
python -m src lock
python -m src explain
python -m experiments.verify_development
```

数据准备命令从 [IBM 的固定版本](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/d5371f5d83a446ad5673cbcca3b814b926491f8a/data/Telco-Customer-Churn.csv) 下载样本，统一换行并校验论文 CSV 的 SHA-256。已有该 CSV 时可用 `python -m experiments.prepare_data --from-file "本地文件路径"` 离线准备。数据与运行产物保留在本机。

独立测试需先审阅本次生成的 `outputs/development/selection.json`，再用锁定步骤打印的摘要替换下方占位符。每份干净副本仅允许一次测试尝试，结果写入 `outputs/test/`。

```sh
python -m src test --approved-selection-sha256 <已审阅的SHA256>
```

原创代码采用 [MIT 许可证](LICENSE)。数据由 IBM 单独提供，未随仓库分发。
