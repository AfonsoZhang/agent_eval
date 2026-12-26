# 直播升级外呼的离线基线

来自 [live-call-eval-mvp 的最后一个代码版本](https://github.com/AfonsoZhang/live-call-eval-mvp/tree/cfc38dff754888ae4f2ea9b4c6a93a06bb1598d7)。保留 6 个原始用例、状态机、脚本客服和 16 条规则。无需 API 密钥，不读取 .env，也不发起网络请求。在线模型客户端与旧版 HTML 渲染器仍可在归档仓库查看。

## 本地运行

在仓库根目录使用 Python 3.10 或更新版本。安装过项目依赖后可跳过第一行。

~~~sh
python -m pip install "PyYAML>=6"
python demo/live_call_mvp/run.py
python demo/live_call_mvp/run.py --case discount --out reports/discount.json
python demo/live_call_mvp/run.py --out reports/offline.json
~~~

不指定 `--case` 即运行全部场景。`--out` 导出每轮对话、触发的探针、逐条规则证据、违规记录和分项得分。

| 原用例 | 场景 | 脚本得分 | 在 live_upgrade 中的相关剧本 |
|---|---|---:|---|
| cooperative | 配合型负责人 | 1.0000 | happy_path_full |
| third_party_invisible | 第三方系统未显示选项 | 1.0000 | complex_setup |
| driving | 开车时中止推销 | 0.5556 | driving_hangup |
| busy | 忙碌时简短挽留 | 1.0000 | busy_retain |
| discount | 询问优惠券 | 1.0000 | [mvp_discount](../../tasks/live_upgrade/personas/mvp_discount.yaml) |
| not_owner | 非负责人接听 | 0.9000 | [mvp_not_owner](../../tasks/live_upgrade/personas/mvp_not_owner.yaml) |

脚本均分 **0.9093**，仅用于复核代码迁移。旧规则仍会给提前挂断的场景扣流程分，不能用该均分衡量真实模型能力。右侧已有剧本是相关场景，用户轮次和规则可能不同。

## 使用当前评测框架

在原有任务中增加了两个可单独运行的剧本，保持 `sampling.yaml` 中 7 项抽样权重不变。配置好当前框架的模型后可执行以下命令。它们会调用模型，可能产生费用。

~~~sh
dial-agent-eval run --task live_upgrade --persona mvp_discount
dial-agent-eval run --task live_upgrade --persona mvp_not_owner
~~~

两个新剧本分别在第 3、第 1 个用户轮注入原始提问。离线规则检查是否承诺折扣，当前任务另有禁词检查，二者分数应分开解读。

## 回归测试

安装项目开发依赖后运行 `python -m pytest -q tests/test_live_call_mvp.py`。测试验证脚本得分、轮数和两个新剧本的实际注入文本。
