# LLM 智能体范式实践框架

从零实现《Hello-Agents》第四章介绍的三种经典智能体范式，并统一成一个可切换的命令行工具。
不依赖 LangChain 等框架，目的是把「提示词设计 → 输出解析 → 工具调度 → 状态管理」这条链路自己走一遍。

| 范式 | 核心机制 | 适用场景 | 实测（deepseek-chat） |
| --- | --- | --- | --- |
| **ReAct** | 思考 → 行动 → 观察 循环，边做边调整 | 需要外部实时信息、需要调工具的任务 | 3 步完成「查成都天气 → 按天气荐景点」，3 次模型调用 / 7.3 s |
| **Plan-and-Solve** | 先生成完整计划，再逐步执行 | 逻辑路径确定、需要多步推理的任务 | 3 步计划解出多步应用题，4 次模型调用 / 1.5 s |
| **Reflection** | 执行 → 反思 → 优化 迭代 | 对结果质量要求高、可接受更高延迟 | 试除法 O(n√n) 迭代到奇数压缩筛 O(n log log n)，4 版 / 7 次调用 / 13.2 s |

## 目录结构

```
agent/
├── config.py        # .env 配置加载
├── llm.py           # 兼容 OpenAI 接口的流式客户端（带重试），附 LLMClient 协议
├── events.py        # 事件层：同一个运行过程给 CLI / Web / 测试三种消费方式
├── tools.py         # 工具注册表 + 内置工具（Calculator / Search / Weather / Attraction）
├── memory.py        # 短期记忆：记录执行与反思轨迹
├── react.py         # ReActAgent
├── plan_solve.py    # PlanAndSolveAgent（Planner + Executor）
└── reflection.py    # ReflectionAgent
server/app.py        # FastAPI + SSE 对话接口
web/index.html       # 单文件对话界面（无构建步骤）
main.py              # 命令行入口
tests/test_offline.py# 离线自测：用假 LLM 验证控制流，不需要密钥
```

## 快速开始

```bash
pip install -r requirements.txt
cp .env.example .env        # 填入 LLM_API_KEY / LLM_MODEL_ID / LLM_BASE_URL
```

```bash
python main.py tools                    # 查看已注册工具
python main.py react  "帮我查一下成都现在的天气，再根据天气推荐两个景点"
python main.py plan                    # 内置多步应用题
python main.py reflect                 # 内置素数函数优化任务
python main.py demo                    # 依次跑三种范式
python main.py web --port 8010         # 启动 Web 对话界面
python tests/test_offline.py           # 离线自测（15 组用例 / 58 条断言）
```

## Web 对话界面

`python main.py web` 后打开 <http://127.0.0.1:8010>，可以像聊天一样用三种范式：

![ReAct 对话](docs/ui-react.png)

关键点是**不黑箱**：智能体每想一步、每调一个工具，界面上就多一张卡片，
思考、工具参数、工具返回、计划步骤、每一版代码和评审意见都摊开给你看。
下面这张是 Reflection 模式，能看到初稿被评审员指出"额外分配了两个列表"后再改一版：

![Reflection 对话](docs/ui-reflect.png)

实现上没有用 Gradio/Streamlit，而是复用已有的 FastAPI + SSE 经验：

- 智能体是同步代码，跑在 `run_in_executor` 的线程里；
- 通过 sink 回调把事件 `loop.call_soon_threadsafe` 塞进 `asyncio.Queue`，
  再序列化成 SSE 的 `data: {...}` 推给浏览器；
- 前端用 `fetch` + `ReadableStream` 手工切 `\n\n` 分帧（`EventSource` 只支持 GET，用不了 POST）；
- 运行中可以点「停止」，前端 abort 请求，不会卡住输入框。

## 关键实现

**1. 工具调用的三种失败都要降级，而不是中断**
工具未定义、参数名写错、工具内部抛异常，统一转成一条 `Observation: 错误：……` 回灌给模型，
让它下一步自己改。实测模型在拿到「未找到名为 'Google' 的工具」后，会改用已注册的工具继续推进。

**2. 双语法 + 签名校验**
同时支持 `Weather[成都]` 和 `Attraction[city="成都", weather="晴"]`；
参数用 `inspect.signature().bind()` 校验，缺参、多参、未知参数都会给出带签名的错误提示。

**3. 输出解析的鲁棒性**
- 兼容 `**Thought:**` 这类 Markdown 加粗标签和中文冒号；
- 用前瞻正则截断模型多输出的第二对 Thought-Action；
- 连续两次解析不到 Action 才终止，避免一次格式抖动就让任务失败。

**4. 收敛判断不能只匹配关键词**
最初用 `"无需改进" in feedback` 判断收敛，结果评审员说「算法类别已最优，但实现还有优化空间」时被误判成收工。
后来改成：要求评审员在最后输出一行显式结论（`结论：需要改进` / `结论：无需改进`），
再叠加「优化结果与上一版完全一致即视为收敛」的兜底判据。

**5. 零成本的静态检查**
反思前先用 `compile()` 校验生成的代码语法，语法错误直接作为反馈进入下一轮，
省掉一次必然无效的模型调用（对应单元测试 `test_reflection_static_check_skips_llm`）。

## 实测输出（节选）

ReAct：

```
--- 第 1 步 ---
🤔 思考：用户需要成都实时天气，先调用天气工具查询成都天气。
🎬 行动：Weather[成都]
👀 观察：成都当前天气：烟霾，气温 19 摄氏度。

--- 第 2 步 ---
🎬 行动：Attraction[city="成都", weather="烟霾"]
👀 观察：在成都雾霾严重时，可以推荐几个适合成都周边清肺游的地方……

--- 第 3 步 ---
🎉 最终答案：成都当前天气：烟霾，气温 19 摄氏度。推荐 1. 峨眉半山七里坪…… 2. 青城山……
```

工具参数写错时的一次真实自纠（Web 界面里能直接看到每张卡片）：

```
🎬 行动：Attraction[成都, 烟霾]
👀 观察：错误：调用工具 'Attraction' 的参数不合法（需要按 city="值", weather="值" 的形式提供参数）。
        该工具签名：Attraction(city, weather)。请修正参数后重试。

--- 第 3 步 ---
🎬 行动：Attraction[city="成都", weather="烟霾"]
👀 观察：在成都雾霾严重时，可以推荐几个适合成都周边清肺游的地方……
```

这段是加「位置参数」支持之前的记录。后来发现模型很自然会写 `Tool[a, b]`，
就给多参数工具补了按逗号对齐的兜底，同样的调用现在一步就能过（见 `test_registry`）。

Reflection（迭代轨迹）：

| 版本 | 实现 | 时间复杂度 |
| --- | --- | --- |
| 初稿 | 对每个数逐个试除 | O(n√n) |
| 第 1 轮后 | `bytearray` + 切片批量标记的埃氏筛 | O(n log log n) |
| 第 2 轮后 | 去掉切片里的 `range/len` 中间对象、奇数筛选 | O(n log log n)，常数更小 |
| 第 3 轮后 | 奇数压缩筛 + `math.isqrt` | O(n log log n) |

评审员每一轮都能给出新的常数因子级建议，最终由迭代上限（3 轮）兜底终止——
这正是书中说的「Reflection 以成本换质量」，必须有上限约束。

## 已知局限

- Plan-and-Solve 的计划是静态的，执行中途发现问题不会重新规划；
- 工具选择靠模型读完整工具清单，工具数量上百时需要改为检索式工具路由；
- 没有长期记忆，Memory 只活在单次任务内；
- 尚未引入 Function Calling，仍靠提示词约定输出格式（下一步打算换成原生 tool_calls 做对比）。
