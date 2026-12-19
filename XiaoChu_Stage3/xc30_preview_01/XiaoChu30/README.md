# XiaoChu 30 · 双语菜谱引擎预览版

本目录是可独立测试的烹饪逻辑，以及接入原有 XiaoChu 语音程序的可选入口。支持 30 道参考菜谱。流程测试通过仅说明程序可以处理指定输入，不能说明菜谱经过实做、语音识别达到某种准确率，或已满足比赛要求。用于桌面模拟时请在视频标注“模拟烹饪对话，未实际开火”。计时提醒不能判断熟度。

## 新增的 AI 配方咨询

本地菜谱由通用引擎执行。未收录的菜品可以通过板端既有 DeepSeek 客户端咨询，仅提供配方和概括做法。不会把结果写入本地菜单，不能按“好了”逐步引导。若语音识别菜名有误，在确认前说取消。菜名匹配是关键词和句式规则，可能误判，不代表任意口语均可识别。

- 中文示例。先说“我想做糖醋里脊”，听清复述的菜名后说“可以”，再说“三百克猪里脊”或“两人份”。收到参考配方后可以问“没有白糖怎么办”。“重复”本地重播，“退出咨询”关闭本次咨询。
- English example. Say “I'd like to make sweet and sour pork”, “Yes”, then “Three hundred grams of pork”. Ask “Can I use less sugar?” or say “Exit consultation”.
- 做内置菜时可单独说“咨询麻婆豆腐”或“Ask about mapo tofu”。退出后恢复原有步骤。原有计时器继续计时，咨询过程中仍可说“取消计时”。
- 只有确认并提供用量或说“默认”（两人份）才提交首次咨询。后续咨询问题会发送至配置的模型服务，可能按次计费。只提供与菜谱有关的信息。首次发送菜名、份量与语言，追问附带参考配方和最近一轮上下文。退出清除咨询对象，不清除原助手已有的终端或日志记录。普通内置菜的补充知识提问沿用旧版在线解释路径，不经过本咨询确认。
- 咨询结果未经过实际烹饪验证。程序检查空答、长度、明显截断及部分格式问题，无法验证用量、做法或过敏原。网络错误时可退出或重新咨询。
- 文字 text 入口完全离线。另有 online 入口，需在开发板项目根目录执行 .venv_voice/bin/python -B XiaoChu30/run.py online，使用原项目的 config/llm.yaml 和环境变量 DEEPSEEK_API_KEY。请勿上传密钥。语音入口同样复用原客户端。
- consult.py 负责咨询状态及模型请求，advice_checks.py 用模拟客户端验证。test 不消耗 API 费用，桥接测试日志中的模拟请求不代表真实线上成功。正式语音运行中可查 consult-recipe 与 consult-followup。

## 菜单（30 道）

- 干煸四季豆 / Dry fried green beans
- 土豆炖牛肉 / Beef stew with potatoes
- 红烧肉 / Red braised pork
- 香菇小白菜 / Bok choy with mushrooms
- 蒜蓉西兰花 / Garlic broccoli
- 手撕包菜 / Stir fried cabbage
- 腰果鸡丁 / Cashew chicken
- 可乐鸡翅 / Cola chicken wings
- 拍黄瓜 / Smashed cucumber salad
- 蒸水蛋 / Steamed egg custard
- 蛋炒饭 / Egg fried rice
- 红烧茄子 / Braised eggplant
- 西红柿炒鸡蛋 / Scrambled eggs with tomatoes
- 鱼香肉丝 / Fish fragrant pork
- 宫保鸡丁 / Kung Pao chicken
- 南瓜小米粥 / Pumpkin millet porridge
- 木须肉 / Moo shu pork
- 葱油拌面 / Scallion oil noodles
- 青椒肉丝 / Shredded pork with green peppers
- 酸辣土豆丝 / Hot and sour potato strips
- 红烧排骨 / Braised pork ribs
- 葱爆牛肉 / Scallion beef
- 紫菜蛋花汤 / Seaweed egg drop soup
- 虾仁蒸豆腐 / Steamed tofu with shrimp
- 地三鲜 / Di san xian
- 白菜炖豆腐 / Napa cabbage and tofu stew
- 番茄牛腩 / Tomato beef stew
- 回锅肉 / Twice cooked pork
- 红烧鸡翅 / Braised chicken wings
- 冬瓜虾仁汤 / Winter melon and shrimp soup

## 复现文字测试

解压后进入 XiaoChu30 目录，使用 Python 3.10 或更新版本。文字模式无需开发板、密钥、网络、摄像头、Docker 或第三方包。测试环境为 Windows CPython 3.12。若上级工程配置了 XC_VOICE_DIR，请先取消该变量以使用随包模块。

~~~bash
python -B run.py test
python -B run.py text
python -B run.py text en
~~~

看到 XC30 TEST PASS 表示核心用例通过。测试使用普通 assert，请勿传 -O。文字模式在提示符输入菜单或 menu，每行一句。zh 和 en 切换输出语言，q 退出。文字模式在内存中保存本次会话，关闭即清除。文字模式可查计时，不主动发出声音。

## 在原 RDK X5 项目中试用

只在原项目根目录运行以下命令。假设本目录是项目下的 XiaoChu30，若实际放在别处，将命令中的 XiaoChu30 改为对应绝对目录。test 优先读取当前项目 src/voice，正常会额外打印 XC30 BRIDGE PASS。单独的 XC30 TEST PASS 不代表板端语音接口通过。

~~~bash
cd /home/sunrise/Chinese-Cooking-Assistant
source /opt/tros/humble/setup.bash
.venv_voice/bin/python -B XiaoChu30/run.py test
.venv_voice/bin/python -B XiaoChu30/run.py voice --mode llm --lang zh
~~~

英文启动用 --lang en。语音模式依赖原版的麦克风、语音模型、配置以及启用的 cooking 选项。首次看到 XC30 PREVIEW 后先说“菜单”或选一道新菜，确认载入了新版。语音模式沿用原有语言切换口令。通过进程内替换 Guide 和 CookingConversation 使用新引擎，另用 .xc20.json 会话名和独立 SQLite 库。原版的其他日志、语音配置和输出路径仍可能共用。退出用 Ctrl+C。重启原 src/voice/voice_assistant.py 即恢复原入口。不要同时运行两个麦克风程序。

## 录制前的短测

1. 说“今天我想做土豆炖牛腩”，再单独说“八百克”。预期土豆 480 克，胡萝卜 240 克。
2. 说“我没有胡萝卜可以吗”，再问“完整配方”。预期仍有 480 克土豆，省略胡萝卜。
3. “开始备菜” → “好了” → “滚刀块怎么切” → “好了” → “好了”。中途提问不推进，未省略胡萝卜时会多一步。
4. “开始烹饪”。按当前指引，每步只说一次“好了”。到了炖煮步骤，另说“开始计时”“还剩多久”“取消计时”。计时不会替你完成步骤。
5. 收汁完成说“好了”，听到装盘提示后说“出锅了”。此时才进入口味反馈。
6. 英文可用 start prep、ready、start cooking、start timer、cancel timer、dish is done。重选菜前说“退出菜谱”或 cancel recipe。主动退出菜谱不会取消已经启动的计时器。

## 文件和职责

- kitchen.py 加载和校验配方，负责选菜、重量、可选食材、阶段、步骤索引与提问处理。不同菜共用同一入口。
- recipes/*.yaml 为 UTF-8 的 JSON 语法，属于 YAML 1.2 子集。为了零依赖，必须保持 JSON 语法，不支持任意缩进式 YAML 或注释。
- run.py 仅负责入口和原项目适配。checks.py 是回归测试，测试输入与菜单数据分开。
- offline/src/voice 含用户原工程快照里的 10 个 Python 依赖，保留原始文件，含旧版逻辑。新菜谱的推进由 BookGuide.turn 和 move 接管。开发板优先加载其原有项目依赖。旧代码整理、授权确认及合并仍应在公开仓库前完成。
- 选菜、称重、流程、计时、口味偏好和固定知识提示均为本地处理。离线文字测试没有调用大模型。语音版对部分解释类问题尝试使用原项目的语义解释接口，配置密钥时可能产生费用。未匹配的表达常会重复当前步骤。未实现任意菜品的逐步引导或开放域问答，也不保证任意口语都能识别。
- 可选食材仅在开始备菜前、每次一种、名称可匹配时省略。主料缺失时暂停。过敏或忌口仅暂停提示，无法检查配料表和交叉接触。数量计算复用原配方规则，烹饪时间是提示值。此版本仅提供指导，不控制炉灶。

## 复现第 31 道菜

复制 recipes/broccoli.yaml 到同目录下的新文件。更改 formula.dish_name、title、aliases，避免同名。修改 terms 里的中英文、formula.main 第一项的名称及基准克数，保持 base_main_weight_g 和第一项一致。编辑 prep、cook 中的中英文步骤，重新启动文字模式。新菜名不应出现在 kitchen.py 中。

每个阶段至少有一个必做步骤。requires 引用可选原料，未选该原料时跳过整步。amounts 指定要朗读的原料组，例如 marinade 或 sauce。minutes 为该步骤的参考提醒分钟数。targets 是本步食材名称列表，actions 是本步可接受的中文动作词。tips 可增加双语知识解释。必做文本不要直接要求使用可选材料。只允许参考卡片，不能将未实做配方标为已验证。

checks.py 会在临时目录复制全部菜谱并生成蒜蓉花菜，改变主料、重量、步骤数，测试结束后自动撤销。该额外样例不计入 30 道。若自行新增同名样例，请更换临时测试名。

## 发布前待验证

记录项目提交号、操作系统和 Python 版本。在开发板确认新入口、真实麦克风和扬声器、语言切换、计时到期、缺少密钥时的提示及视觉模式返回。实测与软件模拟结果分别记录。此包不包含模型、相机运行证明、个人密钥、实时语音准确率或整机复现承诺。
