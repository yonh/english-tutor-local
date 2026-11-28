# 离线英语对聊 Emma（本地模型，无云端依赖）

完全本地运行的 AI 英语口语对练服务：麦克风说话 → 本地语音识别 → 本地大模型外教 Emma 回答 → 本地语音合成播放。支持随时打断（barge-in）、语法纠错、中英夹杂提问（始终用英语回答）。

## 技术架构

```
浏览器麦克风 ─PCM16/16kHz WebSocket─► [silero VAD 端点检测]
                                      │
                                      ▼
                          [faster-whisper small (MPS GPU)]
                                      │ 文字
                                      ▼
                          [Qwen3-4B-Instruct (MLX, Apple Silicon)]
                                      │ 流式分句
                                      ▼
                          [kokoro TTS] ─PCM16/24kHz─► 浏览器播放
```

- 全部模型本地运行，除首次下载模型外**无需联网**
- 显存/内存占用：总计约 5GB（16GB Mac 轻松运行）

## 快速开始

```bash
./start.sh
```

首次运行自动下载约 3GB 模型（LLM 2.1GB + ASR 0.5GB + TTS 0.35GB）。启动后打开浏览器访问：

**http://127.0.0.1:8765**

点击麦克风按钮授权后开始说话，说完停顿约 1 秒 Emma 即回答。Emma 说话时直接开口可以打断她。


## 会话、总结与复习

- **命名会话**：左侧边栏管理多个会话（类似新聊天），可新建/重命名/删除，对话记录自动持久化到 `sessions/` 目录，重启不丢
- **通用化总结**：点"📝 总结"选角度生成。角度就是 `prompts/` 目录下的 .md 文件——**想加新的总结角度，往里扔一个模板文件即可，不用改任何代码**。模板里 `{transcript}` 会被替换成对话记录。内置：纠错总结 / 生词本 / 对话回顾
- **复习模式**：顶部切换"复习"，Emma 会读取所有历史会话的总结，针对你过去犯过的错、学过的生词来考你

### 自定义总结角度示例

在 `prompts/` 新建 `语法专项.md`：

```
# 语法专项

你是英语语法专家。分析下面这段对话中学生的语法问题，用中文输出。

对话记录：
{transcript}
```

刷新页面即可在总结抽屉里看到它。

## 性能实测（Apple M4 Pro）

| 指标 | 数值 |
|---|---|
| 语音识别（3 秒语音） | 0.64s |
| 说完话到 Emma 开口 | ~1.8s |
| TTS 合成速度 | 6 倍实时 |

## 测试

```bash
# 端到端测试（模拟用户语音走完整 WebSocket 链路）
.venv/bin/python test_e2e.py

# 打断 + 中文夹杂测试
.venv/bin/python test_bargein.py
```

## 模型清单

| 模块 | 模型 | 大小 |
|---|---|---|
| VAD | silero-vad | 2MB |
| ASR | faster-whisper small（MPS float16） | ~460MB |
| LLM | mlx-community/Qwen3-4B-Instruct-2507-4bit | ~2.1GB |
| TTS | kokoro v1.0（af_heart 音色） | ~350MB |

## 调优

- 换音色：编辑 `tutor/mouth.py` 的 `voice="af_heart"`（可选 af_bella、am_adam、bf_emma 等）
- 语速：同文件 `speed=1.0`，初学者可调 0.85
- 外教人格/难度：编辑 `tutor/brain.py` 的 SYSTEM_PROMPT
- 模型大小：耳朵用 `small`，更大可改 `medium`（更准更慢）；LLM 可换 Qwen3-8B（需 20GB+ 内存）
