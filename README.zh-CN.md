# video-lens-mcp

[English](README.md) | 简体中文

让 AI 看懂视频的 MCP server。它把视频整理成图文对齐的时间线：画面变化时给一张图，后面跟着这段画面期间说的话；还能在视频里搜索、放大看细节、读评论区。

支持 YouTube、Bilibili 和本地视频文件。在本机运行，不调用任何大模型接口，也不需要安装 ffmpeg。

## 工具

| 工具 | 用途 |
| --- | --- |
| `open_video` | 打开视频，返回标题、简介、章节等概况。处理较久时返回进度，再次调用继续等待 |
| `read_timeline` | 按时间顺序阅读画面和语音，可指定时间段，自动分页 |
| `search_video` | 在语音里找关键词，返回时间点和前后文 |
| `get_frames` | 取指定时间点的大图，看清文字、代码和图表 |
| `get_burst` | 把几秒内密集截取的画面拼成一张网格图，看清游戏连招、体育动作等快速变化 |
| `get_comments` | 读热门评论和回复，标出置顶与作者本人的发言，可按关键词筛选 |

## 安装

需要 [uv](https://docs.astral.sh/uv/) 和 Python 3.11 以上。以 Claude Code 为例：

```bash
claude mcp add --scope user video-lens -- uvx --from git+https://github.com/kaolenmea/video-lens-mcp video-lens-mcp
```

其他 MCP 客户端的配置：

```json
{
  "mcpServers": {
    "video-lens": {
      "command": "uvx",
      "args": ["--from", "git+https://github.com/kaolenmea/video-lens-mcp", "video-lens-mcp"]
    }
  }
}
```

首次启动要下载依赖，可能超过客户端的启动等待时间，建议先在终端运行一次上面的 `uvx` 命令，看到它安静等待输入后按 Ctrl+C 退出。YouTube 需要本机有 Deno 或 Node.js，否则可能缺少部分清晰度。

## 配置

都是可选的环境变量：

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `VIDEO_LENS_COOKIES_FROM_BROWSER` | 无 | 从浏览器读取登录状态，如 `firefox`、`chrome`、`edge` |
| `VIDEO_LENS_COOKIES_FILE` | 无 | Netscape 格式的 cookies.txt 路径 |
| `VIDEO_LENS_WHISPER_MODEL` | `small` | 没有字幕时的转写模型。`medium`、`large-v3` 更准，也更慢 |
| `VIDEO_LENS_WHISPER_DEVICE` | `cpu` | 有 NVIDIA 显卡和 CUDA 时可设为 `cuda` |
| `VIDEO_LENS_WHISPER_URL` | 无 | 改用远程 GPU 转写服务，见下文。设置后上面两项不生效 |
| `VIDEO_LENS_CACHE` | 系统缓存目录 | 视频缓存位置 |
| `HTTPS_PROXY`、`HF_ENDPOINT` | 无 | 代理，以及 Whisper 模型的下载源 |

**Bilibili 建议配置登录状态**：未登录时平台只提供 3 条左右的热门评论，字幕通常也拿不到，只能在本机转写。Cookie 等同于账号登录凭证，不要发给别人或提交到仓库。

## 用另一台电脑的显卡转写

在有 NVIDIA 显卡的 Windows 电脑上安装并启动转写服务（模型默认 `large-v3`，约 3 GB）：

```powershell
uv tool install "video-lens-mcp[gpu] @ git+https://github.com/kaolenmea/video-lens-mcp"
video-lens-whisper --host 0.0.0.0 --port 8010
```

然后在运行 MCP server 的电脑上设置 `VIDEO_LENS_WHISPER_URL=http://那台电脑的地址:8010`。

- 服务没有身份验证，请用防火墙只对运行 MCP server 的电脑开放端口。
- 用到时才加载模型，空闲 10 分钟后释放显存，可用 `--idle-minutes` 调整。
- 更新 MCP server 后，这个服务也要更新并重启。旧版仍能转写，但会忽略拼写提示。
- 那台电脑关机时，没有人工字幕的视频会直接报错，不会自动改回本机转写。
- 如果一开始转写服务就退出（退出码 `C000001D`），检查 `bcdedit /enum "{current}"` 里是否有 `xsaveremovefeature`：它可能关闭了 AVX-512，而 CUDA 库仍会使用这些指令。
- 接口兼容 OpenAI 的 `/v1/audio/transcriptions`（仅 `verbose_json`），其他程序也可以使用。

## 说明

- 优先用原语言的人工字幕，不用翻译字幕。只有自动字幕时，设置了 `VIDEO_LENS_WHISPER_URL` 就改用显卡服务转写（专有名词更准），否则用自动字幕。都没有时用 Whisper 转写，并把标题和标签作为专有名词的拼写提示，首次会下载模型（`small` 约 480 MB）。
- 视频最高下载 720p，连续 7 天没用过会自动清理。
- 画面每秒采样一次，时间线每分钟约保留 6 张图，快速动作大多会被略过，可以用 `get_burst` 细看。
- `search_video` 只搜语音，不搜画面里的文字。
- 请只处理你有权访问的内容，并遵守平台条款。

## 开发

```bash
uv sync
uv run pytest
```

测试不访问网络。代码结构：`sources` 识别来源并下载，`frames` 分析画面变化，`transcribe` 转写，`whisper_server` 是可单独部署的 GPU 转写服务，`library` 管理缓存和后台任务，`reading` 生成时间线与搜索，`comments` 读评论，`server` 定义工具。

## 许可证

[MIT](LICENSE)
