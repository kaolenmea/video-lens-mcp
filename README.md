# video-lens-mcp

English | [简体中文](README.zh-CN.md)

An MCP server that lets AI understand videos. It turns a video into a timeline that pairs pictures with speech: one frame each time the picture changes, followed by what was said while it was on screen. The AI can also search the speech, zoom in on details, and read the comments.

It supports YouTube, Bilibili and local video files. It runs on your own machine, calls no LLM API, and does not need ffmpeg installed.

## Tools

| Tool | Purpose |
| --- | --- |
| `open_video` | Open a video and return its title, description, chapters and other basics. If processing takes a while it returns the progress; call it again to keep waiting |
| `read_timeline` | Read frames and speech in order, optionally for a time range, with automatic paging |
| `search_video` | Find keywords in the speech and return timestamps with context |
| `get_frames` | Get large frames at given times, to read text, code and charts |
| `get_burst` | Get closely spaced frames of a few seconds in one grid image, to follow fast action such as game combos or sports |
| `get_comments` | Read top comments and replies, with pinned and creator comments marked, optionally filtered by keyword |

## Install

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11 or later. With Claude Code:

```bash
claude mcp add --scope user video-lens -- uvx --from git+https://github.com/kaolenmea/video-lens-mcp video-lens-mcp
```

For other MCP clients:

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

The first start downloads dependencies and may exceed your client's startup timeout. Run the `uvx` command above in a terminal once beforehand; when it sits quietly waiting for input, press Ctrl+C. YouTube needs Deno or Node.js on the machine, otherwise some resolutions may be missing.

## Configuration

All of these environment variables are optional:

| Variable | Default | Description |
| --- | --- | --- |
| `VIDEO_LENS_COOKIES_FROM_BROWSER` | none | Read your login from a browser, such as `firefox`, `chrome` or `edge` |
| `VIDEO_LENS_COOKIES_FILE` | none | Path to a cookies.txt file in Netscape format |
| `VIDEO_LENS_WHISPER_MODEL` | `small` | Model used when a video has no subtitles. `medium` and `large-v3` are more accurate and slower |
| `VIDEO_LENS_WHISPER_DEVICE` | `cpu` | Set to `cuda` if you have an NVIDIA GPU and CUDA |
| `VIDEO_LENS_WHISPER_URL` | none | Use a remote GPU transcription service instead, see below. The two settings above then have no effect |
| `VIDEO_LENS_CACHE` | system cache directory | Where videos are cached |
| `HTTPS_PROXY`, `HF_ENDPOINT` | none | Proxy, and the download source for Whisper models |

**Logging in is recommended for Bilibili.** Without it, the site returns only about 3 top comments and usually no subtitles, so the speech has to be transcribed. Cookies are as good as your password: never share them or commit them to a repository.

## Transcribe on another computer's GPU

On a Windows computer with an NVIDIA GPU, install and start the transcription service (the default model is `large-v3`, about 3 GB):

```powershell
uv tool install "video-lens-mcp[gpu] @ git+https://github.com/kaolenmea/video-lens-mcp"
video-lens-whisper --host 0.0.0.0 --port 8010
```

Then set `VIDEO_LENS_WHISPER_URL=http://<address-of-that-computer>:8010` on the computer running the MCP server.

- The service has no authentication. Use a firewall to open the port only to the computer running the MCP server.
- The model is loaded on demand and its VRAM is released after 10 idle minutes. Change this with `--idle-minutes`.
- After updating the MCP server, update and restart this service too. An older version still works but ignores the spelling hints.
- When that computer is off, videos without manual subtitles fail with an error. There is no automatic fallback to local transcription.
- If the service exits as soon as it starts transcribing (exit code `C000001D`), check whether `bcdedit /enum "{current}"` lists `xsaveremovefeature`. It can turn off AVX-512, which the CUDA libraries may still try to use.
- The API is compatible with OpenAI's `/v1/audio/transcriptions` (`verbose_json` only), so other programs can use it too.

## Notes

- Manual subtitles in the original language come first; translated subtitles are not used. If there are only automatic subtitles, they are used unless `VIDEO_LENS_WHISPER_URL` is set, because the GPU service spells names better. Otherwise the speech is transcribed with Whisper, using the title and tags as a spelling hint for names. Whisper downloads the model on first use (`small` is about 480 MB).
- Videos are downloaded at up to 720p and removed after 7 days without use.
- The picture is sampled once per second and the timeline keeps about 6 images per minute, so fast action is mostly left out; use `get_burst` to look at it closely.
- `search_video` searches speech only, not text in the picture.
- Only process content you have the right to access, and follow each platform's terms.

## Development

```bash
uv sync
uv run pytest
```

The tests do not use the network. Code layout: `sources` identifies and downloads videos, `frames` detects picture changes, `transcribe` handles speech, `whisper_server` is the standalone GPU transcription service, `library` manages the cache and background jobs, `reading` builds the timeline and search results, `comments` reads comments, and `server` defines the tools.

## License

[MIT](LICENSE)
