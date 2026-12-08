# AskBack Teacher Skill

這個 repo 用來在學生提問的那一秒接手教學：讀入 `input/`（教學影片到第 t 秒的片段、字幕，以及學生的提問），產出一支 30–90 秒的補充教學影片 `output/answer.mp4`。影片會延續原片的教學風格，並用原講者的聲音（AI 克隆，畫面上會標示）講解。

**Agent 請從 [SKILL.md](SKILL.md) 開始，照著步驟做。** 整個流程完全自動，不需要詢問使用者。

## 快速流程

在 `input/` 的上一層執行：

```bash
git clone <this repo> askback-teacher            # 或者已經下載好
python askback-teacher/scripts/setup_env.py      # 檢查並安裝依賴（可以重複執行）
python askback-teacher/run.py analyze            # 分析輸入
# ……依照 SKILL.md 撰寫 work/spec.json……
python askback-teacher/run.py preview            # 檢查版面
python askback-teacher/run.py produce            # 配音、渲染、驗證 → output/answer.mp4
```

## 目錄

| 路徑 | 內容 |
|---|---|
| `SKILL.md` | 給 agent 的完整操作說明與教學設計原則 |
| `docs/SPEC.md` | 分鏡 JSON 的規格 |
| `docs/TROUBLESHOOTING.md` | 常見錯誤與處理方式 |
| `templates/` | 各種風格的分鏡範本 |
| `scripts/` | 分析、TTS、渲染、驗證、環境安裝 |
| `run.py` | 把各步驟派到正確的 Python 環境 |

## 需求

- 建議使用 NVIDIA GPU（≥ 8 GB VRAM，目標硬體是 RTX 3090）。參考時間（RTX 4060 8GB，13–14 句旁白）：載入 TTS 模型 45–90 秒，配音 70–180 秒，配音後的聽寫檢查（SenseVoice，每句約 0.05 秒）與自動重配 10–60 秒，渲染 30–40 秒；一次 `produce` 約 4–7 分鐘，視機器負載而定。3090 上 TTS 約快一倍。900 秒從 `run.py analyze` 開始算，不含 `setup_env.py`（第一次安裝或沿用既有環境都一樣）。
- 需要網路，第一次執行時要下載模型與字型。
- 有 conda 時會使用 conda 環境，沒有的話改用 venv。工作目錄已經有 `.askback/env.json`（例如之前跑過或預先準備好）時，`setup_env.py` 會驗證並直接沿用；這段時間和安裝一樣，不算在 900 秒內。

## 授權

程式碼採 MIT 授權。產出的影片會重用原課程畫面，原課程素材依其授權（例如均一教育平台 CC BY-NC-SA 3.0 TW）標示出處，僅供非商業教學使用。
