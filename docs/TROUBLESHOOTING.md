# 疑難排解

| 症狀 | 處理方式 |
|---|---|
| pip 安裝時出現 `Wheel has unexpected file name ... unknown-0.0.0` | 先在該環境執行 `pip install "setuptools<75" wheel`，再對失敗的套件加上 `--no-build-isolation` 重裝。`setup_env.py` 已內建這個處理。 |
| Hugging Face 下載中斷（`IncompleteRead`、`CAS Client Error`） | 設定 `HF_HUB_DISABLE_XET=1` 後重跑 `setup_env.py`，它會從中斷的地方續傳。 |
| `ffmpeg not found` | 一律透過 `run.py` 執行各步驟，它會把環境內的 ffmpeg 加進 PATH；也可以 `pip install imageio-ffmpeg`。 |
| `No CJK font found` | 重跑 `setup_env.py`，字型會下載到 `~/.cache/askback/fonts`；或安裝 Noto Sans TC。 |
| `[render] element ... shrunk` | 元素放不下，自動縮小了。調整它的位置或字級，讓它留在畫面內。 |
| mathtext 出現 `Unknown symbol` | 改用支援的語法：`\overset{?}{=}`，不要用 `\stackrel`；也不支援 `\text`，請改用 `\mathrm{}`。 |
| TTS 某一句特別長，或聽起來不對 | `tts.py` 會自動重試一次；如果還是不對，把那一句改寫得短一點、口語一點。 |
| GPU 記憶體不足（CUDA OOM） | 確認沒有其他程式佔用 GPU；`python <skill>/run.py produce --backend voxcpm1.5` 改用較小的模型（聽寫檢查用 SenseVoice-Small，也在同一個程序，只佔約 1 GB）。 |
| 影片長度不在 30–90 秒之間 | 太短就加一個例子或檢驗；太長就刪掉次要的拍點。不要只靠拉長停頓（`pause`）來湊長度。 |
| spec.json 解析失敗（`Invalid \escape`） | 改用 Python 的 `json.dump` 寫 spec，不要用 shell heredoc。 |
| 配音把某個字念錯 | `produce` 會自動把聽錯的字改用拼音標註（例如 `{chang2}`）重配一次（`work/tts/readings.json`、`check.json`）。如果是多音字被念成另一個讀音，在 `say` 裡該字後面標上讀音（例如 `長{chang2}`）再重跑。其他情況照 SKILL.md 第 5 步判斷：只有辨識結果整段走樣、而且時間允許，才改寫那句的 `say` 再重跑。 |
| 重做 `produce` 很慢 | 每次重新配音光是載入模型就要約 1 分鐘，即使只改一句。能只改版面就用 `render` 加 `validate`。 |
| 需要某一秒的畫面或想讀座標 | `run.py frames <秒…>`、`run.py grid <圖片>` |
| 底紋背景（橫線紙等）蓋掉內容後出現色塊 | `clear` 改用 `{"box":…, "patch":…}`，用同一張圖上乾淨的底紋填滿。 |

