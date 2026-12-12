# quoridor-engine

以深度強化學習（AlphaZero 類）打造的 Quoridor 引擎，目標是標準 9×9 雙人版，
並從一開始就支援四人版與小棋盤。

| 元件 | 語言 | 責任 |
|---|---|---|
| `cpp/quoridor/` | C++20 | 規則核心：bitboard、走法產生、放牆合法性、路徑檢查 |
| `quoridor/` | Python | pybind11 綁定、獨立的參考規則實作、訓練與工具 |
| `gtests/`、`tests/` | C++、Python | 單元測試、perft、C++ 與 Python 的差分測試 |

規則與記譜法見 [docs/RULES.md](docs/RULES.md)。開發流程見
[CONTRIBUTING.md](CONTRIBUTING.md)，程式規範見 [STYLE.md](STYLE.md)，
agent 協作見 [AGENTS.md](AGENTS.md)。

## 里程碑

| 階段 | 內容 | GPU |
|---|---|---|
| M0 | C++ 規則核心、Python 參考實作、差分測試、perft、sanitizer、CI | 不用 |
| M1 | 文字協定引擎、傳統搜尋（最短路徑啟發式 + alpha-beta）、對戰平台、網頁 UI | 不用 |
| M2 | AlphaZero 迴圈在 5×5 跑通，以小棋盤 solver 結果驗證 | 要 |
| M3 | 9×9 訓練：多尺寸課程、Gumbel、輔助目標 | 要 |
| M4 | C++ 加 TensorRT 推論 | 要 |
| M5 | 四人版、接平台 API | 要 |
