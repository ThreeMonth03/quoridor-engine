# 程式與文件維護規範

本規範以降低單人維護與交接成本為目的。機械式規則以 `.clang-format`、
`ruff.toml`、固定版本的工具及 CI 為準；責任邊界、命名與說明是否清楚，由 review
判斷。修改時先讀附近程式，不順便重排無關檔案。

## 檔案與目錄

- 目錄負責 domain，檔名描述該目錄內的責任，不重複父目錄前綴，例如
  `cpp/quoridor/state.hpp`、`quoridor/reference/rules.py`。
- C++ 測試放 `gtests/`，Python 測試放 `tests/`，保留 discovery 使用的
  `test_` 前綴。
- 所有原始檔使用 UTF-8、LF、四個空白縮排，不使用 tab；C++ 與 Python
  原始碼只用 ASCII，中文留在文件。

## C++

C++ 規範沿用 [SOLVCON STYLE.md](https://github.com/solvcon/solvcon/blob/master/STYLE.md)，
重點如下：

- C++20；`#pragma once`；include 一律用角括號 `#include <quoridor/state.hpp>`。
- 所有程式放在 `quoridor` namespace，實作細節放 `quoridor::detail`。
  不在函式外 `using namespace`，禁止 `using namespace std;`。
- 函式與變數用 `snake_case`，類別用 `CamelCase`，常數用 `UPPER_CASE`，
  型別別名用 `snake_case_type`。不用單一字元的名稱（迴圈計數 `it`、`jt`
  除外）。
- 類別成員資料加 `m_` 前綴；POD struct 的成員不加。優先用同名 accessor：
  `int size() const { return m_size; }`。
- 類別與 namespace 加結尾標記：`}; /* end class GameState */`、
  `} /* end namespace quoridor */`。
- 遵守 rule of five，把預設的建構子與指派運算子明列在一起。
- 單行的 accessor 留在類別內，其餘函式本體移到類別宣告外。
- 熱路徑（走法產生、路徑檢查、MCTS）不做 heap 配置；固定上限的容器用
  `std::array` 或 `small_vector` 類結構。
- 檔案結尾加 modeline：`// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:`。
- 格式以 `.clang-format` 為準，`make lint` 檢查。

## Python

- 四個空白縮排、雙引號、79 字元行寬，由 Ruff formatter 與 E501 檢查。
- 函式與變數用 `snake_case`，類別用 `CamelCase`，常數用 `UPPER_CASE`。
- import 能看出依賴來源，不用 wildcard import。package initializer 保持
  輕量，不在 import 時載入模型或佔用 GPU。
- 判斷、驗證與狀態轉換能獨立理解與測試時，從 IO 流程中抽出。不為每個
  helper 新增 class、檔案或泛用 utils。
- 型別標註優先補在跨模組介面與重要狀態。
- 檔案結尾加 modeline：`# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:`。

Python lint 使用 `ruff.toml`：啟用 `E4`、`E7`、`E9`、`F`、`E501`、`B` 與
McCabe 複雜度 10（`C901`）。超過時依責任拆分，不加 `noqa` 或整批忽略規則。

## 註解與 docstring

程式名稱與結構描述做了什麼；註解補上原因、不變量或型別無法表達的限制。
不寫步驟旁白，也不寫對話、任務或 review 歷程。重要公開介面使用 docstring，
摘要一句完整的動作說明；需要逐項說明參數時使用 Sphinx 的 `:param name:`、
`:return:` 欄位。

## 文件

- 先說明讀者要完成的事情，再提供背景與步驟。README 只保留專案介紹、
  使用範圍與閱讀入口。
- 規則與記譜法只有一個權威位置：[docs/RULES.md](docs/RULES.md)。其他頁面
  提供連結，不複製內容。
- 測試結果、commit SHA、驗收清單與開發進度留在 PR／CI，文件不寫工作日誌。

## 提交與驗證

純格式、結構 refactor、行為修正分開提交。每批說明目的與已執行的驗證；
日常先跑受影響的測試，合併前完成 `make test` 與 `make lint`。規則核心的
修改另跑 sanitizer 建置。測試應能抓到有意義的錯誤，保護行為、契約或證據。
