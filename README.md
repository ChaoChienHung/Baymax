# Baymax

Baymax 是機器人學習研究專案：研究如何把視覺觀察和自然語言指令轉成動作，並在 LIBERO 模擬環境中驗證。名稱來自《大英雄天團》中的 Baymax。

第一個研究方向是 JEPA 的語言與動作對齊。起點是獨立社群專案 [open_solved_jepa](https://github.com/vanwayplus/open_solved_jepa)，它本身是未公開方法的非官方重建，不是原作者的正式實作。基線程式已按版本引入 Baymax；目前尚無 Baymax 訓練或評估結果。

## 現在可以做什麼

先參照 [SoC 設定與基線執行](docs/soc-baseline.md) 準備資料及環境，再以 Slurm 執行短訓練。`scripts/check_libero.py` 可在提交前檢查 40 個 HDF5 檔案的結構。訓練及閉環評估實際使用上游程式；腳本會保存基線來源版本與執行設定。此流程尚未在 SoC 實測。

## 研究規劃

1. 在 SoC 驗證上游資料、環境及短訓練。
2. 跑 LIBERO 閉環評估，記錄設定、seed 與結果；離線誤差不等於模擬器任務成功率。
3. 根據基線的失敗案例，選擇多步記憶或相似物件干擾作為後續研究問題。

每個方法或變體使用獨立目錄；資料、環境、checkpoint 和大型產物不放 Git。實驗須記錄程式版本、資料版本、參數及評估方式；探索結果與可重現的結論分開。

## 專案結構

- [`app/`](app/README.md)：可以直接使用的部分，每個功能只有一條選定的鏈路；目前還沒有。
- [`experiments/`](experiments/README.md)：比較方法。`Policy/INTACT/` 是上游基線與實驗紀錄，`Pipeline/` 比較完整流程。
- `scripts/`：資料檢查和 Slurm 入口。
- `docs/`：操作指南。
- `HANDOFF.md`、`TODO.md`、`INSIGHT.md`：狀態、待辦、研究觀察。

## Reference

- vanwayplus, [open_solved_jepa](https://github.com/vanwayplus/open_solved_jepa), commit `83d3af6bd679f65f5573591074dbd1e550533523`，MIT License。基線原始碼及原授權位於 [experiments/Policy/INTACT/baseline](experiments/Policy/INTACT/baseline/)。該專案為非官方獨立重建，並非原研究作者的正式實作。

## License

Baymax 原創程式碼依 [PolyForm Noncommercial License 1.0.0](LICENSE) 授權。第三方程式碼不適用此授權；`experiments/Policy/INTACT/baseline/` 仍依該目錄的 [MIT 授權](experiments/Policy/INTACT/baseline/LICENSE) 使用，其他第三方套件與素材亦適用各自的條款。
