OpenI 37.2 PPO League 训练包（DCU/海光 通用）
=============================================
时间：2026-12-09
内容：37.2 规则引擎源码（taverngym-37.2 fork，含 obs2 4017/447/245 口径）
      + AutoTavern PPO 联赛训练器 + firestone 37.2 真人对局对手库（16k 条）
      + 黑赐已全部移除（引擎 {"preset":"37.2"}，dark_gift_uses=0）

==== 挂载约定 ====
- 代码（本包，AutoTavern openi-bc 分支 openi_372_league/）→ 任务代码 / code 挂载
- 数据集（firestone_372_library.jsonl）→ zhong180/tavern_dataset_37.2 → /data/dataset/
- 输出 → /output/（训练结束自动上传）

==== 启动命令（OpenI 任务页）====
  cd /data/model/openi_372_league && python3 openi_league_train.py
  （或代码目录按模板挂载路径调整；入口自动 fallback 到包内 data/）

或模板参数方式（train_league_board_metax.py 兼容）：
  python3 openi_league_train.py --rounds 300 --games 32 --library /data/dataset/firestone_372_library.jsonl

==== 关键环境变量 ====
  TAVERN_DATA_JSONL   对手库 jsonl（默认 /data/dataset/firestone_372_library.jsonl）
  TAVERN_INIT_CKPT    热启动 checkpoint（默认包内 warmstart/tavern_ppo_final.pt）
  TAVERN_OUTPUT_DIR   输出目录（默认 /output/league_372）
  TAVERN_LEAGUE_DEVICE accel|cpu（默认 accel：有 DCU/MACA 时用 GPU 训练）
  TAVERN_ENGINE_PREBUILT  预编译 .so 所在目录（跳过 Rust 构建，可选）

==== 训练入口做什么 ====
1. install：从 taverngym_372_src/ maturin build 37.2 引擎（首次 ~10min，有缓存则跳过）
2. 校验 OBS2_FLOATS=4017 / OBS2_CARDS=447 / N_ACTIONS=245，preset 37.2 无黑赐按钮
3. Library 加载真人 37.2 库（8 分局 train/calibration/evaluation）
4. ppo_league.train：bot/end/bc3m/guided/lib 五类陪练，lib 座位每回合取真人同回合棋盘
5. checkpoint：last.pt / best.pt / snapshots/ 写到 TAVERN_OUTPUT_DIR
