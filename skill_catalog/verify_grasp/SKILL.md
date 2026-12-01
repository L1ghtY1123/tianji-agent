# verify_grasp

抬升后先读执行臂的 Base 实测开度。超过 10000 判空，300 至 10000（含边界）判持物，小于 300 调用一次执行臂腕图 Decisions。 同一次 Decisions 请求使用这只腕部相机的全景和同帧指尖裁剪，回答 held 或 not_confirmed。仅在持物通过且本次动作链完整时继承原目标 ID 并建立 attachment。开度缺失或必需腕图缺失时停止。
