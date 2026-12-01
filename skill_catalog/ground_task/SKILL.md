# ground_task

Decisions 根据当帧标注图、同类实例和实测位置选择任务角色和每轮的目标 ID。跨时刻 ID 由 Decisions 比较当前与有日期的图像、三维测量及已执行的搬运回执。同帧多相机分组使用标定 RGBD。 程序校验 ID 合法性和同帧唯一性。新实物必须单独确认。 冻结帧里的 Responses 框为 SAM3 分相机提供定位提示。两只同类物体在同一视图可见、且有同次历史参考时，Decisions 对照两时刻标注作一对一选择。跨时刻比较可读取已执行开爪的时间、代次和随爪参考位置；落点由新观测确认。

The executable parameters, facts and outcomes are defined in the registered contract.

每次跨时刻关联先由 Responses 为当次同步帧提供 bounding box，SAM3 在当次框内取掩码；同一实例框匹配多张掩码时，先按原始 SAM3 前景像素数选最大的一张，再核对其有效深度；头部与腕部跨相机关联后，再用数据库和 Decisions 跨时刻关联。同一帧同一类别复用框，空框表示这一路没有候选。已在指定盒位实测开爪的物体在数据库登记完成，永久退出实例关联。后续 Responses 跳过已投放的盒内物体；误框产生的盒内候选在跨相机和跨时刻关联之前丢弃；所有盒外放置必须在释放后视觉找回原 ID 并核对支撑或指定落点。
