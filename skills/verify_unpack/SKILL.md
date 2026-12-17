# Verify Unpacking（`verify_unpack`）

**触发条件**　本件策略执行已结束，拆包效果待确认。

**前置条件**　本件 ID、加工前三图、桌面证据与本次 VLA 执行记录一致。本次策略已结束，设备会话一致，无活动命令，允许位置保持。

**预期效果**　本件已拆包，产物身份和加工谱系已绑定。

**成功返回**　`input_entity_id`、`process_id`、`product_id`、`output_entity_id`、`visual_evidence`。图变量 `$product` 取自 `product_id`。

**完成判断**　Responses 明确确认包装已拆除并指出新黑件，成功登记产物 ID。加工前后观测的会话、设备实例和几何版本须一致。验收三图的每路曝光均须晚于策略结束后取得的反馈。

**视觉验收。** 在停机后当前位置的新三图上，一次 Responses 对比本件拆包前的三图，判断包装是否拆除并给出新露出黑色 CAD 工件的实例组与可见框。任一相机可提供证据。明确完成才在同一事务中消耗粉件并创建黑件 ID，返回 `$product`。明确未拆开时停止。证据不足时由通用观测恢复补验一次，仍不明确则停止。下一次搬运可复用该帧与框进行几何测量。此时只有 capture_ready，尚无产物的 grasp_view_ready。

返回 input_entity_id、process_id、product_id 和同值的 output_entity_id。只有 UNPACKED 和有效的 new_product_group 同时成立，且该组符合预期 CAD 类别、有当前框、未绑定旧 ID、未被列为拆包前已有工件，才登记新 ID。NOT_UNPACKED、UNKNOWN 或分组冲突均不消耗输入，也不重跑 VLA。

验收成功清除旧 $selected、$current，只保留本件新 $product 作为后续抓取引用。若指令以拆包结束，按原输入结算。若还要求交付产物，下一次 identify_target 使用 $product，重新确定当前支撑、目的地和执行臂。交付回执归产物，任务数量按原输入只累计一次。
