# Set Destination（`identify_destination`）

原盒沿用 ID，原位使用指定观测的实测几何。缺少历史位置时停止。

顺序搬运在绑定目的地前核对本阶段的目标 ID 和目的地引用。指定回到原位时，使用该目标的历史实测位置。

**前置条件**　当前搬运对象已有测量。

**预期效果**　本次搬运绑定确定的目的地和释放方式。

**成功返回**　`destination_id`、`placement_preference`、`selection_scope`、`release_mode`。

绑定本次搬运的物体、目的地和释放方式。容器用 container_release，支撑面或配置区域用 surface_setdown。普通任务绑定区域，由后续 Responses 提议物体位姿。只有左盒粉色物体到桌面 A 点演示子图绑定固定指端规则。

目的地可以是永久物体 ID 或配置区域 ID。恢复时以原参数重建绑定，禁止把新生成的区域引用当成待识别的物体。

缺少当前目的地几何时按 observation 路由补拍，先重新核实原件与来源，再按原参数绑定目的地。
